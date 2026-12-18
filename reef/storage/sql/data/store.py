"""The data store (RFC #1028) in a SQL database, for SQLite and PostgreSQL.

``data_item`` holds one row per item: its owner, ID, kind, digest, metadata as JSON, and the JSON content of a
trajectory or a record. ``data_item_scenario`` repeats the ``scenarios`` metadata, one row per scenario that uses
an item, so that a query by scenario uses an index. ``data_record_node`` keeps the trajectory node of each record
item with a message list, per owner (RFC #1054): the node keeps the payload as ATIF, with only the entries after
its parent's, and the item's content keeps an empty payload. The tables are written in one transaction. Task directories are
in the task file store, in each owner's partition.

With a segment store, the content of a trajectory item, and the content of a trajectory node, can live in a segment
line instead (``reef.storage.data.segments``). ``create`` writes the content of new trajectory items as one segment
when it is at least ``writes.CREATE_SEGMENT_BYTES``. ``maintain`` moves the rest into segments once an owner has
``compaction.PACK_BYTES`` of it, merges the segments of small writes (``SegmentCompaction.merge_small_segments``),
and deletes the segments that no row uses. ``data_segment`` lists each segment that the store wrote, so that
``maintain`` finds the unused ones.

A delete moves the item's row from ``data_item`` into ``data_deleted_item``, and a restore moves it back. A deleted
item keeps its trajectory node and its segment line until a purge removes its row.

``data_evaluation_call_total`` keeps the call totals of each evaluation rollout (RFC #1770), so that a read of the
rollouts of an evaluation reads no call. The writes of the calls change it in their transaction. The calls that the
database kept before the table are added by ``maintain`` (``CallTotals.fill_call_totals``).

``SQLDataStore`` is the database of these operations (``SQLDataDatabase``), and gives each operation of ``DataStore``
to the object of its module: ``reads``, ``writes``, ``deletes``, ``uses``, ``sets``, ``call_totals``, ``retention``,
``compaction`` and ``job_directories``. The SQLite and PostgreSQL subclasses supply the
connections, the locks and the SQL of their dialect.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Self

from sqlalchemy import URL, MetaData, Table, case, cast, create_engine, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema
from sqlalchemy.sql.elements import ColumnElement

from reef.core.config import config_metadata, config_option
from reef.core.errors import ReefError
from reef.core.plugins import PluginConfigError, PluginSettings
from reef.core.records_types import RecordLoss
from reef.storage.data.item_kinds import TaskFilesReference, task_partition
from reef.storage.data.items import DeletedItem, ItemGroup, ItemKind, ItemUse, NewItem, StoredItem
from reef.storage.data.metadata import RolloutCallTotals
from reef.storage.data.queries import MAX_QUERY_LIMIT
from reef.storage.data.segments import LocalSegmentStore, SegmentStore
from reef.storage.data.sets import ScenarioHold, StoredSet
from reef.storage.data.store import JOB_DATA_WRITERS, JOB_DIRECTORY_TTL_SECONDS, DataStore, RecordLink
from reef.storage.data.task_collections import TaskCollection
from reef.storage.data.tasks import TaskFileStore
from reef.storage.sql.data.call_totals import CallTotals
from reef.storage.sql.data.compaction import SegmentCompaction
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.deletes import ItemDeletes
from reef.storage.sql.data.job_directories import JobDirectoryUses
from reef.storage.sql.data.reads import ItemReads
from reef.storage.sql.data.retention import RecordRetention
from reef.storage.sql.data.schema import (
    DATA_SCHEMA_STEPS,
    VERSION_TABLE,
    data_tables,
    item_evaluation_id,
    item_id_prefix,
    item_is_inference,
    use_id_prefix,
)
from reef.storage.sql.data.sets import ItemSets
from reef.storage.sql.data.uses import ItemUses
from reef.storage.sql.data.writes import ItemWrites
from reef.storage.sql.pool_holders import PoolHolders
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import enable_wal, postgres_url, validate_postgres_schema
from reef.storage.sql.tables import IN_LIST_SIZE, batches

#: The seconds that one ``maintain`` gives ``CallTotals.fill_call_totals``; the next call goes on where it stopped.
CALL_TOTAL_FILL_SECONDS = 240.0


def item_row_batches(values: Sequence[Mapping[str, Any]]) -> Iterable[list[Mapping[str, Any]]]:
    """``values`` in lists that one statement can hold: a row takes one variable for each of its columns, so a
    list holds at most ``IN_LIST_SIZE`` divided by the columns of a row."""
    columns = len(values[0]) if values else 1
    return batches(values, max(1, IN_LIST_SIZE // columns))


class SQLDataStore(DataStore, SQLDataDatabase):
    """A data store in the tables of ``data_tables``, whose operations are objects that share its database.

    Values: the store is its own database (``SQLDataDatabase``): a subclass gives the tables, ``transaction`` (one
    database transaction on one connection), ``write_new_items`` (an insert that leaves an existing ID alone) and,
    where transactions run at once, ``lock_scenarios``. Each operation of ``DataStore`` is a method of one object of
    the store, which runs its SQL in the store's transactions: ``item_reads``, ``item_writes``, ``item_deletes``,
    ``item_uses``, ``item_sets``, ``call_totals``, ``record_retention``, ``segment_compaction`` and
    ``job_directory_records``.

    Item changes and their scenario uses commit together. A job directory's first use commits before publication.
    A failed publication can leave a use record and files. Expiration removes both after their last use.
    ``create`` inserts first and compares digests after, so two creates of one ID at once end in a no-op or an
    ``ItemConflictError``, never in a failed insert. ``create``, ``update`` and ``delete`` take ``lock_scenarios`` for
    the scenarios that they give a use or whose trajectory nodes they change. Concurrent creates of one owner and one
    set of scenarios in this process share one transaction (a group commit), because only one of them can hold
    the lock at a time. The store closes its segment store with itself. A SQLite store in a directory, and a
    PostgreSQL store from its config, keep the job data directories in ``job-directories`` under their directory, so
    they outlive a restart.

    Purpose: the deployment's data store, in SQLite (``SQLiteDataStore``) or PostgreSQL (``PostgresDataStore``).
    """

    def __init__(
        self,
        tables: tuple[
            Table, Table, Table, Table, Table, Table, Table, Table, Table, Table, Table, Table, Table, Table
        ],
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directories: SegmentStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        SQLDataDatabase.__init__(
            self, tables, task_files, segments, job_directories, job_directory_ttl_seconds, job_data_writers
        )
        self.job_directory_records = JobDirectoryUses(self)
        self.item_sets = ItemSets(self)
        self.item_uses = ItemUses(self, self.item_sets)
        self.call_totals = CallTotals(self)
        self.item_reads = ItemReads(self)
        self.item_deletes = ItemDeletes(self, self.item_uses, self.item_sets, self.call_totals)
        self.item_writes = ItemWrites(self, self.item_uses, self.item_sets, self.call_totals, self.item_deletes)
        self.record_retention = RecordRetention(self)
        self.segment_compaction = SegmentCompaction(self)

    def write_job_directory_use(self, key: str, time: float) -> None:
        return self.job_directory_records.write_job_directory_use(key, time)

    def delete_expired_job_directory(self, key: str, cutoff: float) -> bool:
        return self.job_directory_records.delete_expired_job_directory(key, cutoff)

    def job_directories_unused_since(self, time: float) -> tuple[str, ...]:
        return self.job_directory_records.job_directories_unused_since(time)

    def delete_job_directory_record(self, key: str) -> None:
        return self.job_directory_records.delete_job_directory_record(key)

    def groups(
        self,
        owner: str,
        *,
        kind: ItemKind,
        key: str,
        scenario: str | None = None,
        before: int | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ItemGroup, ...]:
        return self.item_reads.groups(owner, kind=kind, key=key, scenario=scenario, before=before, limit=limit)

    def sets(
        self,
        owner: str,
        kind: str,
        *,
        scenario: str | None = None,
        before: int | None = None,
        before_name: str | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ItemGroup, ...]:
        return self.item_sets.sets(owner, kind, scenario=scenario, before=before, before_name=before_name, limit=limit)

    def create(self, owner: str, items: Sequence[NewItem], *, generation: str | None = None) -> tuple[StoredItem, ...]:
        return self.item_writes.create(owner, items, generation=generation)

    def replace_trajectories(self, owner: str, items: Iterable[NewItem], previous_ids: Sequence[str]) -> None:
        return self.item_writes.replace_trajectories(owner, items, previous_ids)

    def read(self, owner: str, item_id: str) -> StoredItem | None:
        return self.item_reads.read(owner, item_id)

    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        return self.item_reads.read_many(owner, item_ids, content=content)

    def query(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        group: tuple[str, str | None] | None = None,
        benchmark: str | None = None,
        trajectory_set: str | None = None,
        id_prefix: str | None = None,
        before: int | None = None,
    ) -> tuple[StoredItem, ...]:
        return self.item_reads.query(
            owner,
            kind=kind,
            scenario=scenario,
            origin=origin,
            request_type=request_type,
            after=after,
            limit=limit,
            content=content,
            group=group,
            benchmark=benchmark,
            trajectory_set=trajectory_set,
            id_prefix=id_prefix,
            before=before,
        )

    def count(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
    ) -> int:
        return self.item_reads.count(
            owner, kind=kind, scenario=scenario, origin=origin, request_type=request_type, after=after
        )

    def last_sequence(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
    ) -> int:
        return self.item_reads.last_sequence(
            owner, kind=kind, scenario=scenario, origin=origin, request_type=request_type
        )

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, set[str]]:
        return self.item_sets.benchmark_item_ids(owner, benchmarks)

    def collections(self, owner: str) -> tuple[TaskCollection, ...]:
        return self.item_sets.collections(owner)

    def write_collection(self, owner: str, collection: TaskCollection) -> None:
        return self.item_sets.write_collection(owner, collection)

    def delete_collection(self, owner: str, name: str) -> bool:
        return self.item_sets.delete_collection(owner, name)

    def scenario_items(
        self,
        owner: str,
        scenario: str,
        *,
        kinds: Sequence[str],
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        excluding_origin: str | None = None,
    ) -> tuple[ItemUse, ...]:
        return self.item_reads.scenario_items(
            owner, scenario, kinds=kinds, after=after, limit=limit, content=content, excluding_origin=excluding_origin
        )

    def item_splits(self, owner: str, scenario: str, item_ids: Sequence[str]) -> dict[str, frozenset[str]]:
        return self.item_uses.item_splits(owner, scenario, item_ids)

    def hold(self, owner: str, scenario: str, kind: str, name: str, split: str) -> ScenarioHold:
        return self.item_sets.hold(owner, scenario, kind, name, split)

    def release(self, owner: str, scenario: str, kind: str, name: str, split: str) -> bool:
        return self.item_sets.release(owner, scenario, kind, name, split)

    def holds(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]:
        return self.item_sets.holds(owner, scenario)

    def holding_scenarios(self, owner: str, kind: str, names: Sequence[str]) -> tuple[str, ...]:
        return self.item_sets.holding_scenarios(owner, kind, names)

    def create_set(
        self,
        owner: str,
        kind: str,
        *,
        name: str | None = None,
        source_key: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredSet, bool]:
        return self.item_sets.create_set(owner, kind, name=name, source_key=source_key, attributes=attributes)

    def stored_sets(
        self, owner: str, kind: str, *, names: Sequence[str] | None = None, source_key: str | None = None
    ) -> tuple[StoredSet, ...]:
        return self.item_sets.stored_sets(owner, kind, names=names, source_key=source_key)

    def update_set(self, owner: str, kind: str, name: str, attributes: Mapping[str, Any]) -> StoredSet | None:
        return self.item_sets.update_set(owner, kind, name, attributes)

    def scenarios_with_records(self, owner: str) -> tuple[str, ...]:
        return self.item_uses.scenarios_with_records(owner)

    def record_watermarks(self, owner: str) -> dict[str, int]:
        return self.item_uses.record_watermarks(owner)

    def last_use_sequence(self, owner: str, scenario: str) -> int:
        return self.item_uses.last_use_sequence(owner, scenario)

    def update(self, owner: str, item_ids: Sequence[str], patch: Mapping[str, Any]) -> tuple[StoredItem, ...]:
        return self.item_writes.update(owner, item_ids, patch)

    def scenario_generation(self, owner: str, scenario: str) -> str:
        return self.item_writes.scenario_generation(owner, scenario)

    def prune_records(self, max_bytes: int) -> int:
        return self.record_retention.prune_records(max_bytes)

    def record_loss(self, owner: str, scenario: str) -> RecordLoss:
        return self.record_retention.record_loss(owner, scenario)

    def rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollouts: Sequence[tuple[int, int]] | None
    ) -> dict[tuple[int, int], RolloutCallTotals] | None:
        return self.call_totals.rollout_call_totals(owner, scenario, evaluation_id, rollouts)

    def write_rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollout: tuple[int, int], totals: RolloutCallTotals
    ) -> None:
        return self.call_totals.write_rollout_call_totals(owner, scenario, evaluation_id, rollout, totals)

    def delete_scenario(self, owner: str, scenario: str) -> int:
        return self.item_deletes.delete_scenario(owner, scenario)

    def replace_task(self, owner: str, item_id: str, files: Path | TaskFilesReference) -> StoredItem:
        return self.item_writes.replace_task(owner, item_id, files)

    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem:
        return self.item_writes.replace_trajectory(owner, item_id, content)

    def delete(self, owner: str, item_id: str) -> bool:
        return self.item_deletes.delete(owner, item_id)

    def deleted_items(
        self, owner: str, *, kind: ItemKind | None = None, before: int | None = None, limit: int = MAX_QUERY_LIMIT
    ) -> tuple[DeletedItem, ...]:
        return self.item_deletes.deleted_items(owner, kind=kind, before=before, limit=limit)

    def read_deleted(self, owner: str, item_ids: Sequence[str]) -> tuple[DeletedItem, ...]:
        return self.item_deletes.read_deleted(owner, item_ids)

    def restore(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        return self.item_deletes.restore(owner, item_ids)

    def purge(self, owner: str, item_id: str) -> bool:
        return self.item_deletes.purge(owner, item_id)

    def purge_deleted(self, time: float) -> int:
        return self.item_deletes.purge_deleted(time)

    def maintain(self) -> None:
        super().maintain()
        self.call_totals.fill_call_totals(CALL_TOTAL_FILL_SECONDS)
        self.segment_compaction.maintain()

    def task_path(self, item: StoredItem) -> Path:
        if item.kind != "task":
            raise ValueError(f"item {item.item_id!r} is a {item.kind}, not a task")
        return self.task_files.path(task_partition(item.owner), item.digest)

    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]:
        return self.item_reads.record_links(owner, item_ids)


class SQLiteDataStore(SQLDataStore):
    """The data store in a SQLite file, ``<directory>/data-store.sqlite3``, or in memory without a directory.

    It holds one connection for its lifetime and serializes its use with a lock, as the SQLite record store does.
    """

    def __init__(
        self,
        directory: Path | None,
        task_files: TaskFileStore,
        segments: SegmentStore | None = None,
        job_directories: SegmentStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        metadata = MetaData()
        tables = data_tables(metadata, sqlite=True)
        if directory is not None and segments is None and job_directories is None:
            job_directories = LocalSegmentStore(directory / "job-directories")
        super().__init__(tables, task_files, segments, job_directories, job_directory_ttl_seconds, job_data_writers)
        if directory is None:
            database = ":memory:"
        else:
            directory.mkdir(parents=True, exist_ok=True)
            database = str(directory / "data-store.sqlite3")
        self.engine = create_engine(
            URL.create("sqlite+pysqlite", database=database),
            connect_args={"timeout": 30, "check_same_thread": False},
            poolclass=NullPool,
            hide_parameters=True,
        )
        self.lock = RLock()
        self.connection: Connection | None = self.engine.connect()
        if database != ":memory:":
            # The services of one host open the same file at once; the first switches it to WAL.
            enable_wal(self.connection, database, timeout_seconds=30.0, retry_seconds=0.01)
            self.connection.commit()
        with self.connection.begin():
            # Serialize the table creation of concurrent openers.
            self.connection.exec_driver_sql("BEGIN IMMEDIATE")
            upgrade_schema(
                self.connection, metadata, DATA_SCHEMA_STEPS, version_table=VERSION_TABLE, first_table="data_item"
            )
            self.call_totals.start_call_total_fill(self.connection)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        directory: Path,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> Self:
        if config:
            raise PluginConfigError(
                f"the sqlite data store takes no config, got {', '.join(sorted(map(str, config)))}"
            )
        return cls(
            directory,
            task_files,
            segments,
            job_directory_ttl_seconds=job_directory_ttl_seconds,
            job_data_writers=job_data_writers,
        )

    @contextmanager
    def transaction(
        self, *, read_only: bool = False, segment_access: Literal["read", "reclaim"] | None = None
    ) -> Iterator[Connection]:
        # The lock and the write lock already run each transaction alone, so a read sees one state.
        with self.lock:
            if self.connection is None:
                raise ReefError("the data store is closed")
            with self.connection.begin():
                # Another process can hold the file: take the write lock now, within the busy timeout, so a read
                # never has to upgrade to a write, which SQLite refuses at once under contention.
                begin = (
                    "BEGIN" if read_only and (self.segments is None or segment_access is None) else "BEGIN IMMEDIATE"
                )
                self.connection.exec_driver_sql(begin)
                yield self.connection

    def write_new_items(self, connection: Connection, values: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        written: dict[str, int] = {}
        # One statement holds one variable for each column of each row, so the rows go in bounded lists.
        for rows in item_row_batches(values):
            statement = (
                sqlite_insert(self.items_table)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["owner", "item_id"])
                .returning(self.items_table.c.item_id, self.items_table.c.sequence)
            )
            written.update((item_id, int(sequence)) for item_id, sequence in connection.execute(statement))
        return written

    def metadata_string(self, key: str) -> ColumnElement[str]:
        path = f"$.{key}"
        metadata = self.items_table.c.metadata_json
        return case((func.json_type(metadata, path) == "text", func.json_extract(metadata, path)))

    def is_inference(self) -> ColumnElement[bool]:
        return item_is_inference(self.items_table, sqlite=True)

    def evaluation_id(self) -> ColumnElement[Any]:
        return item_evaluation_id(self.items_table, sqlite=True)

    def has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return item_id_prefix(self.items_table, prefix, sqlite=True)

    def use_has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return use_id_prefix(self.uses_table, prefix, sqlite=True)

    def close(self) -> None:
        with self.lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
                self.engine.dispose()
                if self.segments is not None:
                    self.segments.close()
                if self.private_job_directory is not None:
                    shutil.rmtree(self.private_job_directory)


@dataclass(frozen=True)
class PostgresDataStoreSettings(PluginSettings):
    """The config of the postgres data store: the database, and the schema of its tables."""

    database_url: str = field(repr=False, metadata=config_metadata("PostgreSQL connection URL."))
    schema: str = config_option("reef_data", help="SQL schema of the data store's tables.")


class PostgresDataStore(SQLDataStore):
    """The data store in a PostgreSQL schema. Deployments that name one database and schema share their items."""

    def __init__(
        self,
        database_url: str,
        task_files: TaskFileStore,
        *,
        schema: str = "reef_data",
        segments: SegmentStore | None = None,
        job_directories: SegmentStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        validate_postgres_schema(schema)
        metadata = MetaData(schema=schema)
        tables = data_tables(metadata, sqlite=False)
        super().__init__(tables, task_files, segments, job_directories, job_directory_ttl_seconds, job_data_writers)
        try:
            self.engine: Engine | None = create_engine(
                postgres_url(database_url), pool_pre_ping=True, hide_parameters=True
            )
        except ModuleNotFoundError:
            raise ReefError("the PostgreSQL data store requires the reef-infra[postgres] extra") from None
        key = int.from_bytes(hashlib.sha256(f"reef-data-schema:{schema}".encode()).digest()[:8], "big", signed=True)
        self.schema = schema
        #: The threads in a transaction, for the report of a pool with no free connection.
        self.holders = PoolHolders(f"the data store {schema}")
        with self.engine.begin() as connection:
            # Serialize the check-then-create of the schema across deployments that start together.
            connection.execute(select(func.pg_advisory_xact_lock(key)))
            connection.execute(CreateSchema(schema, if_not_exists=True))
            upgrade_schema(
                connection, metadata, DATA_SCHEMA_STEPS, version_table=VERSION_TABLE, first_table="data_item"
            )
            self.call_totals.start_call_total_fill(connection)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        directory: Path,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> Self:
        settings = PostgresDataStoreSettings.parse(config, plugin_class=cls)
        return cls(
            settings.database_url,
            task_files,
            schema=settings.schema,
            segments=segments,
            job_directories=segments or LocalSegmentStore(directory / "job-directories"),
            job_directory_ttl_seconds=job_directory_ttl_seconds,
            job_data_writers=job_data_writers,
        )

    @contextmanager
    def transaction(
        self, *, read_only: bool = False, segment_access: Literal["read", "reclaim"] | None = None
    ) -> Iterator[Connection]:
        if self.engine is None:
            raise ReefError("the data store is closed")
        isolation = "REPEATABLE READ" if read_only else "READ COMMITTED"
        try:
            pooled = self.engine.connect()
        except PoolTimeoutError:
            # This caller waited in vain: the log names the threads that hold the connections.
            self.holders.report()
            raise
        with (
            self.holders.holding(),
            pooled.execution_options(isolation_level=isolation) as connection,
            connection.begin(),
        ):
            if self.segments is not None and segment_access is not None:
                # LOCK precedes the first snapshot. Readers and publishers can overlap. Only reclamation waits.
                mode = "EXCLUSIVE" if segment_access == "reclaim" else "ROW SHARE"
                table = connection.dialect.identifier_preparer.format_table(self.segment_table)
                connection.exec_driver_sql(f"LOCK TABLE {table} IN {mode} MODE")
            yield connection

    def write_new_items(self, connection: Connection, values: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        written: dict[str, int] = {}
        # One statement holds one variable for each column of each row, so the rows go in bounded lists.
        for rows in item_row_batches(values):
            statement = (
                postgresql_insert(self.items_table)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["owner", "item_id"])
                .returning(self.items_table.c.item_id, self.items_table.c.sequence)
            )
            written.update((item_id, int(sequence)) for item_id, sequence in connection.execute(statement))
        return written

    def metadata_string(self, key: str) -> ColumnElement[str]:
        metadata = cast(self.items_table.c.metadata_json, JSONB)
        return case((func.jsonb_typeof(metadata[key]) == "string", metadata[key].astext))

    def is_inference(self) -> ColumnElement[bool]:
        return item_is_inference(self.items_table, sqlite=False)

    def evaluation_id(self) -> ColumnElement[Any]:
        return item_evaluation_id(self.items_table, sqlite=False)

    def has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return item_id_prefix(self.items_table, prefix, sqlite=False)

    def use_has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return use_id_prefix(self.uses_table, prefix, sqlite=False)

    @contextmanager
    def pack_lock(self, owner: str) -> Iterator[bool]:
        # A session lock on its own connection: a pack runs several transactions and writes segments between them.
        if self.engine is None:
            raise ReefError("the data store is closed")
        key = int.from_bytes(
            hashlib.sha256(f"reef-data-pack:{self.schema}:{owner}".encode()).digest()[:8], "big", signed=True
        )
        with self.engine.connect() as connection:
            locked = bool(connection.scalar(select(func.pg_try_advisory_lock(key))))
            connection.commit()
            try:
                yield locked
            finally:
                if locked:
                    connection.execute(select(func.pg_advisory_unlock(key)))
                    connection.commit()

    def lock_scenarios(
        self, connection: Connection, owner: str, scenarios: Iterable[str], *, shared: Iterable[str] = ()
    ) -> None:
        # Identity values are given at insert time, not at commit time. A lock per scenario makes the two orders the
        # same within the scenario, also across deployments that share the schema. A commit makes its rows visible
        # before it releases the lock, so a reader of one scenario misses none. A sequence means nothing across
        # scenarios, so no reader may keep one cursor over several (RFC #1219). The items of a shared write are in
        # no listing of the scenario, so their order does not matter to such a reader.
        alone = set(scenarios)
        for scenario in sorted(alone | set(shared)):
            name = f"reef-data-use:{self.schema}:{owner}:{scenario}"
            key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big", signed=True)
            lock = func.pg_advisory_xact_lock(key) if scenario in alone else func.pg_advisory_xact_lock_shared(key)
            connection.execute(select(lock))

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None
            if self.segments is not None:
                self.segments.close()
            if self.private_job_directory is not None:
                shutil.rmtree(self.private_job_directory)


__all__ = [
    "PostgresDataStore",
    "PostgresDataStoreSettings",
    "SQLDataStore",
    "SQLiteDataStore",
]

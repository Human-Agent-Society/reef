"""The data store (RFC #1028) in a SQL database, for SQLite and PostgreSQL.

``data_item`` holds one row per item: its owner, ID, kind, digest, metadata as JSON, and the JSON content of a
trajectory or a record. ``data_item_scenario`` repeats the ``scenarios`` metadata, one row per scenario that uses
an item, so that a query by scenario uses an index. ``data_record_node`` keeps the trajectory node of each record
item with a message list, per owner (RFC #1054): the node keeps the payload as ATIF, with only the entries after
its parent's, and the item's content keeps an empty payload. The tables are written in one transaction. Task directories are
in the task file store, in each owner's partition.

With a segment store, the content of a trajectory item, a record or a trajectory node, can live in a segment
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
to the object of its module: ``reads``, ``writes``, ``trajectory_writes``, ``deletes``, ``uses``, ``sets``,
``call_totals``, ``retention``, ``compaction`` and ``job_directories``. The SQLite and PostgreSQL subclasses supply the
connections, the locks and the SQL of their dialect.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from operator import itemgetter
from pathlib import Path
from queue import LifoQueue
from threading import Lock, RLock
from typing import Any, Literal

from sqlalchemy import URL, LargeBinary, MetaData, case, cast, create_engine, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema
from sqlalchemy.sql.elements import ColumnElement

from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind
from reef.protocol.base import ReefError
from reef.storage.data.item_kinds import TaskFilesReference, task_partition
from reef.storage.data.items import ItemGroup, NewItem, SetMembers, StoredItem
from reef.storage.data.job_data import JOB_DATA_PREFIX, job_task_files
from reef.storage.data.job_directories import JOB_DATA_WRITERS, JOB_DIRECTORY_TTL_SECONDS, JobDirectories
from reef.storage.data.metadata import ListChange
from reef.storage.data.queries import ItemFilter, check_sets
from reef.storage.data.segments import DirectoryStore, LocalDirectoryStore, SegmentStore
from reef.storage.data.sets import ListedSet
from reef.storage.data.store import DataStore, RolloutTrajectoryReads, listed_sets
from reef.storage.data.tasks import TaskFileStore
from reef.storage.sql.data.call_totals import CallTotals
from reef.storage.sql.data.collections import SQLTaskCollections
from reef.storage.sql.data.compaction import SegmentCompaction
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.deletes import ItemDeletes
from reef.storage.sql.data.job_directories import SQLJobDirectoryUses
from reef.storage.sql.data.reads import ItemReads
from reef.storage.sql.data.retention import RecordRetention
from reef.storage.sql.data.schema import DATA_SCHEMA_STEPS, VERSION_TABLE
from reef.storage.sql.data.sets import ItemSets
from reef.storage.sql.data.stored_sets import SQLStoredSets
from reef.storage.sql.data.tables import (
    DataTables,
    data_tables,
    item_evaluation_id,
    item_id_prefix,
    item_is_inference,
    use_id_prefix,
)
from reef.storage.sql.data.trajectory_writes import SQLTrajectoryWrites
from reef.storage.sql.data.uses import SQLItemUses
from reef.storage.sql.data.writes import ItemWrites
from reef.storage.sql.pool_holders import PoolHolders
from reef.storage.sql.schema_upgrades import upgrade_schema
from reef.storage.sql.setup import (
    POSTGRES_POOL_SIZE,
    advisory_lock_key,
    advisory_lock_namespace_of,
    configure_sqlite_wal,
    optimize_sqlite,
    postgres_url,
    validate_postgres_schema,
)

#: The seconds that one ``maintain`` gives ``CallTotals.fill_call_totals``; the next call goes on where it stopped.
CALL_TOTAL_FILL_SECONDS = 240.0
#: The most rows that one statement inserts into ``data_item``. A row can hold the whole content of an item, so this
#: also bounds the bytes of the statement.
ITEM_INSERT_ROWS = 45
#: The most connections that the reads of one SQLite data store use at once. A further read waits for one of them.
READ_CONNECTIONS = 4
#: The size of a SQLite data store's WAL file at which the next write empties it first. SQLite empties it only when no
#: read is running, so reads that always overlap would let it grow without limit.
WAL_LIMIT_BYTES = 32 * 2**20
#: The most milliseconds that emptying the WAL waits for the running reads. Writes wait with it.
WAL_WAIT_MS = 1000


class SQLDataStore(DataStore, SQLDataDatabase, RolloutTrajectoryReads):
    """A data store in the tables of ``data_tables``, whose operations are objects that share its database.

    Values: the store is its own database (``SQLDataDatabase``): a subclass sets ``sqlite`` (``True`` for SQLite,
    ``False`` for PostgreSQL) and gives the tables, ``transaction`` (one database transaction on one connection),
    ``metadata_string`` and, where transactions run at once, ``lock_scenarios``. The store builds the dialect's
    insert of new items (``write_new_items``) and its JSON expressions from ``sqlite``. Each operation of ``DataStore`` is a method of one object of
    the store, which runs its SQL in the store's transactions: ``item_reads``, ``item_writes``, ``deleted_items``,
    ``uses``, ``holds``, ``call_totals``, ``trajectory_writes``, ``record_retention`` and ``segment_compaction``. Its
    ``job_directories`` record their uses in its table ``data_job_directory`` (``SQLJobDirectoryUses``).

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

    #: Whether the database is SQLite; else it is PostgreSQL. Each subclass sets it.
    sqlite: bool

    def __init__(
        self,
        tables: DataTables,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directories: DirectoryStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        SQLDataDatabase.__init__(self, tables, task_files, segments, job_directories)
        self.job_directories = JobDirectories(
            self.job_directory_store,
            task_files,
            SQLJobDirectoryUses(self),
            ttl_seconds=job_directory_ttl_seconds,
            writers=job_data_writers,
        )
        self.holds: ItemSets = ItemSets(self)
        self.uses: SQLItemUses = SQLItemUses(self, self.holds)
        self.call_totals: CallTotals = CallTotals(self)
        self.item_reads = ItemReads(self)
        self.deleted_items: ItemDeletes = ItemDeletes(self, self.uses, self.holds, self.call_totals)
        self.item_writes = ItemWrites(self, self.uses, self.holds, self.call_totals, self.deleted_items)
        self.trajectory_writes: SQLTrajectoryWrites = SQLTrajectoryWrites(self, self.item_writes)
        self.record_retention: RecordRetention = RecordRetention(self, self.deleted_items)
        self.segment_compaction = SegmentCompaction(self)
        self.task_collections = SQLTaskCollections(self, self.holds)
        self.stored_sets: SQLStoredSets = SQLStoredSets(self, self.holds)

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
        names: Sequence[str] | None = None,
        source_key: str | None = None,
        after_name: str | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ListedSet, ...]:
        check_sets(owner, kind, scenario, names, source_key, after_name, limit)
        with self.transaction(read_only=True) as connection:
            if source_key is not None:
                # The source key names at most one stored set: the listing is that set, with its items.
                keyed = self.stored_sets.rows(connection, owner, kind, names=names, source_key=source_key)
                if not keyed:
                    return ()
                names = [keyed[0].name]
            groups = self.holds.set_groups(
                connection, owner, kind, scenario=scenario, names=names, after_name=after_name, limit=limit
            )
            if scenario is None:
                # Each source gives its first sets after the cursor; the first of their union are among them.
                found = self.stored_sets.rows(
                    connection, owner, kind, names=names, source_key=None, after_name=after_name, limit=limit
                )
            elif groups:
                # A set without an item that the scenario uses is left out, also a stored set.
                found = self.stored_sets.rows(connection, owner, kind, names=list(groups), source_key=None)
            else:
                found = ()
        return listed_sets(kind, groups, {each.name: each for each in found}, limit)

    def create(
        self,
        owner: str,
        items: Sequence[NewItem],
        *,
        generation: str | None = None,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[StoredItem, ...]:
        tasks = any(isinstance(item.content, (Path, TaskFilesReference)) for item in items)
        with self.task_files.publication() if tasks else nullcontext():
            return self.item_writes.create(
                owner, items, generation=generation, expected_instance_ids=expected_instance_ids
            )

    def replace_trajectories(self, owner: str, items: Iterable[NewItem], previous_ids: Sequence[str]) -> None:
        return self.item_writes.replace_trajectories(owner, items, previous_ids)

    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        return self.item_reads.read_many(owner, item_ids, content=content)

    def query(
        self,
        owner: str,
        item_filter: ItemFilter,
        *,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        before: int | None = None,
        max_bytes: int | None = None,
    ) -> tuple[StoredItem, ...]:
        return self.item_reads.query(
            owner, item_filter, after=after, limit=limit, content=content, before=before, max_bytes=max_bytes
        )

    def rollout_trajectory_metadata(
        self, owner: str, scenario: str, evaluation_id: str, task_index: int, repeat: int, *, after: int
    ) -> tuple[StoredItem, ...]:
        # Imported verifier files can have arbitrary names under the scenario prefix.
        files = ItemFilter(kind="trajectory", group=("evaluation_id", evaluation_id), id_prefix=f"{scenario}/")
        return self.item_reads.query(owner, files, after=after, content=False, rollout=(task_index, repeat))

    def count(self, owner: str, item_filter: ItemFilter, *, after: int = 0) -> int:
        return self.item_reads.count(owner, item_filter, after=after)

    def last_sequence(self, owner: str, item_filter: ItemFilter) -> int:
        return self.item_reads.last_sequence(owner, item_filter)

    def set_members(self, owner: str, scenario: str, sets: Sequence[tuple[str, str | None]]) -> SetMembers:
        return self.uses.set_members(owner, scenario, sets)

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, tuple[str, ...]]:
        return self.holds.benchmark_item_ids(owner, benchmarks)

    def benchmark_counts(self, owner: str, benchmarks: Sequence[str]) -> dict[str, int]:
        return self.holds.benchmark_counts(owner, benchmarks)

    def collection_task_counts(self, owner: str, collections: Mapping[str, Sequence[str]]) -> dict[str, int]:
        return self.holds.collection_task_counts(owner, collections)

    def collection_counts(self, owner: str, benchmarks: Sequence[str]) -> tuple[dict[str, int], int]:
        return self.holds.collection_counts(owner, benchmarks)

    def update(
        self,
        owner: str,
        item_ids: Sequence[str],
        patch: Mapping[str, Any],
        *,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[StoredItem, ...]:
        return self.item_writes.update(owner, item_ids, patch, expected_revisions=expected_revisions)

    def update_lists(
        self,
        owner: str,
        item_ids: Sequence[str],
        changes: Mapping[str, ListChange],
        *,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[StoredItem, ...]:
        return self.item_writes.update_lists(owner, item_ids, changes, expected_revisions=expected_revisions)

    def join_set(self, owner: str, kind: str, name: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        return self.item_writes.join_set(owner, kind, name, item_ids)

    def scenario_generation(self, owner: str, scenario: str) -> str:
        return self.item_writes.scenario_generation(owner, scenario)

    def delete_scenario(self, owner: str, scenario: str) -> int:
        return self.deleted_items.delete_scenario(owner, scenario)

    def replace_task(
        self, owner: str, item_id: str, files: Path | TaskFilesReference, *, expected_digest: str | None = None
    ) -> StoredItem:
        with self.task_files.publication():
            return self.item_writes.replace_task(owner, item_id, files, expected_digest=expected_digest)

    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem:
        return self.item_writes.replace_trajectory(owner, item_id, content)

    def read_reference(self, owner: str, item_id: str) -> StoredItem | None:
        current = self.read(owner, item_id)
        if current is not None or self.deleted_items.lifecycle is None:
            return current
        return self.deleted_items.reference(owner, item_id)

    def deactivate_many(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        return self.deleted_items.delete_many(owner, item_ids)

    def delete(self, owner: str, item_id: str) -> bool:
        return self.deleted_items.delete(owner, item_id, permanent=self.deleted_items.lifecycle is not None)

    def delete_many(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        return self.deleted_items.delete_many(owner, item_ids, permanent=self.deleted_items.lifecycle is not None)

    def maintain(self) -> None:
        super().maintain()
        self.call_totals.fill_call_totals(CALL_TOTAL_FILL_SECONDS)
        self.segment_compaction.maintain()

    def referenced_task_files(self, candidates: set[tuple[str, str]]) -> set[tuple[str, str]]:
        """Read live and restorable tasks in one snapshot. Jobs and deferred evaluations can pin older versions."""
        items, deleted = self.items_table, self.deleted_table
        query = (
            select(items.c.owner, items.c.digest)
            .where(items.c.kind == "task")
            .union_all(select(deleted.c.owner, deleted.c.digest).where(deleted.c.kind == "task"))
        )
        with self.transaction(read_only=True) as connection:
            used = {(task_partition(owner), digest) for owner, digest in connection.execute(query)}
            if candidates <= used:
                return used
            keys = tuple(connection.scalars(select(self.job_directory_table.c.key)))
        directories = self.job_directories.directories
        for key in keys:
            uri = directories.read_directory_uri(f"{JOB_DATA_PREFIX}/{key}")
            if uri is not None:
                used.update((f.partition, f.digest) for f in job_task_files(directories.open_directory(uri)))
        if self.evaluation_task_pins is not None and not candidates <= used:
            # The evaluation owner identifies a service. Protect matching digests across all data owners.
            pinned = self.evaluation_task_pins.pinned_task_digests()
            used.update((partition, digest) for partition, digest in candidates if digest in pinned)
        return used

    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]:
        return self.item_reads.record_links(owner, item_ids)

    def record_trajectories(self, owner: str, item_ids: Sequence[str]) -> dict[str, tuple[tuple[str, int], ...]]:
        return self.item_reads.record_trajectories(owner, item_ids)

    def in_lock_order(
        self, connection: Connection, values: Sequence[Mapping[str, Any]]
    ) -> Sequence[Mapping[str, Any]]:
        """The ``data_item`` rows ``values`` in the order in which an insert can take them without a deadlock. A row
        whose place changes names its sequence, so the sequences keep the order of ``values``."""
        return list(values)

    def savepoint(self, connection: Connection) -> AbstractContextManager[object]:
        return connection.begin_nested()

    def write_new_items(self, connection: Connection, values: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        # SQLAlchemy has no ON CONFLICT construct for every dialect: each dialect's insert has its own.
        insert = sqlite_insert if self.sqlite else postgresql_insert
        statement = (
            insert(self.items_table)
            .on_conflict_do_nothing(index_elements=["owner", "item_id"])
            .returning(self.items_table.c.item_id, self.items_table.c.sequence)
        )
        # The rows are parameters, so the statement compiles once. SQLAlchemy puts them in input order into VALUES
        # lists, whose order gives the sequences that the rows do not name. A skipped row returns nothing, so the item
        # ID names each result.
        sequences = self.reserve_sequences(connection, [row["item_id"] for row in values])
        by_id = {row["item_id"]: row for row in values}
        rows: Sequence[Mapping[str, Any]] = values
        if sequences:
            rows = [{**by_id[item_id], "sequence": number} for item_id, number in sequences.items()]
        written = connection.execute(
            statement, rows, execution_options={"insertmanyvalues_page_size": ITEM_INSERT_ROWS}
        )
        return {item_id: int(sequence) for item_id, sequence in sorted(written, key=itemgetter(1))}

    def is_inference(self) -> ColumnElement[bool]:
        return item_is_inference(self.items_table, sqlite=self.sqlite)

    def item_content_bytes(self) -> ColumnElement[int]:
        # length(text) counts characters. Match the UTF-8 bytes that the writer and segment store count.
        content = self.items_table.c.content_json
        if self.sqlite:
            return func.length(cast(content, LargeBinary))
        return func.octet_length(func.convert_to(content, "UTF8"))

    def evaluation_id(self) -> ColumnElement[Any]:
        return item_evaluation_id(self.items_table, sqlite=self.sqlite)

    def has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return item_id_prefix(self.items_table, prefix, sqlite=self.sqlite)

    def use_has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        return use_id_prefix(self.uses_table, prefix, sqlite=self.sqlite)


class SQLiteDataStore(SQLDataStore):
    """The data store in a SQLite file, ``<directory>/data-store.sqlite3``, or in memory without a directory.

    ``connection`` runs the write transactions, one at a time under ``lock``; it is None once the store is closed. In
    a file, each read-only transaction runs on another connection, so with WAL it neither waits for a write nor delays
    one. ``read_connections`` holds ``READ_CONNECTIONS`` entries while no read runs, each an idle read connection, or
    None for a connection that is not open yet. A read takes an entry and gives its connection back. It holds
    ``read_turn`` while it waits for the entry, so a thread that reads without a pause cannot take each free entry
    before the threads that wait. In memory, a second connection would open another database, so there the reads also
    use ``connection`` under ``lock``.
    ``wal_file`` is the absolute path of the WAL of the file, or None in memory. A write empties it first when it has
    at least ``wal_limit_bytes`` bytes (``empty_large_wal``). A read that has its entry takes ``read_start`` while it
    begins its transaction and takes its snapshot, so no read gets a snapshot while a write holds it, and the write
    does not wait for a read that has no entry or no snapshot.
    """

    sqlite = True

    def __init__(
        self,
        directory: Path | None,
        task_files: TaskFileStore,
        segments: SegmentStore | None = None,
        job_directories: DirectoryStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        metadata = MetaData()
        tables = data_tables(metadata, sqlite=self.sqlite)
        if directory is not None and segments is None and job_directories is None:
            job_directories = LocalDirectoryStore(directory / "job-directories" / "directories")
        super().__init__(tables, task_files, segments, job_directories, job_directory_ttl_seconds, job_data_writers)
        with self.releasing_private_job_directory():
            self.wal_file = None if directory is None else directory.absolute() / "data-store.sqlite3-wal"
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
            self.connection: Connection | None = self.open_connection()
            # Last in, first out: reads that follow each other share one connection, and the others stay unopened.
            self.read_connections: LifoQueue[Connection | None] = LifoQueue()
            for _ in range(READ_CONNECTIONS):
                self.read_connections.put(None)
            self.read_turn = Lock()
            self.read_start = Lock()
            self.wal_limit_bytes = WAL_LIMIT_BYTES
            with self.connection.begin():
                # Serialize the table creation of concurrent openers.
                self.connection.exec_driver_sql("BEGIN IMMEDIATE")
                upgrade_schema(
                    self.connection, metadata, DATA_SCHEMA_STEPS, version_table=VERSION_TABLE, first_table="data_item"
                )
                self.call_totals.start_call_total_fill(self.connection)
                optimize_sqlite(self.connection)

    @contextmanager
    def transaction(
        self,
        *,
        read_only: bool = False,
        single_read: bool = False,
        segment_access: Literal["read", "reclaim"] | None = None,
    ) -> Iterator[Connection]:
        read_only = read_only or single_read
        if read_only and self.wal_file is not None:
            with self.read_connection() as connection:
                yield connection
        else:
            with self.lock:
                if self.connection is None:
                    raise ReefError("the data store is closed")
                if self.wal_file is not None:
                    self.empty_large_wal(self.connection, self.wal_file)
                committed = False
                try:
                    with self.connection.begin():
                        # Another process can hold the file: take the write lock now, within the busy timeout, so a read
                        # never has to upgrade to a write, which SQLite refuses at once under contention.
                        self.connection.exec_driver_sql("BEGIN" if read_only else "BEGIN IMMEDIATE")
                        yield self.connection
                        if not read_only and not single_read:
                            self.write_sync_revisions(self.connection)
                    committed = True
                finally:
                    self.finish_delete_mark(self.connection, committed=committed)

    @property
    def in_memory(self) -> bool:
        """Whether this SQLite store uses an in-memory database with no other connections."""
        return self.wal_file is None

    def data_version(self) -> int | None:
        """SQLite's ``PRAGMA data_version`` on the write connection of a file-backed store, or ``None`` in memory.

        It advances when another connection commits a write to the database file and does not change for commits made
        on this store's own write connection.
        """
        if self.wal_file is None:
            return None
        with self.lock:
            if self.connection is None:
                raise ReefError("the data store is closed")
            return int(self.connection.connection.execute("PRAGMA data_version").fetchone()[0])

    def open_connection(self) -> Connection:
        """A new connection to the database. The services of one host open the same file at once; the first switches
        it to WAL."""
        connection = self.engine.connect()
        if self.wal_file is not None:
            try:
                configure_sqlite_wal(
                    connection, str(self.engine.url.database), timeout_seconds=30.0, retry_seconds=0.01
                )
                connection.commit()
            except BaseException:
                connection.close()
                raise
        return connection

    @contextmanager
    def read_connection(self) -> Iterator[Connection]:
        """A read connection of the file for the block, which the block has alone, in a read-only transaction that
        already has its snapshot. It waits while ``READ_CONNECTIONS`` reads run. Raise ``ReefError`` when the store is
        closed."""
        with self.read_turn:
            connection = self.read_connections.get()
        try:
            with self.read_start:
                if self.connection is None:
                    raise ReefError("the data store is closed")
            if connection is None:
                connection = self.open_connection()
                connection.exec_driver_sql("PRAGMA query_only = ON")
                connection.commit()
            with connection.begin():
                with self.read_start:
                    # The store can close while the connection opens.
                    if self.connection is None:
                        raise ReefError("the data store is closed")
                    # The driver begins no transaction for a SELECT: without BEGIN, each read sees its own snapshot.
                    connection.exec_driver_sql("BEGIN")
                    # SQLite takes the snapshot at the first read, so read once while no write empties the WAL.
                    connection.exec_driver_sql("SELECT 1 FROM sqlite_master LIMIT 1").all()
                yield connection
        finally:
            self.read_connections.put(connection)

    def empty_large_wal(self, connection: Connection, wal_file: Path) -> None:
        """Move a WAL of at least ``wal_limit_bytes`` bytes into the database file and empty it. No read of this store
        begins meanwhile, so it waits only for the reads that run. When a read outlasts ``WAL_WAIT_MS``, such as one
        of another process, the WAL grows by ``WAL_LIMIT_BYTES`` more before the next attempt. The caller holds
        ``lock``, with no transaction on ``connection``."""
        size = wal_file.stat().st_size
        if size < self.wal_limit_bytes:
            return
        with self.read_start:
            busy_timeout_ms = connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one()
            connection.exec_driver_sql(f"PRAGMA busy_timeout = {WAL_WAIT_MS}")
            try:
                # The first column of the row is 1 when a read or another checkpoint blocked this one.
                blocked = connection.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)").scalar_one()
            finally:
                connection.exec_driver_sql(f"PRAGMA busy_timeout = {busy_timeout_ms}")
                connection.commit()
        self.wal_limit_bytes = size + WAL_LIMIT_BYTES if blocked else WAL_LIMIT_BYTES

    def metadata_string(self, key: str) -> ColumnElement[str]:
        path = f"$.{key}"
        metadata = self.items_table.c.metadata_json
        return case((func.json_type(metadata, path) == "text", func.json_extract(metadata, path)))

    def close(self) -> None:
        with self.lock:
            if self.connection is not None:
                connection, self.connection = self.connection, None
                # Take every entry, so that each running read ends first. Then give them back empty, so that a read
                # that still waits for one finds the store closed.
                for reader in [self.read_connections.get() for _ in range(READ_CONNECTIONS)]:
                    if reader is not None:
                        reader.close()
                    self.read_connections.put(None)
                connection.close()
                self.engine.dispose()
                if self.segments is not None:
                    self.segments.close()
                self.release_private_job_directory()


class PostgresDataStore(SQLDataStore):
    """The data store in a PostgreSQL schema. Deployments that name one database and schema share their items.

    ``advisory_lock_namespace`` scopes the advisory lock keys (``advisory_lock_namespace_of``)."""

    sqlite = False

    def __init__(
        self,
        database_url: str,
        task_files: TaskFileStore,
        *,
        schema: str = "reef_data",
        segments: SegmentStore | None = None,
        job_directories: DirectoryStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
        advisory_lock_namespace: str | None = None,
    ) -> None:
        validate_postgres_schema(schema)
        self.advisory_lock_namespace = advisory_lock_namespace_of(schema, advisory_lock_namespace)
        metadata = MetaData(schema=schema)
        tables = data_tables(metadata, sqlite=self.sqlite)
        super().__init__(tables, task_files, segments, job_directories, job_directory_ttl_seconds, job_data_writers)
        with self.releasing_private_job_directory():
            try:
                self.engine: Engine | None = create_engine(
                    postgres_url(database_url),
                    pool_pre_ping=True,
                    hide_parameters=True,
                    pool_size=POSTGRES_POOL_SIZE,
                    max_overflow=0,
                )
            except ModuleNotFoundError:
                raise ReefError("the PostgreSQL data store requires the reef-infra[postgres] extra") from None
            key = advisory_lock_key("reef-data-schema", namespace=self.advisory_lock_namespace)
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

    @contextmanager
    def transaction(
        self,
        *,
        read_only: bool = False,
        single_read: bool = False,
        segment_access: Literal["read", "reclaim"] | None = None,
    ) -> Iterator[Connection]:
        if self.engine is None:
            raise ReefError("the data store is closed")
        if single_read and segment_access is not None:
            raise ValueError("a segment lock needs a transaction")
        isolation = "AUTOCOMMIT" if single_read else "REPEATABLE READ" if read_only else "READ COMMITTED"
        try:
            pooled = self.engine.connect()
        except PoolTimeoutError:
            # This caller waited in vain: the log names the threads that hold the connections.
            self.holders.report()
            raise
        with (
            self.holders.holding(),
            pooled.execution_options(isolation_level=isolation) as connection,
        ):
            committed = False
            try:
                with connection.begin():
                    if self.segments is not None and segment_access is not None:
                        # LOCK precedes the first snapshot. Readers and publishers can overlap. Only reclamation waits.
                        mode = "EXCLUSIVE" if segment_access == "reclaim" else "ROW SHARE"
                        table = connection.dialect.identifier_preparer.format_table(self.segment_table)
                        connection.exec_driver_sql(f"LOCK TABLE {table} IN {mode} MODE")
                    yield connection
                    if not read_only and not single_read:
                        self.write_sync_revisions(connection)
                committed = True
            finally:
                self.finish_delete_mark(connection, committed=committed)

    def reserve_sequences(self, connection: Connection, item_ids: Sequence[str]) -> dict[str, int]:
        # An insert waits for another transaction that inserted the same ID, until that one ends. So two transactions
        # that insert the same IDs must take them in one order, which is the ID order.
        ordered = sorted(item_ids)
        if ordered == list(item_ids):
            return {}
        table = connection.dialect.identifier_preparer.format_table(self.items_table)
        next_sequence = func.nextval(func.pg_get_serial_sequence(table, self.items_table.c.sequence.name))
        reserved = sorted(connection.scalars(select(next_sequence).select_from(func.generate_series(1, len(ordered)))))
        sequences = dict(zip(item_ids, reserved, strict=True))
        return {item_id: sequences[item_id] for item_id in ordered}

    def metadata_string(self, key: str) -> ColumnElement[str]:
        metadata = cast(self.items_table.c.metadata_json, JSONB)
        return case((func.jsonb_typeof(metadata[key]) == "string", metadata[key].astext))

    @contextmanager
    def pack_lock(self, owner: str) -> Iterator[bool]:
        # A session lock on its own connection: a pack runs several transactions and writes segments between them.
        if self.engine is None:
            raise ReefError("the data store is closed")
        key = advisory_lock_key("reef-data-pack", owner, namespace=self.advisory_lock_namespace)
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
            key = advisory_lock_key("reef-data-use", owner, scenario, namespace=self.advisory_lock_namespace)
            lock = func.pg_advisory_xact_lock(key) if scenario in alone else func.pg_advisory_xact_lock_shared(key)
            connection.execute(select(lock))

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None
            if self.segments is not None:
                self.segments.close()
            self.release_private_job_directory()


__all__ = [
    "PostgresDataStore",
    "SQLDataStore",
    "SQLiteDataStore",
]

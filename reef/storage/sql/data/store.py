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

``SQLDataStore`` holds the database of these operations (``SQLDataDatabase``), and gives each operation of ``DataStore``
to the object of its module: ``reads``, ``writes``, ``trajectory_writes``, ``deletes``, ``uses``, ``sets``,
``call_totals``, ``retention``, ``compaction`` and ``job_directories``. The SQLite and PostgreSQL subclasses supply the
connections, the locks and the SQL of their dialect.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from sqlalchemy import select

from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind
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
from reef.storage.sql.data.postgres import PostgresDataDatabase
from reef.storage.sql.data.reads import ItemReads
from reef.storage.sql.data.retention import RecordRetention
from reef.storage.sql.data.sets import ItemSets
from reef.storage.sql.data.sqlite import SQLiteDataDatabase
from reef.storage.sql.data.stored_sets import SQLStoredSets
from reef.storage.sql.data.task_holds import SQLTaskHolds
from reef.storage.sql.data.trajectory_writes import SQLTrajectoryWrites
from reef.storage.sql.data.uses import SQLItemUses
from reef.storage.sql.data.writes import ItemWrites

#: The seconds that one ``maintain`` gives ``CallTotals.fill_call_totals``; the next call goes on where it stopped.
CALL_TOTAL_FILL_SECONDS = 240.0


class SQLDataStore(DataStore, RolloutTrajectoryReads):
    """A data store in a SQL database, whose operations are objects that share the database.

    Values: ``database`` holds the tables and runs the transactions (``SQLDataDatabase``), and the store closes it.
    Each operation of ``DataStore`` is a method of one object of the store, which runs its SQL in those transactions:
    ``item_reads``, ``item_writes``, ``deleted_items``, ``uses``, ``holds``, ``call_totals``, ``task_holds``,
    ``trajectory_writes``, ``record_retention`` and ``segment_compaction``. Its ``job_directories`` record their uses in the table
    ``data_job_directory`` (``SQLJobDirectoryUses``). They are in ``job_directories`` when given, else in the
    ``directories`` of the segment store, else in a new temporary directory, ``private_job_directory``, that the store
    removes when it closes.

    Item changes and their scenario uses commit together. A job directory's first use commits before publication.
    A failed publication can leave a use record and files. Expiration removes both after their last use.
    ``create`` inserts first and compares digests after, so two creates of one ID at once end in a no-op or an
    ``ItemConflictError``, never in a failed insert. ``create``, ``update`` and ``delete`` take ``lock_scenarios`` for
    the scenarios that they give a use or whose trajectory nodes they change. Concurrent creates of one owner and one
    set of scenarios in this process share one transaction (a group commit), because only one of them can hold
    the lock at a time. The store closes its segment store with itself. When the constructor raises, it closes
    ``database`` and leaves the segment store to the caller.

    Purpose: the deployment's data store, in SQLite (``SQLiteDataStore``) or PostgreSQL (``PostgresDataStore``).
    """

    def __init__(
        self,
        database: SQLDataDatabase,
        job_directories: DirectoryStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        self.database = database
        self.task_files = database.task_files
        self.private_job_directory: Path | None = None
        try:
            if job_directories is None and database.segments is not None:
                job_directories = database.segments.directories
            if job_directories is None:
                self.private_job_directory = Path(tempfile.mkdtemp(prefix="reef-job-directories-"))
                # A directory below it: the store flushes the one above its root, and the system's may not be readable.
                job_directories = LocalDirectoryStore(self.private_job_directory / "directories")
            self.job_directories = JobDirectories(
                job_directories,
                database.task_files,
                SQLJobDirectoryUses(database),
                ttl_seconds=job_directory_ttl_seconds,
                writers=job_data_writers,
            )
        except BaseException:
            # No caller gets a store that failed to start, so no caller can close it.
            self.release_private_job_directory()
            database.close()
            raise
        self.holds: ItemSets = ItemSets(database)
        self.uses: SQLItemUses = SQLItemUses(database, self.holds)
        self.call_totals: CallTotals = CallTotals(database)
        self.item_reads = ItemReads(database)
        self.deleted_items: ItemDeletes = ItemDeletes(database, self.uses, self.holds, self.call_totals)
        self.item_writes = ItemWrites(database, self.uses, self.holds, self.call_totals, self.deleted_items)
        self.stored_sets: SQLStoredSets = SQLStoredSets(database, self.holds)
        self.task_holds: SQLTaskHolds = SQLTaskHolds(database, self.item_writes)
        self.trajectory_writes: SQLTrajectoryWrites = SQLTrajectoryWrites(database, self.item_writes, self.stored_sets)
        self.record_retention: RecordRetention = RecordRetention(database, self.deleted_items)
        self.segment_compaction = SegmentCompaction(database)
        self.task_collections = SQLTaskCollections(database, self.holds)

    def release_private_job_directory(self) -> None:
        """Delete the job directory that this store made for itself, if it made one. A second call does nothing."""
        if self.private_job_directory is not None:
            shutil.rmtree(self.private_job_directory)
            self.private_job_directory = None

    def close(self) -> None:
        if self.database.close():
            if self.database.segments is not None:
                self.database.segments.close()
            self.release_private_job_directory()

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
        with self.database.transaction(read_only=True) as connection:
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
        items, deleted = self.database.items_table, self.database.deleted_table
        query = (
            select(items.c.owner, items.c.digest)
            .where(items.c.kind == "task")
            .union_all(select(deleted.c.owner, deleted.c.digest).where(deleted.c.kind == "task"))
        )
        with self.database.transaction(read_only=True) as connection:
            used = {(task_partition(owner), digest) for owner, digest in connection.execute(query)}
            if candidates <= used:
                return used
            keys = tuple(connection.scalars(select(self.database.job_directory_table.c.key)))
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


class SQLiteDataStore(SQLDataStore):
    """The data store in a SQLite file, ``<directory>/data-store.sqlite3``, or in memory without a directory
    (``SQLiteDataDatabase``). With a directory and no segment store, the job data directories are in
    ``<directory>/job-directories`` by default, so they outlive a restart. ``migrate`` converts the calls of an earlier
    Reef first (``TokenIdMigration``); without it, such a store is a ``ReefError``."""

    def __init__(
        self,
        directory: Path | None,
        task_files: TaskFileStore,
        segments: SegmentStore | None = None,
        job_directories: DirectoryStore | None = None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
        *,
        migrate: bool = False,
    ) -> None:
        if directory is not None and segments is None and job_directories is None:
            job_directories = LocalDirectoryStore(directory / "job-directories" / "directories")
        database = SQLiteDataDatabase(directory, task_files, segments, migrate=migrate)
        super().__init__(database, job_directories, job_directory_ttl_seconds, job_data_writers)


class PostgresDataStore(SQLDataStore):
    """The data store in a PostgreSQL schema (``PostgresDataDatabase``). Deployments that name one database and schema
    share their items. ``advisory_lock_namespace`` scopes the advisory lock keys. ``migrate`` is as in
    ``SQLiteDataStore``."""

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
        migrate: bool = False,
    ) -> None:
        database = PostgresDataDatabase(
            database_url,
            task_files,
            segments,
            schema=schema,
            advisory_lock_namespace=advisory_lock_namespace,
            migrate=migrate,
        )
        super().__init__(database, job_directories, job_directory_ttl_seconds, job_data_writers)


__all__ = [
    "PostgresDataStore",
    "SQLDataStore",
    "SQLiteDataStore",
]

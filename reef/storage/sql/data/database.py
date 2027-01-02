"""The database of the SQL data store (``SQLDataDatabase``): its tables and state, the hooks of each SQL database,
and the row reads and segment writes that the operations of the store share."""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from operator import itemgetter
from threading import Lock
from typing import Any, Literal, NamedTuple

from sqlalchemy import LargeBinary, Text, any_, bindparam, cast, func, insert, select
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.dml import Insert, ReturningInsert
from sqlalchemy.sql.elements import ColumnElement

from reef.core.trajectory.atif_calls import provider_payload
from reef.protocol.base import ReefError
from reef.storage.data.items import StoredItem
from reef.storage.data.segments import (
    SegmentLine,
    SegmentNotFoundError,
    SegmentPartition,
    SegmentStore,
    segment_lines,
)
from reef.storage.data.tasks import TaskFileStore
from reef.storage.sql.data.tables import (
    DataTables,
    item_evaluation_id,
    item_id_in,
    item_id_prefix,
    item_is_inference,
    use_id_prefix,
)
from reef.storage.sql.data.trajectory_nodes import NodeContent, TrajectoryNodes, row_line
from reef.storage.sql.postgres_engine import NO_ANSWER
from reef.storage.sql.setup import sqlite_filter
from reef.storage.sql.statements import Statements
from reef.storage.sql.tables import ScopedTable, batches

#: The most rows that one statement inserts into ``data_item``. A row can hold the whole content of an item, so this
#: also bounds the bytes of the statement.
ITEM_INSERT_ROWS = 45
#: The ``Connection.info`` flag marking a transaction that deleted or purged rows in ``data_item`` or
#: ``data_deleted_item``.
DELETED_ROWS_INFO_KEY = "reef_deleted_rows"
#: Owner and scenario pairs whose uses changed in the current transaction.
SYNC_SCOPES_INFO_KEY = "reef_sync_scopes"
#: The ``Connection.info`` flag marking a transaction that inserted, purged, or restored rows in ``data_deleted_item``.
INACTIVE_ROWS_INFO_KEY = "reef_inactive_rows_changed"


class ItemText(NamedTuple):
    """The stored content of one item, before it is parsed.

    Values: ``content_json`` is the text of the ``content_json`` column as the database holds it, or None for an item
    without content, such as a task. Reef writes only JSON there, but this type does not check the text, because the
    check is the parse. ``node`` is the content of the item's trajectory node when the item is a record with a message
    list, else None.

    Purpose: ``SQLDataDatabase.read_rows`` reads it in a transaction. ``stored_items`` parses it after the
    transaction, because the parse can take much longer than the read.
    """

    content_json: str | None
    node: NodeContent | None


def stored_items(rows: Sequence[RowMapping], texts: Mapping[int, ItemText] | None = None) -> tuple[StoredItem, ...]:
    """The items of the ``data_item`` rows ``rows``, in order. With the ``texts`` of the rows
    (``SQLDataDatabase.read_rows``), each has its content, with a record payload rendered from its trajectory node.
    Without, each item's content is None. Raise ``json.JSONDecodeError`` for a ``content_json`` that is not JSON,
    which only a damaged database holds."""
    items: list[StoredItem] = []
    for row in rows:
        content = None
        if texts is not None:
            text = texts[int(row["sequence"])]
            content = None if text.content_json is None else json.loads(text.content_json)
            if content is not None and text.node is not None:
                content["payload"] = provider_payload(text.node.atif_call())
        items.append(
            StoredItem(
                row["sequence"],
                row["owner"],
                row["item_id"],
                json.loads(row["metadata_json"]),
                row["digest"],
                content,
                metadata_revision=int(row["metadata_revision"]),
            )
        )
    return tuple(items)


class SQLDataDatabase(ABC):
    """The database of a SQL data store: its tables, its task files and segments, its transactions, and the reads and writes of rows that the operations of the store share.

    Values: ``sqlite`` is ``True`` for SQLite and ``False`` for PostgreSQL. The tables are those of ``data_tables``, in its order, each as ``<name>_table``. ``segments`` is None, or
    the segment store that keeps the content of trajectory items and nodes in the partition of each owner.
    ``delete_generation`` advances once a
    transaction marked with ``mark_delete`` commits (``finish_delete_mark``), letting ``RecordRetention.prune``
    detect in-process deletes and purges in O(1) time. ``data_version`` optionally exposes a backend
    external-commit counter; ``statements`` holds the frequent statements on its tables; ``in_memory`` reports whether the database has no external writers. A subclass
    (``SQLiteDataDatabase``, ``PostgresDataDatabase``) gives ``transaction``, ``savepoint``, ``close``,
    ``metadata_string`` and, where transactions run at once, ``reserve_sequences``, ``lock_scenarios`` and ``pack_lock``.

    Purpose: ``SQLDataStore`` holds one and gives it to the objects of its operations (``ItemReads``, ``ItemWrites``
    and the others), which run their SQL in its transactions. They see no operation of each other through it.
    """

    #: Whether the database is SQLite; else it is PostgreSQL. Each subclass sets it.
    sqlite: bool

    def __init__(
        self,
        tables: DataTables,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
    ) -> None:
        self.items_table = tables.items
        self.uses_table = tables.uses
        self.nodes_table = tables.nodes
        self.segment_table = tables.segments
        self.job_directory_table = tables.job_directories
        self.generations_table = tables.generations
        self.losses_table = tables.losses
        self.collections_table = tables.collections
        self.holds_table = tables.holds
        self.item_sets_table = tables.item_sets
        self.deleted_table = tables.deleted
        self.call_totals_table = tables.call_totals
        self.call_total_fill_table = tables.call_total_fill
        self.stored_sets_table = tables.stored_sets
        self.segment_reclaim_table = tables.segment_reclaims
        self.sync_revisions_table = tables.sync_revisions
        self.task_files = task_files
        self.segments = segments
        self.statements = Statements()
        self.delete_generation_lock = Lock()
        self.delete_generation = 0
        self.inactive_generation = 0

    def mark_sync(self, connection: Connection, owner: str, scenarios: Iterable[str]) -> None:
        """Coalesce use changes until the transaction has finished taking its item and scenario locks."""
        scopes = connection.info.setdefault(SYNC_SCOPES_INFO_KEY, set())
        scopes.update((owner, scenario) for scenario in scenarios)

    def write_sync_revisions(self, connection: Connection) -> None:
        """Publish one new token per changed scope, in lock order, as the last write before commit.

        A fresh token also distinguishes the first change after a scenario was deleted and recreated.
        No consumer deletes or updates this row when it wakes a trainer.
        """
        scopes = connection.info.pop(SYNC_SCOPES_INFO_KEY, None)
        if not scopes:
            return
        table = self.sync_revisions_table

        def build() -> Insert:
            upsert = sqlite_insert(table) if self.sqlite else postgresql_insert(table)
            return upsert.on_conflict_do_update(
                index_elements=[table.c.owner, table.c.scenario],
                set_={"revision": upsert.excluded.revision, "changed_at": upsert.excluded.changed_at},
            )

        now = time.time()
        connection.execute(
            self.statements.get(("write sync revisions",), build),
            [
                {"owner": owner, "scenario": name, "revision": uuid.uuid4().hex, "changed_at": now}
                for owner, name in sorted(scopes)
            ],
            execution_options=NO_ANSWER,
        )

    def mark_delete(self, connection: Connection) -> None:
        """Record that ``connection`` deleted or purged rows so ``delete_generation`` advances once it commits."""
        connection.info[DELETED_ROWS_INFO_KEY] = True

    def mark_inactive_change(self, connection: Connection) -> None:
        """Record that ``connection`` changed ``data_deleted_item`` so both generation counters advance on commit."""
        connection.info[DELETED_ROWS_INFO_KEY] = True
        connection.info[INACTIVE_ROWS_INFO_KEY] = True

    def mutation_generations(self) -> tuple[int, int]:
        """Return ``(delete_generation, inactive_generation)`` read atomically under ``delete_generation_lock``."""
        with self.delete_generation_lock:
            return self.delete_generation, self.inactive_generation

    def finish_delete_mark(self, connection: Connection, *, committed: bool) -> None:
        """Clear pending mutation markers on ``connection`` and advance generations when it committed.

        Skip ``connection.info`` when ``connection.invalidated`` is true, because reading ``info`` on an invalidated
        connection checks out a new pooled connection and an invalidated connection did not commit.
        """
        if connection.invalidated:
            return
        connection.info.pop(SYNC_SCOPES_INFO_KEY, None)
        deleted = connection.info.pop(DELETED_ROWS_INFO_KEY, False)
        inactive_changed = connection.info.pop(INACTIVE_ROWS_INFO_KEY, False)
        if committed and (deleted or inactive_changed):
            with self.delete_generation_lock:
                if deleted:
                    self.delete_generation += 1
                if inactive_changed:
                    self.inactive_generation += 1

    @property
    def in_memory(self) -> bool:
        """Whether this database lives only in this store instance's memory with no external writers."""
        return False

    def data_version(self) -> int | None:
        """The backend's external-commit version counter, or ``None`` when the backend does not expose one."""
        return None

    @abstractmethod
    def close(self) -> bool:
        """End the connections; each later transaction raises ``ReefError``. Return whether this call closed the
        database: False when it was closed already."""

    @abstractmethod
    @contextmanager
    def transaction(
        self,
        *,
        read_only: bool = False,
        single_read: bool = False,
        segment_access: Literal["read", "reclaim"] | None = None,
    ) -> Iterator[Connection]:
        """One transaction: commit when the block ends, roll back when it raises.

        A ``single_read`` block issues just one read statement, which needs no explicit transaction on PostgreSQL.
        A ``read_only`` transaction reads one snapshot in all its statements, so a concurrent ``delete`` cannot
        remove a row between two of them. A transaction with ``segment_access="read"`` reads segment files before it
        ends, and no ``reclaim`` transaction runs beside it. SQLite does not promise that for a ``read_only`` one,
        whose snapshot can then name a file that is gone (``read_rows``). Reclamation rechecks the catalog before it
        deletes a file."""

    @abstractmethod
    def savepoint(self, connection: Connection) -> AbstractContextManager[object]:
        """A part of the transaction of ``connection``. When the block raises, only its writes are rolled back and only
        its locks released."""

    def reserve_sequences(self, connection: Connection, item_ids: Sequence[str]) -> dict[str, int]:
        """The sequences for new items with the different IDs ``item_ids``, in the order of ``item_ids``, by item ID in
        the order in which the transaction must insert them. Empty when it can insert them in the order given: always
        in a store whose transactions already run one at a time."""
        return {}

    def write_new_items(self, connection: Connection, values: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        """Insert the ``data_item`` rows ``values``, at least one, each with its own ID, unless the owner has its ID already;
        return the sequence of each row that it inserted, by item ID and in rising order. They keep the order of ``values``, and
        two calls that insert the same IDs at once do not deadlock, in whatever order they name them. The rows go to the database in several
        statements, so their number has no limit of one statement's variables.

        The insert never fails on the unique ``(owner, item_id)``: a row that another transaction inserts first wins,
        and the caller compares digests after the insert.
        """

        def build() -> ReturningInsert[str, int]:
            # SQLAlchemy has no ON CONFLICT construct for every dialect: each dialect's insert has its own.
            dialect_insert = sqlite_insert if self.sqlite else postgresql_insert
            return (
                dialect_insert(self.items_table)
                .on_conflict_do_nothing(index_elements=["owner", "item_id"])
                .returning(self.items_table.c.item_id, self.items_table.c.sequence)
            )

        statement = self.statements.get(("write new items",), build)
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

    def lock_scenarios(
        self,
        connection: Connection,
        owner: str,
        scenarios: Iterable[str],
        *,
        shared: Iterable[str] = (),
        held_now: bool = True,
    ) -> None:
        """Serialize the writes that name each of ``scenarios`` of ``owner``, until the transaction ends. Take the locks
        in sorted order, so that writers do not deadlock.

        Sequence order is then commit order, so a reader that pages with ``after`` misses no item. ``shared`` names
        the scenarios that this write locks shared (``shared_scenarios``): such writes do not wait for each other,
        and each waits for the writes that lock that scenario alone. The transaction holds the locks when this returns.
        Without ``held_now``, it holds them from its next statement on, which saves a wait for the database. The default does nothing, for a store whose
        transactions already run one at a time.
        """
        return

    @abstractmethod
    def metadata_string(self, key: str) -> ColumnElement[str]:
        """The string under ``key`` in the ``metadata_json`` of an item row, or NULL when the value there is not a
        string. ``key`` passes ``GROUP_KEY``."""

    def evaluation_id(self) -> ColumnElement[Any]:
        """The ``evaluation_id`` of the metadata of an item row, as the index ``data_item_by_evaluation_sequence``
        holds it (``item_evaluation_id``)."""
        return item_evaluation_id(self.items_table, sqlite=self.sqlite)

    def has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        """The condition that the ``item_id`` of an item row starts with ``prefix``, in the form of an index
        (``item_id_prefix``)."""
        return item_id_prefix(self.items_table, prefix, sqlite=self.sqlite)

    def has_id_in(self, item_ids: Sequence[str]) -> ColumnElement[bool]:
        """The condition that the ``item_id`` of an item row is one of ``item_ids``, in the form of an index
        (``item_id_in``)."""
        return item_id_in(self.items_table, item_ids, sqlite=self.sqlite)

    def use_has_id_prefix(self, prefix: str) -> ColumnElement[bool]:
        """The condition that the ``item_id`` of a use row starts with ``prefix``, in a form that no index of the
        uses serves (``use_id_prefix``)."""
        return use_id_prefix(self.uses_table, prefix, sqlite=self.sqlite)

    def is_inference(self) -> ColumnElement[bool]:
        """The condition that an item row is a record item of the source ``inference``, which ``RecordRetention.prune``
        counts and deletes (``item_is_inference``)."""
        return item_is_inference(self.items_table, sqlite=self.sqlite)

    def item_content_bytes(self) -> ColumnElement[int]:
        """The UTF-8 size of inline item content, or NULL when the row has no inline content."""
        # length(text) counts characters. Match the UTF-8 bytes that the writer and segment store count.
        content = self.items_table.c.content_json
        if self.sqlite:
            return func.length(cast(content, LargeBinary))
        return func.octet_length(func.convert_to(content, "UTF8"))

    @contextmanager
    def pack_lock(self, owner: str) -> Iterator[bool]:
        """Try to take the lock that lets one caller at a time ``pack`` the content of ``owner``; yield whether it
        took it. The lock holds until the block ends. The default always takes it, for a store whose transactions
        already run one at a time."""
        yield True

    def partition(self, owner: str) -> SegmentPartition | None:
        """The segment partition of ``owner``, or None without a segment store."""
        return None if self.segments is None else SegmentPartition(self.segments, owner)

    def trajectory_nodes(self, owner: str) -> TrajectoryNodes:
        """The trajectory nodes of the record items of ``owner``."""
        nodes = ScopedTable(self.nodes_table, {"owner": owner})
        return TrajectoryNodes(nodes, self.partition(owner), self.statements)

    def rows(
        self,
        connection: Connection,
        owner: str,
        item_ids: Sequence[str],
        *,
        lock: bool = False,
        content: bool = True,
    ) -> dict[str, RowMapping]:
        """The rows of ``item_ids`` by item ID. With ``lock``, the transaction holds them until it ends, in item ID
        order, so that two transactions that lock the same rows do not deadlock. With ``content=False``, select only
        the metadata columns used by ``stored_items`` without texts and existence checks.

        The IDs go to the database in lists of at most ``IN_LIST_SIZE``, so the number of IDs has no limit of one
        statement's variables. On a database with row locks, the IDs go as one array in one statement instead:
        the statement takes one variable for the whole list, and only one statement locks every row in the
        database's own order of the IDs."""
        items = self.items_table
        columns = (
            (items,)
            if content
            else (
                items.c.sequence,
                items.c.owner,
                items.c.item_id,
                items.c.metadata_json,
                items.c.metadata_revision,
                items.c.digest,
            )
        )
        if lock and connection.dialect.name != "sqlite":
            statement = (
                select(*columns)
                .where(
                    items.c.owner == owner,
                    items.c.item_id == any_(bindparam("lock_item_ids", type_=ARRAY(Text), value=list(item_ids))),
                )
                .order_by(items.c.item_id)
                .with_for_update()
            )
            return {row["item_id"]: row for row in connection.execute(statement).mappings()}
        found: dict[str, RowMapping] = {}
        for ids in batches(item_ids):
            statement = select(*columns).where(items.c.owner == owner, self.has_id_in(ids))
            if lock:
                statement = statement.order_by(items.c.item_id).with_for_update()
            found.update((row["item_id"], row) for row in connection.execute(statement).mappings())
        return found

    def read_rows(
        self, owner: str, select_rows: Callable[[Connection], Sequence[RowMapping]], *, content: bool
    ) -> tuple[Sequence[RowMapping], dict[int, ItemText] | None]:
        """The ``data_item`` rows of ``owner`` that ``select_rows`` gives, and with ``content`` their ``item_texts``,
        all from one snapshot. The transaction has ended when it returns, so ``stored_items`` parses the texts
        without a connection."""
        if not content:
            with self.transaction(read_only=True) as connection:
                return select_rows(connection), None
        try:
            with self.transaction(read_only=True, segment_access="read") as connection:
                rows = select_rows(connection)
                return rows, self.item_texts(connection, owner, rows)
        except SegmentNotFoundError:
            # Another write moved the content of an item, and then a reclaim deleted the segment that the snapshot
            # names. Read again while no reclaim can run; a segment that is still missing is lost.
            with self.transaction(segment_access="read") as connection:
                rows = select_rows(connection)
                return rows, self.item_texts(connection, owner, rows)

    def item_texts(self, connection: Connection, owner: str, rows: Sequence[RowMapping]) -> dict[int, ItemText]:
        """The stored content of the items of the ``data_item`` rows ``rows`` of ``owner``, by sequence: from the
        segment line of the item, or from its row, and from its trajectory node."""
        nodes = self.trajectory_nodes(owner).contents(
            connection, (int(row["sequence"]) for row in rows if row["message_field"] is not None)
        )
        packed = {int(row["sequence"]): line for row in rows if (line := row_line(row)) is not None}
        partition = self.partition(owner)
        if packed and partition is None:
            raise ReefError("an item's content is in a segment, but the data store has no segment store")
        lines = (
            dict(zip(packed, partition.read_text(list(packed.values())), strict=True))
            if packed and partition is not None
            else {}
        )
        texts: dict[int, ItemText] = {}
        for row in rows:
            sequence = int(row["sequence"])
            node = None if row["message_field"] is None else nodes[sequence]
            texts[sequence] = ItemText(lines.get(sequence, row["content_json"]), node)
        return texts

    def owner_by_sequence(self, owner: str) -> ColumnElement[bool]:
        """Filter the owner after a primary-key lookup. SQLite can otherwise scan one owner's whole history."""
        column = self.items_table.c.owner
        return (sqlite_filter(column) if self.sqlite else column) == owner

    def metadata_of(self, connection: Connection, owner: str, sequences: Sequence[int]) -> dict[int, dict[str, Any]]:
        """The metadata of the items of ``owner`` with ``sequences``, by sequence."""
        items = self.items_table
        metadata: dict[int, dict[str, Any]] = {}
        for batch in batches(dict.fromkeys(sequences)):
            for sequence, text in connection.execute(
                select(items.c.sequence, items.c.metadata_json).where(
                    self.owner_by_sequence(owner), items.c.sequence.in_(batch)
                )
            ):
                metadata[int(sequence)] = json.loads(text)
        return metadata

    def check_segments(self, connection: Connection, owner: str, segment_ids: Iterable[str]) -> None:
        """Keep each staged file available until its publication commits.

        Cleanup can unlink a file and then lose its database transaction. Its catalog entry survives that rollback.
        Check one byte of each file while holding the row locks that exclude cleanup. The segment store checks the
        place that keeps the files (``SegmentStore.check_readable``), so a cached byte does not pass.
        """
        segment = self.segment_table
        for batch in batches(sorted(set(segment_ids))):
            held = connection.scalars(
                select(segment.c.segment_id)
                .where(segment.c.owner == owner, segment.c.segment_id.in_(batch))
                .order_by(segment.c.segment_id)
                .with_for_update(read=True)
            )
            missing = set(batch).difference(held)
            if missing:
                raise SegmentNotFoundError(f"segment {min(missing)!r} of {owner!r} was reclaimed before publication")
            if self.segments is None:
                raise ReefError("a segment pointer needs a segment store")
            self.segments.check_readable(owner, batch)

    def write_segment(self, partition: SegmentPartition, lines: Sequence[str]) -> tuple[SegmentLine, ...]:
        """Write ``lines`` as a new segment of ``partition``, and return the place of each line.

        The ``data_segment`` row commits before the segment is written, so ``maintain`` deletes the segment later
        when no row comes to use it. The write holds no database transaction or lock. After it, the row must still be
        in ``data_segment``: then a later delete of the segment finds the written bytes. Without the row, a delete
        started while the write ran and can have ended before the bytes were there, so this call deletes them and
        raises ``SegmentNotFoundError``.
        """
        segment_id = uuid.uuid4().hex
        data, places = segment_lines(segment_id, lines)
        segment = self.segment_table
        with self.transaction() as connection:
            connection.execute(
                insert(segment).values(
                    owner=partition.partition, segment_id=segment_id, created_at=time.time(), byte_count=len(data)
                )
            )
        partition.store.write(partition.partition, segment_id, data)
        with self.transaction(read_only=True) as connection:
            staged = connection.scalar(
                select(segment.c.segment_id).where(
                    segment.c.owner == partition.partition, segment.c.segment_id == segment_id
                )
            )
        if staged is None:
            partition.store.delete(partition.partition, segment_id)
            raise SegmentNotFoundError(f"segment {segment_id!r} was reclaimed during its write")
        return places

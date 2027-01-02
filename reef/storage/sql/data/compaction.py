"""The compaction of the content of the SQL data store into segments, and the delete of unused segments."""

from __future__ import annotations

import time

from sqlalchemy import Table, and_, bindparam, delete, exists, func, insert, select, update
from sqlalchemy.engine import RowMapping
from sqlalchemy.sql.elements import ColumnElement

from reef.storage.data.segments import SegmentLine
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.tables import node_of_scenario_call
from reef.storage.sql.data.trajectory_nodes import SEGMENT_COLUMNS, node_line
from reef.storage.sql.data.writes import CREATE_SEGMENT_BYTES

#: The content bytes that an owner's rows hold before ``maintain`` moves them into one segment.
PACK_BYTES = 64 * 2**20
#: The rows that ``pack`` reads from the database at a time.
PACK_READ_ROWS = 16
#: Bound the publication transaction even for a backlog of small record envelopes.
ARCHIVE_ROWS = 4096
#: The age in seconds after which ``maintain`` deletes a segment that no row uses. A new segment has no rows
#: until the transaction that writes them commits.
UNUSED_SEGMENT_SECONDS = 24 * 3600


def unlocked_row(key: ColumnElement[int], matches: ColumnElement[bool]) -> ColumnElement[bool]:
    """The condition of an UPDATE that it changes the one row of ``matches``, whose unique column is ``key``, unless
    another transaction holds that row.

    A compaction moves rows in the order of their sequences. Other writes lock items in item ID order, so a
    compaction that waited for a row could deadlock with them. It waits for none: the next one moves the row.
    ``matches`` stands outside the subquery too, because the index of the nodes begins with the owner.
    """
    free = select(key).where(matches).correlate(None).with_for_update(skip_locked=True)
    return and_(matches, key == free.scalar_subquery())


class SegmentCompaction:
    """The segments of the content of a data store: their compaction, and the delete of the unused ones.

    Values: ``database`` is the data store's database, with its segment store ``database.segments``, or None.
    ``data_segment`` lists each segment that the store wrote, with its size and creation time.

    Purpose: ``SQLDataStore.maintain`` calls ``maintain``. It moves the content of an owner from the rows into
    segments (``pack``), merges the segments of small writes (``merge_small_segments``), and deletes the segments
    that no row uses (``delete_unused_segments``).
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def waiting_content(self) -> tuple[tuple[Table, ColumnElement[int], ColumnElement[bool]], ...]:
        """For the items and for the nodes: the table, the content bytes of a row, and the condition of the rows
        whose content the database holds and a segment can hold."""
        items, nodes = self.database.items_table, self.database.nodes_table
        return (
            (
                items,
                self.database.item_content_bytes(),
                and_(items.c.kind == "trajectory", items.c.content_json.is_not(None)),
            ),
            (nodes, nodes.c.body_bytes, nodes.c.entries_json.is_not(None)),
        )

    def pack(self, owner: str) -> int:
        """Move content of ``owner`` from the database into segments, oldest first, while at least ``PACK_BYTES`` of
        it waits, and return the number of rows moved. Each segment holds at least ``PACK_BYTES``. A row that another
        transaction holds stays for the next call (``unlocked_row``).

        The caller holds ``pack_lock(owner)``, so no other call moves the same rows at once.
        """
        return sum(self.pack_table(owner, table, size, waiting) for table, size, waiting in self.waiting_content())

    def archive_records(self, max_bytes: int) -> None:
        """Move excess inline inference content to segments. Keep the rows and the node graph.

        Bound the sweep to the sequences present at its start. Each owner can have a partial final segment.
        A concurrent pack or delete can reduce the excess. A busy owner waits for the next sweep.
        """
        items, nodes = self.database.items_table, self.database.nodes_table
        sources = (
            (
                items,
                items.c.sequence,
                self.database.item_content_bytes(),
                self.database.is_inference() & items.c.content_json.is_not(None),
            ),
            (
                nodes,
                nodes.c.node_sequence,
                nodes.c.body_bytes,
                node_of_scenario_call(nodes) & nodes.c.entries_json.is_not(None),
            ),
        )
        groups = []
        with self.database.transaction(read_only=True) as connection:
            for table, key, size, waiting in sources:
                query = (
                    select(table.c.owner, func.min(key), func.max(key), func.sum(size))
                    .where(waiting)
                    .group_by(table.c.owner)
                )
                for owner, first, last, amount in connection.execute(query):
                    groups.append((first, owner, int(amount), table, size, waiting & (key <= last)))
        excess = sum(group[2] for group in groups) - max_bytes
        for _, owner, amount, table, size, condition in sorted(groups, key=lambda group: group[0]):
            if excess <= 0:
                break
            if self.database.segments is None:
                raise RuntimeError("record archive requires a segment store")
            with self.database.pack_lock(owner) as locked:
                if locked:
                    self.pack_table(owner, table, size, condition, budget=min(amount, excess))
                    excess -= amount

    def pack_table(
        self,
        owner: str,
        table: Table,
        size: ColumnElement[int],
        waiting: ColumnElement[bool],
        *,
        budget: int | None = None,
    ) -> int:
        """Pack complete segments, or the given byte budget if enough rows remain, and read each row at most once."""
        partition = self.database.partition(owner)
        if partition is None:
            return 0
        moved = 0
        is_items = table is self.database.items_table
        key = table.c.sequence if is_items else table.c.node_sequence
        texts = (
            (table.c.content_json, table.c.digest)
            if is_items
            else (table.c.entries_json, table.c.shape_json, table.c.call_json)
        )
        condition = and_(table.c.owner == owner, waiting)
        remaining = condition
        while budget is None or budget > 0:
            rows: list[dict[str, object]] = []
            lines: list[str] = []
            total = 0
            with self.database.transaction(read_only=True) as connection:
                if budget is None and (connection.scalar(select(func.sum(size)).where(remaining)) or 0) < PACK_BYTES:
                    break
                # The query selects all the waiting content of the owner, which can fill many segments. The
                # rows come ``PACK_READ_ROWS`` at a time, so the process holds the content of one segment only.
                result = connection.execute(
                    select(key.label("key"), size.label("size"), *texts).where(remaining).order_by(key),
                    execution_options={"yield_per": PACK_READ_ROWS},
                ).mappings()
                for row in result:
                    parameters = {"row_key": row["key"]}
                    rows.append(parameters)
                    if is_items:
                        parameters["expected_digest"] = row["digest"]
                        lines.append(row["content_json"])
                    else:
                        lines.append(node_line(row["entries_json"], row["shape_json"], row["call_json"]))
                    total += int(row["size"])
                    if total >= PACK_BYTES or (budget is not None and len(rows) >= ARCHIVE_ROWS):
                        break
                result.close()
            if not rows:
                break
            remaining = condition & (key > rows[-1]["row_key"])
            places = self.database.write_segment(partition, lines)
            cleared = (
                {"content_json": None} if is_items else {"entries_json": None, "shape_json": None, "call_json": None}
            )
            matches = condition & (key == bindparam("row_key"))
            if is_items:
                matches &= table.c.digest == bindparam("expected_digest")
            for parameters, place in zip(rows, places, strict=True):
                parameters.update(
                    new_segment_id=place.segment_id,
                    new_segment_offset=place.offset,
                    new_segment_length=place.length,
                )
            with self.database.transaction() as connection:
                self.database.check_segments(connection, owner, [places[0].segment_id])
                moved += connection.execute(
                    update(table)
                    .where(unlocked_row(key, matches))
                    .values(**cleared, **{name: bindparam(f"new_{name}") for name in SEGMENT_COLUMNS}),
                    rows,
                ).rowcount
            if budget is not None:
                budget -= total
        return moved

    def small_segment_items(self) -> tuple[ColumnElement[bool], ColumnElement[bool]]:
        """The join condition of ``data_item`` and ``data_segment``, and the condition of the item rows whose content
        is in a segment that a small write made: one of less than ``CREATE_SEGMENT_BYTES``."""
        items, segment = self.database.items_table, self.database.segment_table
        return (
            and_(items.c.owner == segment.c.owner, items.c.segment_id == segment.c.segment_id),
            segment.c.byte_count < min(CREATE_SEGMENT_BYTES, PACK_BYTES),
        )

    def merge_small_segments(self, owner: str) -> int:
        """Move the trajectory content of ``owner`` that is in small segments (``small_segment_items``) into segments
        of at least ``PACK_BYTES``, oldest first, while at least ``PACK_BYTES`` of it is there; return the number of
        rows moved. A read of many items then sends fewer requests to the segment store.

        The old segments stay until ``delete_unused_segments``. A row that another transaction holds stays for the next
        call (``unlocked_row``). The caller holds ``pack_lock(owner)``.
        """
        partition = self.database.partition(owner)
        if partition is None:
            return 0
        items, segment = self.database.items_table, self.database.segment_table
        joined, small = self.small_segment_items()
        source = items.join(segment, joined)
        condition = and_(items.c.owner == owner, small)
        matches = and_(
            items.c.owner == owner,
            items.c.sequence == bindparam("row_sequence"),
            items.c.segment_id == bindparam("old_segment_id"),
        )
        moved = 0
        while True:
            rows: list[RowMapping] = []
            total = 0
            # Not ``read_only``: no reclaim may delete a segment that this transaction reads.
            with self.database.transaction(segment_access="read") as connection:
                waiting = select(func.sum(items.c.segment_length)).select_from(source).where(condition)
                if (connection.scalar(waiting) or 0) < PACK_BYTES:
                    break
                result = connection.execute(
                    select(items.c.sequence, items.c.segment_id, items.c.segment_offset, items.c.segment_length)
                    .select_from(source)
                    .where(condition)
                    .order_by(items.c.sequence)
                ).mappings()
                for row in result:
                    rows.append(row)
                    total += int(row["segment_length"])
                    if total >= PACK_BYTES:
                        break
                result.close()
                lines = [
                    SegmentLine(row["segment_id"], int(row["segment_offset"]), int(row["segment_length"]))
                    for row in rows
                ]
                if not lines:
                    break
                text = partition.read_text(lines)
            condition = and_(items.c.owner == owner, small, items.c.sequence > rows[-1]["sequence"])
            places = self.database.write_segment(partition, text)
            with self.database.transaction() as connection:
                self.database.check_segments(connection, owner, [places[0].segment_id])
                # A row that another write moved meanwhile keeps its new place.
                moved += connection.execute(
                    update(items)
                    .where(unlocked_row(items.c.sequence, matches))
                    .values(**{name: bindparam(f"new_{name}") for name in SEGMENT_COLUMNS}),
                    [
                        {
                            "row_sequence": row["sequence"],
                            "old_segment_id": row["segment_id"],
                            "new_segment_id": place.segment_id,
                            "new_segment_offset": place.offset,
                            "new_segment_length": place.length,
                        }
                        for row, place in zip(rows, places, strict=True)
                    ],
                ).rowcount
        return moved

    def maintain(self) -> None:
        """Pack the content of each owner that waits in the rows or in small segments, and delete the
        unused segments; nothing without a segment store. The pack of one owner runs under its
        ``pack_lock``, and an owner whose lock another caller holds is left for the next call."""
        if self.database.segments is None:
            return
        owners: set[str] = set()
        with self.database.transaction(read_only=True) as connection:
            for table, size, waiting in self.waiting_content():
                owners.update(
                    connection.scalars(
                        select(table.c.owner)
                        .where(waiting)
                        .group_by(table.c.owner)
                        .having(func.sum(size) >= PACK_BYTES)
                    )
                )
        items, segment = self.database.items_table, self.database.segment_table
        joined, small = self.small_segment_items()
        with self.database.transaction(read_only=True) as connection:
            scattered = set(
                connection.scalars(
                    select(items.c.owner)
                    .select_from(items.join(segment, joined))
                    .where(small)
                    .group_by(items.c.owner)
                    .having(func.sum(items.c.segment_length) >= PACK_BYTES)
                )
            )
        for owner in sorted(owners | scattered):
            with self.database.pack_lock(owner) as locked:
                if locked:
                    self.pack(owner)
                    self.merge_small_segments(owner)
        self.delete_unused_segments()

    def delete_unused_segments(self) -> int:
        """Delete each segment older than ``UNUSED_SEGMENT_SECONDS`` that no item, deleted item or node uses, and
        finish each delete that started earlier; return the count.

        A delete has three steps, so that no database lock is held while the segment store deletes the bytes:

        1. Under the cleanup lock (``segment_access="reclaim"``), recheck that no row uses the segment, then move its
           row from ``data_segment`` to ``data_segment_reclaim``. From this commit, ``check_segments`` refuses the
           segment, in this Reef and in a Reef before ``data_segment_reclaim``, so no new row can use it.
        2. Delete the bytes, outside every transaction.
        3. Delete the ``data_segment_reclaim`` row. A delete that stops before this step continues in the next call.
        """
        if self.database.segments is None:
            return 0
        segment, reclaims, items, nodes, deleted = (
            self.database.segment_table,
            self.database.segment_reclaim_table,
            self.database.items_table,
            self.database.nodes_table,
            self.database.deleted_table,
        )
        now = time.time()
        candidates = select(segment.c.owner, segment.c.segment_id).where(
            segment.c.created_at < now - UNUSED_SEGMENT_SECONDS,
            ~exists().where(items.c.owner == segment.c.owner, items.c.segment_id == segment.c.segment_id),
            ~exists().where(deleted.c.owner == segment.c.owner, deleted.c.segment_id == segment.c.segment_id),
            ~exists().where(nodes.c.owner == segment.c.owner, nodes.c.segment_id == segment.c.segment_id),
        )
        with self.database.transaction(read_only=True) as connection:
            unused = [(row.owner, row.segment_id) for row in connection.execute(candidates).all()]
            started = [(row.owner, row.segment_id) for row in connection.execute(select(reclaims)).all()]
        for owner, segment_id in unused:
            key = and_(segment.c.owner == owner, segment.c.segment_id == segment_id)
            with self.database.transaction(segment_access="reclaim") as connection:
                if connection.execute(candidates.where(key)).first() is None:
                    continue
                connection.execute(delete(segment).where(key))
                connection.execute(insert(reclaims).values(owner=owner, segment_id=segment_id, reclaiming_at=now))
            started.append((owner, segment_id))
        for owner, segment_id in started:
            self.database.segments.delete(owner, segment_id)
            with self.database.transaction() as connection:
                connection.execute(
                    delete(reclaims).where(reclaims.c.owner == owner, reclaims.c.segment_id == segment_id)
                )
        return len(started)

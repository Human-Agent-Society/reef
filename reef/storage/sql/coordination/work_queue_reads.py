"""Read and query methods for ``SQLWorkQueue``."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager

import sqlalchemy
from sqlalchemy import ColumnElement, case, exists, func, select
from sqlalchemy.dialects.postgresql import JSONB

from reef.core.work.queue import WORK_STATES, WorkItem
from reef.protocol.base import require_integer
from reef.storage.coordination.work_queue import check_id_prefix, check_page, check_prefix_state_counts, check_states
from reef.storage.sql.coordination.work_queue_rows import (
    SQLWorkPart,
    SQLWorkQueueBase,
    item_columns,
    item_from_row,
    queue_operation,
)
from reef.storage.sql.setup import prefix_range
from reef.storage.sql.tables import batches


class SQLWorkQueueReads(SQLWorkPart):
    """Read-only item lookup, change feed, pagination, and count queries for one ``SQLWorkQueue``.

    Values: ``work_queue`` is the queue that holds this part; ``database`` and ``table`` are its database and its item
    table.

    Purpose: ``SQLWorkQueue.reads``.
    """

    def __init__(self, work_queue: SQLWorkQueueBase) -> None:
        self.work_queue = work_queue
        self.database = work_queue.database
        self.table = work_queue.table

    @queue_operation
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.work_queue.row(connection, queue, item_id)

    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        with self.database.connection(write=True) as connection:
            yield self.work_queue.row(connection, queue, item_id, lock=True)

    @queue_operation
    def read_items(self, queue: str, item_ids: Sequence[str], *, payload: bool = True) -> tuple[WorkItem, ...]:
        if not item_ids:
            return ()
        found = {}
        query = item_columns(self.table, payload).where(self.table.c.queue == queue)
        with self.database.read() as connection:
            for batch in batches(dict.fromkeys(item_ids)):
                rows = connection.execute(query.where(self.table.c.item_id.in_(batch))).mappings()
                for row in rows:
                    item = item_from_row(row)
                    found[item.id] = item
        return tuple(found[item_id] for item_id in item_ids if item_id in found)

    @queue_operation
    def read_changes(self, queue: str, after_sequence: int, *, limit: int = 1000) -> tuple[WorkItem, ...]:
        query = (
            select(self.table)
            .where(self.table.c.queue == queue, self.table.c.changed_sequence > after_sequence)
            .order_by(self.table.c.changed_sequence)
            .limit(limit)
        )
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def items(
        self,
        queue: str,
        *,
        scenario: str | None = None,
        kind: str | None = None,
        id_prefix: str | None = None,
        states: Collection[str] | None = None,
        payload: bool = True,
        after_sequence: int = 0,
        limit: int | None = None,
    ) -> tuple[WorkItem, ...]:
        """Read matching items in creation order, optionally after a creation sequence and with a positive limit.

        The default reads every match. Resume a bounded read after its last item's ``created_sequence``;
        changes to an existing item do not move it between pages. These are live reads, not a snapshot.
        """
        require_integer(after_sequence, "after_sequence", minimum=0)
        if limit is not None:
            require_integer(limit, "limit", minimum=1)
        conditions = [self.table.c.queue == queue, self.table.c.created_sequence > after_sequence]
        if scenario is not None:
            conditions.append(self.table.c.scenario == scenario)
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        if id_prefix is not None:
            check_id_prefix(id_prefix)
            conditions.append(prefix_range(self.database.code_point_order(self.table.c.item_id), id_prefix))
        if states is not None:
            conditions.append(self.table.c.state.in_(check_states(states)))
        query = item_columns(self.table, payload).where(*conditions).order_by(self.table.c.created_sequence)
        if limit is not None:
            query = query.limit(limit)
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def prefix_state_counts(
        self, queue: str, *, scenario: str, kind: str, id_prefix: str, marker: str
    ) -> dict[str, tuple[int, str, bool]]:
        check_prefix_state_counts(queue, scenario, kind, id_prefix, marker)
        item_id = self.database.code_point_order(self.table.c.item_id)
        with self.database.read() as connection:
            marked: ColumnElement[bool]
            if connection.dialect.name == "sqlite":
                keys = func.json_each(self.table.c.metadata_json).table_valued("key", "type")
                marked = exists(select(1).select_from(keys).where(keys.c.key == marker, keys.c.type == "true"))
            else:
                marked = sqlalchemy.cast(self.table.c.metadata_json, JSONB).contains({marker: True})
            query = (
                select(self.table.c.state, func.count(), func.max(item_id), func.max(case((marked, 1), else_=0)))
                .where(
                    self.table.c.queue == queue,
                    self.table.c.scenario == scenario,
                    self.table.c.kind == kind,
                    prefix_range(item_id, id_prefix),
                )
                .group_by(self.table.c.state)
            )
            return {
                state: (count, largest, bool(has_marker))
                for state, count, largest, has_marker in connection.execute(query)
            }

    @queue_operation
    def page(
        self,
        queue: str,
        *,
        scenario: str,
        state: str | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
        kind: str | None = None,
    ) -> tuple[WorkItem, ...]:
        check_page(state, before_sequence, limit)
        conditions = [self.table.c.queue == queue, self.table.c.scenario == scenario]
        if state is not None:
            conditions.append(self.table.c.state == state)
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        if before_sequence is not None:
            conditions.append(self.table.c.created_sequence < before_sequence)
        query = select(self.table).where(*conditions).order_by(self.table.c.created_sequence.desc()).limit(limit)
        with self.database.read() as connection:
            return tuple(item_from_row(row) for row in connection.execute(query).mappings().all())

    @queue_operation
    def counts(self, queue: str, *, scenario: str, kind: str | None = None) -> Mapping[str, int]:
        conditions = [self.table.c.queue == queue, self.table.c.scenario == scenario]
        if kind is not None:
            conditions.append(self.table.c.kind == kind)
        query = select(self.table.c.state, func.count()).where(*conditions).group_by(self.table.c.state)
        counts: dict[str, int] = dict.fromkeys(WORK_STATES, 0)
        with self.database.read() as connection:
            counts.update(connection.execute(query).tuples().all())
        return counts


__all__ = ["SQLWorkQueueReads"]

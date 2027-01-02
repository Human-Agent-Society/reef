"""The reads of the items of a SQL work queue (``SQLWorkReads``)."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence

import sqlalchemy
from sqlalchemy import ColumnElement, Table, case, exists, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import RowMapping

from reef.core.work.queue import WORK_STATES, WorkItem, WorkOutcome
from reef.protocol.base import require_integer
from reef.storage.coordination.work_queue import (
    PrefixChanges,
    QueueOutcomes,
    ScenarioPages,
    WorkQueue,
    check_id_prefix,
    check_page,
    check_prefix_changes,
    check_prefix_state_counts,
    check_states,
)
from reef.storage.sql.coordination.work_queue_rows import (
    SQLWorkPart,
    SQLWorkRows,
    item_columns,
    item_from_row,
    queue_operation,
)
from reef.storage.sql.setup import prefix_range
from reef.storage.sql.tables import batches

#: The most changes of a queue since the last read of a set that ``SQLWorkReads.prefix_changes`` looks through for
#: those of the set. After more, it looks through the set.
FEW_CHANGES = 1000


class SQLWorkReads(WorkQueue, SQLWorkPart, QueueOutcomes, ScenarioPages):
    """The read operations of a SQL work queue.

    Values: the concrete queue binds ``database`` to its coordination database, ``rows`` to the rows of that database,
    and ``table`` to its item table.

    Purpose: ``SQLWorkQueue`` inherits it, and adds every change of an item.
    """

    rows: SQLWorkRows
    table: Table

    @queue_operation
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.rows.row(connection, queue, item_id)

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
    def read_changes(
        self, queue: str, after_sequence: int, *, limit: int = 1000, payload: bool = True
    ) -> tuple[WorkItem, ...]:
        query = (
            item_columns(self.table, payload)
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
    def prefix_outcomes(self, queue: str, *, scenario: str, kind: str, id_prefix: str) -> tuple[WorkOutcome, ...]:
        check_prefix_changes(queue, 0, scenario=scenario, kind=kind, id_prefix=id_prefix)
        c = self.table.c
        query = select(c.item_id, c.state, c.result_json, c.error, c.metadata_json, c.changed_sequence).where(
            c.queue == queue,
            c.scenario == scenario,
            c.kind == kind,
            prefix_range(self.database.code_point_order(c.item_id), id_prefix),
        )
        with self.database.read() as connection, connection.execute(query) as rows:
            return tuple(
                WorkOutcome(
                    item_id,
                    kind,
                    state,
                    None if result is None else json.loads(result),
                    error,
                    json.loads(metadata),
                    sequence,
                )
                for item_id, state, result, error, metadata, sequence in rows
            )

    @queue_operation
    def prefix_changes(
        self, queue: str, after_sequence: int, *, scenario: str, kind: str, id_prefix: str
    ) -> PrefixChanges:
        check_prefix_changes(queue, after_sequence, scenario, kind, id_prefix)
        c = self.table.c
        item_id = self.database.code_point_order(c.item_id)
        of_set = (c.queue == queue, c.scenario == scenario, c.kind == kind)
        in_range = prefix_range(item_id, id_prefix)
        with self.database.read() as connection:
            newest = connection.execute(select(func.max(c.changed_sequence)).where(c.queue == queue)).scalar_one()
            if newest is not None and after_sequence > 0 and newest - after_sequence <= FEW_CHANGES:
                # SQLite keeps no statistics, so it would look through every row of the set. It cannot search an
                # index for a concatenation, so it takes the index of the change numbers.
                changed_range = prefix_range(item_id.concat(""), id_prefix)
            else:
                changed_range = in_range
            changed = (
                item_columns(self.table, payload=False)
                .where(*of_set, changed_range, c.changed_sequence > after_sequence)
                .order_by(c.created_sequence)
            )
            items = tuple(item_from_row(row) for row in connection.execute(changed).mappings().all())
            # The count comes last: PostgreSQL reads each statement from a state of its own.
            count = connection.execute(
                select(func.count()).select_from(self.table).where(*of_set, in_range)
            ).scalar_one()
        return PrefixChanges(count, items, max((item.changed_sequence for item in items), default=after_sequence))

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
    def scenarios_page(
        self,
        queue: str,
        scenarios: Collection[str],
        *,
        state: str | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
    ) -> tuple[WorkItem, ...]:
        check_page(state, before_sequence, limit)
        columns = self.table.c
        conditions = [columns.queue == queue]
        if state is not None:
            conditions.append(columns.state == state)
        if before_sequence is not None:
            conditions.append(columns.created_sequence < before_sequence)
        newest = select(self.table).where(*conditions).order_by(columns.created_sequence.desc()).limit(limit)
        rows: list[RowMapping] = []
        with self.database.connection(repeatable_read=True) as connection:
            for batch in batches(dict.fromkeys(scenarios)):
                rows.extend(connection.execute(newest.where(columns.scenario.in_(batch))).mappings())
        rows.sort(key=lambda row: row["created_sequence"], reverse=True)
        return tuple(item_from_row(row) for row in rows[:limit])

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


__all__ = ["SQLWorkReads"]

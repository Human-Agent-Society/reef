"""The rows of the ``work_item`` table, and what the parts of ``SQLWorkQueue`` share.

``item_columns`` and ``item_from_row`` read an item row. ``queue_operation`` guards each operation of a part.
``SQLWorkQueueBase`` implements queue reads and the row updates that the queue and its maintenance sweeps share.
"""

from __future__ import annotations

import json
from abc import abstractmethod
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from typing import Concatenate, cast

import sqlalchemy
from sqlalchemy import CTE, ColumnElement, Select, Table, case, delete, exists, func, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, RowMapping

from reef.core.work.queue import WORK_STATES, WorkItem, WorkOutcome
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import ReefError, canonical_json, require_integer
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
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    QueueCounters,
    TransactionCoordinationDatabase,
)
from reef.storage.sql.setup import prefix_range
from reef.storage.sql.tables import batches


def item_columns(table: Table, payload: bool) -> Select[tuple[object, ...]]:
    """The read of the columns of ``table`` that ``item_from_row`` reads. Without ``payload``, the read gives an
    empty JSON object for each payload, so the database does not read the stored payloads."""
    if payload:
        return select(*table.c)
    others = (column for column in table.c if column.name != "payload_json")
    return select(*others, literal("{}").label("payload_json"))


def item_from_row(row: RowMapping) -> WorkItem:
    return WorkItem(
        queue=row["queue"],
        id=row["item_id"],
        scenario=row["scenario"],
        kind=row["kind"],
        payload=json.loads(row["payload_json"]),
        state=row["state"],
        serial_key=row["serial_key"],
        available_at=float(row["available_at"]),
        created_at=float(row["created_at"]),
        started_at=None if row["started_at"] is None else float(row["started_at"]),
        ended_at=None if row["ended_at"] is None else float(row["ended_at"]),
        attempt_count=int(row["attempt_count"]),
        stopped_attempt_count=int(row["stopped_attempt_count"]),
        worker_id=row["worker_id"],
        lease_expires_at=None if row["lease_expires_at"] is None else float(row["lease_expires_at"]),
        progress=tuple(json.loads(row["progress_json"])),
        result=None if row["result_json"] is None else json.loads(row["result_json"]),
        error=row["error"],
        metadata=json.loads(row["metadata_json"]),
        created_sequence=int(row["created_sequence"]),
        changed_sequence=int(row["changed_sequence"]),
        submission_mode=row["submission_mode"],
        cancelled=row["cancelled"],
    )


def changed_values(sequence: object, moment: float, changes: Mapping[str, object]) -> dict[str, object]:
    """The column values that store ``changes`` of an item as the change ``sequence`` at ``moment``.

    The names in ``changes`` are columns, except ``progress`` and ``result``, which are stored as JSON, and
    ``requeue_at_back``: when it is true, the item goes behind the items that its queue has now.
    """
    values: dict[str, object] = {"changed_sequence": sequence, "changed_at": moment}
    for name, value in changes.items():
        if name == "progress":
            values["progress_json"] = canonical_json(list(cast(Sequence[object], value)))
        elif name == "result":
            values["result_json"] = None if value is None else canonical_json(value)
        elif name == "requeue_at_back":
            if value:
                values["queue_sequence"] = sequence
        else:
            values[name] = value
    return values


def queue_operation[S: SQLWorkPart, **P, R](
    operation: Callable[Concatenate[S, P], R],
) -> Callable[Concatenate[S, P], R]:
    """Abort the enclosing request even if its callback catches a pre-SQL validation failure."""

    @wraps(operation)
    def guarded(part: S, /, *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return operation(part, *args, **kwargs)
        except BaseException:
            if isinstance(part.database, TransactionCoordinationDatabase):
                part.database.failed = True
            raise

    return guarded


def settle_training_stops(
    connection: Connection,
    table: Table,
    queue: str,
    job_ids: Collection[str],
    *,
    now: float,
    finished: WorkItem | None = None,
) -> None:
    """Request stops for all dormant dispatches except the attempt known to have finished.

    The locked job rows exclude a concurrent dispatch. A successor may have started fresh in
    the same scope, so its success tells us nothing about earlier attempts. Leave any pending
    delivery and its backoff intact, including across reuse of a job ID.
    """
    if queue != JOBS_QUEUE:
        return
    columns = table.c
    if finished is not None:
        connection.execute(
            delete(table).where(
                columns.job_id == finished.id,
                columns.created_sequence == finished.created_sequence,
                columns.attempt == finished.attempt_count,
                columns.due_at.is_(None),
            )
        )
    connection.execute(update(table).where(columns.job_id.in_(job_ids), columns.due_at.is_(None)).values(due_at=now))


class SQLWorkPart:
    """A part of one ``SQLWorkQueue``: the queue itself, its log store or its maintenance sweeps.

    Values: ``database`` is the coordination database of the queue. Purpose: ``queue_operation`` reads it to mark the
    enclosing transaction failed.
    """

    database: CoordinationDatabase


class SQLWorkQueueBase(WorkQueue, SQLWorkPart, QueueOutcomes, ScenarioPages):
    """Read work items and update individual rows in one coordination database.

    The concrete queue binds ``database`` to its coordination database and ``table`` to
    ``database.tables.work_item`` for the queue's lifetime. Each (queue, item ID) pair
    identifies at most one row. The row helpers use a connection from that database
    and leave the transaction to the caller.

    ``key`` returns both equality predicates for the pair. ``row`` returns the matching
    item or None and requests a row lock only when the caller asks and the database
    supports it. ``locked_item`` holds the write transaction open across the caller's
    block. ``write_item`` applies changes to an existing item with the next
    sequence of its queue and the supplied timestamp. It returns the stored item or raises
    ``ReefError`` if the row disappeared.
    """

    table: Table

    def key(self, queue: str, item_id: str) -> tuple[ColumnElement[bool], ...]:
        return (self.table.c.queue == queue, self.table.c.item_id == item_id)

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        query = select(self.table).where(*self.key(queue, item_id))
        if lock and self.database.locks_rows:
            query = query.with_for_update()
        found = connection.execute(query).mappings().first()
        return None if found is None else item_from_row(found)

    @abstractmethod
    def held(
        self,
        connection: Connection,
        queue: str,
        item_id: str,
        worker_id: str,
        now: float,
        attempt: int | None = None,
        claim: WorkItem | None = None,
    ) -> WorkItem:
        """Lock and return a work item only while the worker holds its lease and any supplied claim."""

    def write_item(
        self, connection: Connection, counters: QueueCounters, item: WorkItem, moment: float, **changes: object
    ) -> WorkItem:
        """Write ``changes`` to ``item`` as the change ``moment``, with the next change sequence."""
        values = changed_values(counters.next(item.queue), moment, changes)
        written = update(self.table).where(*self.key(item.queue, item.id)).values(**values).returning(*self.table.c)
        saved = connection.execute(written).mappings().first()
        if saved is None:
            raise ReefError(f"work item {item.queue}/{item.id} disappeared")
        if changes.get("state") in ("failed", "finished"):
            settle_training_stops(
                connection,
                self.database.tables.training_stop,
                item.queue,
                [item.id],
                now=moment,
                finished=item if changes["state"] == "finished" else None,
            )
        return item_from_row(saved)

    def write_unchanged_item(
        self, connection: Connection, item: WorkItem, moment: float, changes: Mapping[str, object]
    ) -> WorkItem | None:
        """Write ``changes`` to ``item`` in one statement, if no numbered change came after the read of ``item``.

        The statement takes the next number, and with it the lock of the counter, before it locks the item. Return None
        when it wrote nothing: the item changed or went, or its queue has no counter yet. A number that it took then
        belongs to no change.
        """
        step = self.next_number(item.queue)
        written = (
            update(self.table)
            .where(
                *self.key(item.queue, item.id),
                self.table.c.changed_sequence == item.changed_sequence,
                self.table.c.changed_sequence < step.c.value,
            )
            .values(**changed_values(step.c.value, moment, changes))
            .returning(*self.table.c)
        )
        saved = connection.execute(written).mappings().first()
        return None if saved is None else item_from_row(saved)

    def next_number(self, queue: str) -> CTE:
        """The part of a statement that locks the counter of ``queue`` and takes its next number, ``value``."""
        counter = self.database.tables.queue_sequence
        return (
            update(counter)
            .where(counter.c.queue == queue)
            .values(value=counter.c.value + 1)
            .returning(counter.c.value)
            .cte("step")
        )

    @queue_operation
    def read(self, queue: str, item_id: str) -> WorkItem | None:
        with self.database.read() as connection:
            return self.row(connection, queue, item_id)

    @contextmanager
    def locked_item(self, queue: str, item_id: str) -> Iterator[WorkItem | None]:
        with self.database.connection(write=True) as connection:
            yield self.row(connection, queue, item_id, lock=True)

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
        matches = (
            self.table.c.queue == queue,
            self.table.c.scenario == scenario,
            self.table.c.kind == kind,
            prefix_range(self.database.code_point_order(self.table.c.item_id), id_prefix),
        )
        changed = (
            item_columns(self.table, payload=False)
            .where(*matches, self.table.c.changed_sequence > after_sequence)
            .order_by(self.table.c.created_sequence)
        )
        with self.database.read() as connection:
            items = tuple(item_from_row(row) for row in connection.execute(changed).mappings().all())
            # The count comes last: PostgreSQL reads each statement from a state of its own.
            count = connection.execute(select(func.count()).select_from(self.table).where(*matches)).scalar_one()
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


__all__ = [
    "SQLWorkPart",
    "SQLWorkQueueBase",
    "changed_values",
    "item_columns",
    "item_from_row",
    "queue_operation",
]

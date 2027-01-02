"""The rows of the ``work_item`` table, and what the parts of ``SQLWorkQueue`` share.

``item_columns`` and ``item_from_row`` read an item row. ``queue_operation`` guards each operation of a part.
``SQLWorkRows`` reads and writes single rows in the transaction of its caller.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import wraps
from typing import Concatenate, Literal, cast

from sqlalchemy import CTE, ColumnElement, Select, Table, delete, insert, literal, select, update
from sqlalchemy.engine import Connection, RowMapping

from reef.core.work.queue import HELD_STATES, NewWork, WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    QueueCounters,
    TransactionCoordinationDatabase,
)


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


def finish_changes(moment: float, result: Mapping[str, JsonValue]) -> dict[str, object]:
    """The changes that finish an item at ``moment`` with ``result``."""
    return {
        "state": "finished",
        "result": dict(result),
        "worker_id": None,
        "lease_expires_at": None,
        "ended_at": moment,
    }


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


class SQLWorkRows(SQLWorkPart):
    """The reads and writes of single ``work_item`` rows that the parts of one ``SQLWorkQueue`` share.

    Values: ``database`` is the coordination database of the queue, and ``table`` its item table. Each
    (queue, item ID) pair identifies at most one row. Each operation uses a connection from ``database`` and leaves the
    transaction to the caller. A write of a numbered change takes the next sequence of its queue.

    Purpose: ``SQLWorkQueue.rows``. The other parts of the queue, and the changes that store an item with other
    tables, such as ``SQLServedModels``, use it.
    """

    def __init__(self, database: CoordinationDatabase) -> None:
        self.database = database
        self.table = database.tables.work_item

    def key(self, queue: str, item_id: str) -> tuple[ColumnElement[bool], ...]:
        return (self.table.c.queue == queue, self.table.c.item_id == item_id)

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        query = select(self.table).where(*self.key(queue, item_id))
        if lock and self.database.locks_rows:
            query = query.with_for_update()
        found = connection.execute(query).mappings().first()
        return None if found is None else item_from_row(found)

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
        item = self.row(connection, queue, item_id, lock=True)
        return self.check_holder(item, queue, item_id, worker_id, now, attempt, claim)

    @staticmethod
    def check_holder(
        item: WorkItem | None,
        queue: str,
        item_id: str,
        worker_id: str,
        now: float,
        attempt: int | None = None,
        claim: WorkItem | None = None,
    ) -> WorkItem:
        """Check a locked work row against its worker and optional claim at the supplied time."""
        if (
            item is None
            or item.state not in HELD_STATES
            or item.worker_id != worker_id
            or (attempt is not None and item.attempt_count != attempt)
            or (item.lease_expires_at is not None and item.lease_expires_at < now)
        ):
            raise WorkLeaseLostError(f"worker {worker_id!r} does not hold {queue}/{item_id}")
        if claim is not None and (claim.created_sequence, claim.attempt_count) != (
            item.created_sequence,
            item.attempt_count,
        ):
            raise WorkLeaseLostError(f"a later attempt holds {queue}/{item_id}")
        return item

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

    def append_item(
        self,
        connection: Connection,
        work: NewWork,
        sequence: int,
        moment: float,
        *,
        submission_mode: Literal["append", "coalesce"] = "append",
    ) -> WorkItem:
        """Insert ``work`` as a queued item created at ``moment`` with the change sequence ``sequence``."""
        connection.execute(
            insert(self.table).values(
                queue=require_text(work.queue, "queue"),
                item_id=require_text(work.id, "id"),
                scenario=require_text(work.scenario, "scenario"),
                kind=require_text(work.kind, "kind"),
                payload_json=canonical_json(dict(work.payload)),
                state="queued",
                submission_mode=submission_mode,
                serial_key=work.serial_key,
                available_at=moment if work.available_at is None else work.available_at,
                created_at=moment,
                changed_at=moment,
                attempt_count=0,
                progress_json="[]",
                metadata_json="{}",
                created_sequence=sequence,
                changed_sequence=sequence,
            )
        )
        added = self.row(connection, work.queue, work.id)
        if added is None:
            raise ReefError(f"work item {work.queue}/{work.id} was not added")
        return added

    def finish_item(
        self,
        connection: Connection,
        counters: QueueCounters,
        item: WorkItem,
        moment: float,
        result: Mapping[str, JsonValue],
    ) -> WorkItem:
        """Finish an item in its caller's transaction after the caller has checked its claim or created it."""
        return self.write_item(connection, counters, item, moment, **finish_changes(moment, result))


__all__ = [
    "SQLWorkPart",
    "SQLWorkRows",
    "changed_values",
    "finish_changes",
    "item_columns",
    "item_from_row",
    "queue_operation",
]

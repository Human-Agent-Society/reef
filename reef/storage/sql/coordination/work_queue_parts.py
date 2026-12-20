"""Helpers, error, log store, and maintenance sweeps for ``SQLWorkQueue``."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import wraps
from typing import Concatenate, cast

from sqlalchemy import ColumnElement, Select, Table, and_, delete, exists, insert, literal, not_, select, update
from sqlalchemy.engine import Connection, RowMapping

from reef.core.errors import ReefError
from reef.core.values import canonical_json
from reef.core.work.inference import SERVING_KIND, SERVING_QUEUE
from reef.storage.coordination.work_queue import (
    FINAL_STATES,
    HELD_STATES,
    WorkConflictError,
    WorkItem,
    WorkLogLine,
    WorkLogs,
    WorkMaintenance,
    WorkQueue,
    check_log_page,
    clock,
)
from reef.storage.sql.coordination.database import (
    WORK_SEQUENCE,
    CoordinationDatabase,
    SequenceCounter,
    TransactionCoordinationDatabase,
)


class _SQLWorkPart:
    """Shared coordination database handle for ``SQLWorkQueue`` and its companion parts."""

    database: CoordinationDatabase


class _SQLWorkQueueBase(WorkQueue, _SQLWorkPart):
    """Row lookup and update helpers shared by ``SQLWorkQueue`` and ``SQLWorkMaintenance``."""

    table: Table

    def key(self, queue: str, item_id: str) -> tuple[ColumnElement[bool], ...]:
        return (self.table.c.queue == queue, self.table.c.item_id == item_id)

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        query = select(self.table).where(*self.key(queue, item_id))
        if lock and self.database.locks_rows:
            query = query.with_for_update()
        found = connection.execute(query).mappings().first()
        return None if found is None else item_from_row(found)

    def write_item(
        self, connection: Connection, counter: SequenceCounter, item: WorkItem, moment: float, **changes: object
    ) -> WorkItem:
        """Write ``changes`` to ``item`` as the change ``moment``, with the next change sequence."""
        values: dict[str, object] = {"changed_sequence": counter.next(), "changed_at": moment}
        for name, value in changes.items():
            if name == "progress":
                values["progress_json"] = canonical_json(list(cast(Sequence[object], value)))
            elif name == "result":
                values["result_json"] = None if value is None else canonical_json(value)
            else:
                values[name] = value
        connection.execute(update(self.table).where(*self.key(item.queue, item.id)).values(**values))
        saved = self.row(connection, item.queue, item.id)
        if saved is None:
            raise ReefError(f"work item {item.queue}/{item.id} disappeared")
        return saved


class WorkRequestConflictError(WorkConflictError):
    """An idempotency key in one principal/method/path scope names another request fingerprint."""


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


def queue_operation[
    S: _SQLWorkPart, **P, R
](operation: Callable[Concatenate[S, P], R],) -> Callable[Concatenate[S, P], R]:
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


class SQLWorkLogs(WorkLogs, _SQLWorkPart):
    """The log lines of the attempts in the ``work_log`` table of a coordination database.

    Values: ``database`` is the coordination database of one ``SQLWorkQueue``. A line names its item by queue and ID;
    the item row is in the ``work_item`` table of the same database.

    Purpose: ``SQLWorkQueue.logs``.
    """

    def __init__(self, database: CoordinationDatabase) -> None:
        self.database = database

    @queue_operation
    def append(
        self,
        queue: str,
        item_id: str,
        attempt: int,
        lines: Sequence[WorkLogLine],
        *,
        created_sequence: int | None = None,
    ) -> None:
        if not lines:
            return
        log = self.database.tables.work_log
        rows = [
            {
                "queue": queue,
                "item_id": item_id,
                "attempt": attempt,
                "number": line.number,
                "at": line.at,
                "level": line.level,
                "logger": line.logger,
                "message": line.message,
            }
            for line in lines
        ]
        items = self.database.tables.work_item
        with self.database.connection(write=True) as connection:
            if created_sequence is not None:
                current = connection.scalar(
                    select(items.c.created_sequence)
                    .where(items.c.queue == queue, items.c.item_id == item_id)
                    .with_for_update(read=True)
                )
                if current != created_sequence:
                    return
            connection.execute(insert(log), rows)

    @queue_operation
    def read(
        self, queue: str, item_id: str, attempt: int, *, after: int = -1, limit: int = 500
    ) -> tuple[WorkLogLine, ...]:
        check_log_page(after, limit)
        log = self.database.tables.work_log
        query = (
            select(log)
            .where(log.c.queue == queue, log.c.item_id == item_id, log.c.attempt == attempt, log.c.number > after)
            .order_by(log.c.number)
            .limit(limit)
        )
        with self.database.read() as connection:
            return tuple(
                WorkLogLine(int(row["number"]), float(row["at"]), row["level"], row["logger"], row["message"])
                for row in connection.execute(query).mappings().all()
            )


class SQLWorkMaintenance(WorkMaintenance, _SQLWorkPart):
    """The sweeps over the items of one ``SQLWorkQueue``.

    Values: ``work_queue`` is the queue that holds this part; ``database`` and ``table`` are its database and its item
    table. Each numbered change holds the ``WORK_SEQUENCE`` counter row, as the changes of ``work_queue`` do.

    Purpose: ``SQLWorkQueue.maintenance``.
    """

    def __init__(self, work_queue: _SQLWorkQueueBase) -> None:
        self.work_queue = work_queue
        self.database = work_queue.database
        self.table = work_queue.table

    @queue_operation
    def requeue_expired(self, *, now: float | None = None, limit: int | None = None) -> tuple[WorkItem, ...]:
        """Recover expired leases, optionally bounding the transaction for a REST response."""
        moment = clock(now)
        query = select(self.table).where(
            self.table.c.state.in_(sorted(HELD_STATES)), self.table.c.lease_expires_at < moment
        )
        if limit is not None:
            if limit < 1:
                raise ValueError("the recovery limit must be positive")
            query = query.order_by(self.table.c.lease_expires_at, self.table.c.created_sequence).limit(limit)
        # As in ``take``: no write lock when no lease expired.
        with self.database.read() as connection:
            if connection.execute(query.limit(1)).first() is None:
                return ()
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            expired = [item_from_row(row) for row in connection.execute(query).mappings().all()]
            changed = []
            for item in expired:
                again = self.work_queue.has_attempts_left(item)
                changed.append(
                    self.work_queue.write_item(
                        connection,
                        counter,
                        item,
                        moment,
                        state="queued" if again else "failed",
                        error="the worker's lease expired",
                        worker_id=None,
                        lease_expires_at=None,
                        ended_at=None if again else moment,
                    )
                )
            return tuple(changed)

    @queue_operation
    def delete_final(self, *, finished_before: float, keep: Mapping[str, Collection[str]] | None = None) -> int:
        newer = self.table.alias("newer_serving")
        latest_serving = and_(
            self.table.c.queue == SERVING_QUEUE,
            self.table.c.kind == SERVING_KIND,
            not_(
                exists(
                    select(newer.c.item_id).where(
                        newer.c.queue == SERVING_QUEUE,
                        newer.c.kind == SERVING_KIND,
                        newer.c.scenario == self.table.c.scenario,
                        newer.c.created_sequence > self.table.c.created_sequence,
                    )
                )
            ),
        )
        statement = delete(self.table).where(
            self.table.c.state.in_(sorted(FINAL_STATES)), self.table.c.ended_at < finished_before, not_(latest_serving)
        )
        for queue, item_ids in (keep or {}).items():
            if item_ids:
                statement = statement.where(
                    not_(and_(self.table.c.queue == queue, self.table.c.item_id.in_(sorted(item_ids))))
                )
        log = self.database.tables.work_log
        orphan_lines = delete(log).where(
            not_(
                exists(
                    select(self.table.c.item_id).where(
                        self.table.c.queue == log.c.queue, self.table.c.item_id == log.c.item_id
                    )
                )
            )
        )
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            deleted = int(connection.execute(statement).rowcount or 0)
            connection.execute(orphan_lines)
            return deleted


__all__ = [
    "SQLWorkLogs",
    "SQLWorkMaintenance",
    "WorkRequestConflictError",
    "item_columns",
    "item_from_row",
    "queue_operation",
]

"""The rows of the ``work_item`` table, and what the parts of ``SQLWorkQueue`` share.

``item_columns`` and ``item_from_row`` read an item row. ``queue_operation`` guards each operation of a part.
``SQLWorkQueueBase`` holds the row lookup and update that the queue and its maintenance sweeps share.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import wraps
from typing import Concatenate, cast

from sqlalchemy import ColumnElement, Select, Table, literal, select, update
from sqlalchemy.engine import Connection, RowMapping

from reef.core.work.queue import WorkItem
from reef.protocol.base import ReefError, canonical_json
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    SequenceCounter,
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


def queue_operation[
    S: SQLWorkPart, **P, R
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


class SQLWorkPart:
    """A part of one ``SQLWorkQueue``: the queue itself, its reads, its log store or its maintenance sweeps.

    Values: ``database`` is the coordination database of the queue. Purpose: ``queue_operation`` reads it to mark the
    enclosing transaction failed.
    """

    database: CoordinationDatabase


class SQLWorkQueueBase(WorkQueue, SQLWorkPart):
    """The row lookup and update helpers that ``SQLWorkQueue``, ``SQLWorkQueueReads`` and ``SQLWorkMaintenance``
    share.

    Values: ``table`` is the ``work_item`` table of ``database``. Purpose: the base of ``SQLWorkQueue``; its
    ``SQLWorkQueueReads`` reads items and its ``SQLWorkMaintenance`` writes items through it.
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


__all__ = [
    "SQLWorkPart",
    "SQLWorkQueueBase",
    "item_columns",
    "item_from_row",
    "queue_operation",
]

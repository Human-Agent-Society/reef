"""The rows of the ``work_item`` table, and what the parts of ``SQLWorkQueue`` share.

``item_columns`` and ``item_from_row`` read an item row. ``queue_operation`` guards each operation of a part.
``SQLWorkRows`` reads and writes single rows in the transaction of its caller.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import wraps
from typing import Any, Concatenate, Literal, cast

from sqlalchemy import (
    CTE,
    ColumnElement,
    Executable,
    Float,
    Select,
    Table,
    Update,
    bindparam,
    delete,
    func,
    insert,
    literal,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.dml import ReturningUpdate

from reef.core.work.queue import HELD_STATES, NewWork, WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    QueueCounters,
    TransactionCoordinationDatabase,
    UndecidedChangeError,
)
from reef.storage.sql.postgres_engine import FLUSH_AFTER, NO_ANSWER

#: The columns of a changed item that a ``WorkItem`` stores as parsed JSON, with the value of an empty column.
STORED_JSON: Mapping[str, object] = {"progress_json": (), "result_json": None, "metadata_json": {}}

#: The columns that a change writes and a ``WorkItem`` does not have, and its number, which the database returns.
NOT_OF_ITEM = frozenset({"changed_at", "queue_sequence", "changed_sequence"})


def item_columns(table: Table, payload: bool) -> Select[tuple[object, ...]]:
    """The read of the columns of ``table`` that ``item_from_row`` reads. Without ``payload``, the read gives an
    empty JSON object for each payload, so the database does not read the stored payloads."""
    if payload:
        return select(*table.c)
    others = (column for column in table.c if column.name != "payload_json")
    return select(*others, literal("{}").label("payload_json"))


def item_from_row(row: RowMapping | Mapping[str, Any]) -> WorkItem:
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


def new_values(work: NewWork, payload_json: str, moment: float, submission_mode: str) -> dict[str, object]:
    """The column values of ``work`` as a queued item created at ``moment``, without its sequences."""
    return {
        "queue": require_text(work.queue, "queue"),
        "item_id": require_text(work.id, "id"),
        "scenario": require_text(work.scenario, "scenario"),
        "kind": require_text(work.kind, "kind"),
        "payload_json": payload_json,
        "state": "queued",
        "submission_mode": submission_mode,
        "serial_key": work.serial_key,
        "available_at": moment if work.available_at is None else work.available_at,
        "created_at": moment,
        "changed_at": moment,
        "attempt_count": 0,
        "progress_json": "[]",
        "metadata_json": "{}",
    }


def new_item(payload: Mapping[str, JsonValue], values: Mapping[str, object], sequence: int) -> WorkItem:
    """The item that ``values``, which are ``new_values``, store with the change ``sequence``."""
    absent = dict.fromkeys(("started_at", "ended_at", "worker_id", "lease_expires_at", "result_json", "error"))
    row = {**absent, **values, "payload_json": "{}", "stopped_attempt_count": 0, "cancelled": False}
    item = item_from_row({**row, "created_sequence": sequence, "changed_sequence": sequence})
    return replace(item, payload=payload)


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

    @property
    def bound_key(self) -> tuple[ColumnElement[bool], ...]:
        """``key`` of the values ``key_queue`` and ``key_item``."""
        return (self.table.c.queue == bindparam("key_queue"), self.table.c.item_id == bindparam("key_item"))

    def saved_item(self, item: WorkItem, values: Mapping[str, object], saved: RowMapping) -> WorkItem:
        """``item`` after a write of the column ``values`` that returned the columns ``returned`` as ``saved``.

        No other column changed since the read of ``item``: each numbered change holds the counter, and a lease
        extension changes only the lease, which ``saved`` has.
        """
        changes = {name: value for name, value in values.items() if name not in NOT_OF_ITEM}
        for name, default in STORED_JSON.items():
            if name in changes:
                text = changes.pop(name)
                changes[name.removesuffix("_json")] = default if text is None else json.loads(cast(str, text))
        if "progress" in changes:
            changes["progress"] = tuple(cast(list[object], changes["progress"]))
        lease = saved["lease_expires_at"]
        changes["lease_expires_at"] = None if lease is None else float(lease)
        changes["changed_sequence"] = int(saved["changed_sequence"])
        return replace(item, **cast(dict[str, Any], changes))

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        lock = lock and self.database.locks_rows

        def build() -> Select[tuple[object, ...]]:
            query = select(self.table).where(*self.bound_key)
            return query.with_for_update() if lock else query

        query = self.database.statements.get(("item", lock), build)
        found = connection.execute(query, {"key_queue": queue, "key_item": item_id}).mappings().first()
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

    def extend_held(
        self,
        connection: Connection,
        queue: str,
        item_id: str,
        worker_id: str,
        now: float,
        lease_seconds: float,
        claim: WorkItem | None,
    ) -> WorkItem | None:
        """Extend the lease of an item in one statement and return the item, or None when ``check_holder`` refuses it."""
        table = self.table

        def build() -> ReturningUpdate[tuple[object, ...]]:
            held = [
                table.c.state.in_(sorted(HELD_STATES)),
                table.c.worker_id == bindparam("held_worker"),
                func.coalesce(table.c.lease_expires_at, bindparam("held_now")) >= bindparam("held_now"),
            ]
            if claim is not None:
                held += [
                    table.c.created_sequence == bindparam("claim_created"),
                    table.c.attempt_count == bindparam("claim_attempt"),
                ]
            # A clock that was set back must not take time from the lease that the worker counts on.
            later = func.greatest(bindparam("held_until", type_=Float), func.coalesce(table.c.lease_expires_at, 0.0))
            return update(table).where(*self.bound_key, *held).values(lease_expires_at=later).returning(table)

        statement = self.database.statements.get(("extend held", claim is None), build)
        bound: dict[str, object] = {
            "key_queue": queue,
            "key_item": item_id,
            "held_worker": worker_id,
            "held_now": now,
            "held_until": now + lease_seconds,
        }
        if claim is not None:
            bound |= {"claim_created": claim.created_sequence, "claim_attempt": claim.attempt_count}
        row = connection.execute(statement, bound, execution_options=FLUSH_AFTER).mappings().first()
        return None if row is None else item_from_row(row)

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
        names = tuple(sorted(values))
        written = self.database.statements.get(
            ("write item", names),
            lambda: (
                update(self.table)
                .where(*self.bound_key)
                .values({name: bindparam(f"new_{name}") for name in names})
                .returning(*self.returned)
            ),
        )
        bound = {"key_queue": item.queue, "key_item": item.id, **{f"new_{name}": values[name] for name in names}}
        saved = connection.execute(written, bound).mappings().first()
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
        return self.saved_item(item, values, saved)

    def write_unchanged_item(
        self, connection: Connection, item: WorkItem, moment: float, changes: Mapping[str, object]
    ) -> WorkItem | None:
        """Write ``changes`` to ``item`` in one statement, if no numbered change came after the read of ``item``.

        The statement takes the next number, and with it the lock of the counter, before it locks the item. Return None
        when it wrote nothing: the item changed or went, or its queue has no counter yet. A number that it took then
        belongs to no change.
        """
        values = changed_values(None, moment, changes)
        # The columns that take the number that the statement itself gives.
        numbered = tuple(name for name in ("changed_sequence", "queue_sequence") if name in values)
        names = tuple(sorted(values.keys() - set(numbered)))

        def build() -> Update:
            step = self.next_number()
            return (
                update(self.table)
                .where(
                    *self.bound_key,
                    self.table.c.changed_sequence == bindparam("read_sequence"),
                    self.table.c.changed_sequence < step.c.value,
                )
                .values(
                    {
                        **{name: bindparam(f"new_{name}") for name in names},
                        **dict.fromkeys(numbered, step.c.value),
                    }
                )
            )

        bound = {
            "step_queue": item.queue,
            "key_queue": item.queue,
            "key_item": item.id,
            "read_sequence": item.changed_sequence,
            **{f"new_{name}": values[name] for name in names},
        }
        written = self.database.statements.get(
            ("write unchanged item", names, numbered), lambda: build().returning(*self.returned)
        )
        saved = connection.execute(written, bound, execution_options=FLUSH_AFTER).mappings().first()
        return None if saved is None else self.saved_item(item, values, saved)

    @property
    def returned(self) -> tuple[ColumnElement[object], ...]:
        """The columns that a write returns: a lease extension can change the lease without a number."""
        return (self.table.c.changed_sequence, self.table.c.lease_expires_at)

    def next_number(self) -> CTE:
        """The part of a statement that locks the counter of ``step_queue`` and takes its next number, ``value``."""
        return self.database.step_counter().cte("step")

    def append_item(
        self,
        connection: Connection,
        work: NewWork,
        sequence: int,
        moment: float,
        *,
        submission_mode: Literal["append", "coalesce"] = "append",
    ) -> WorkItem:
        """Insert ``work`` as a queued item created at ``moment`` with the change sequence ``sequence``. An item that the
        queue holds already raises an error, on PostgreSQL at the next statement or the commit."""
        values = new_values(work, canonical_json(dict(work.payload)), moment, submission_mode)
        connection.execute(
            insert(self.table).values(**values, created_sequence=sequence, changed_sequence=sequence),
            execution_options=NO_ANSWER,
        )
        return new_item(json.loads(str(values["payload_json"])), values, sequence)

    def append_new_item(self, connection: Connection, work: NewWork, moment: float) -> WorkItem | None:
        """``append_item`` in one statement that takes the next number, so the queue waits for nothing else. Return None
        when it stored nothing: the queue holds the item already, or has no counter yet. A number that it took then
        belongs to no change."""
        values = new_values(work, canonical_json(dict(work.payload)), moment, "append")
        names = tuple(values)

        def build() -> Executable:
            step = self.next_number()
            numbered = ("created_sequence", "changed_sequence")
            row = select(
                *(bindparam(f"new_{name}", type_=self.table.c[name].type) for name in names),
                *(step.c.value.label(name) for name in numbered),
            )
            added = postgresql_insert(self.table).from_select([*names, *numbered], row, include_defaults=False)
            return added.on_conflict_do_nothing().returning(self.table.c.created_sequence)

        statement = self.database.statements.get(("append new item",), build)
        bound = {"step_queue": work.queue, **{f"new_{name}": value for name, value in values.items()}}
        sequence = connection.execute(statement, bound, execution_options=FLUSH_AFTER).scalar()
        return None if sequence is None else new_item(dict(work.payload), values, int(sequence))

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


class UnlockedWorkRows(SQLWorkRows):
    """The rows of one transaction without a counter, in which each item is read once.

    Several operations of a request decide from the same read of an item, ``items``, and the write checks that no other
    change came since. ``UndecidedChangeError`` when one came: then an earlier decision of the request can be wrong too.
    """

    def __init__(self, database: CoordinationDatabase) -> None:
        super().__init__(database)
        self.items: dict[tuple[str, str], WorkItem] = {}

    def row(self, connection: Connection, queue: str, item_id: str, *, lock: bool = False) -> WorkItem | None:
        if lock:
            return super().row(connection, queue, item_id, lock=True)
        item = self.items.get((queue, item_id))
        if item is None:
            item = super().row(connection, queue, item_id)
            if item is not None:
                self.items[queue, item_id] = item
        return item

    def write_unchanged_item(
        self, connection: Connection, item: WorkItem, moment: float, changes: Mapping[str, object]
    ) -> WorkItem:
        saved = super().write_unchanged_item(connection, item, moment, changes)
        if saved is None:
            raise UndecidedChangeError(f"{item.queue}/{item.id} changed during the request")
        self.items[item.queue, item.id] = saved
        return saved


__all__ = [
    "SQLWorkPart",
    "SQLWorkRows",
    "UnlockedWorkRows",
    "changed_values",
    "finish_changes",
    "item_columns",
    "item_from_row",
    "new_item",
    "new_values",
    "queue_operation",
]

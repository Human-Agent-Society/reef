"""The work queues in the coordination tables (``SQLWorkQueue``): the SQL implementation of
``reef.storage.coordination.work_queue``."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import ClassVar, Literal

import sqlalchemy
from sqlalchemy import bindparam, delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from reef.core.messages import read_text
from reef.core.work.data import DATA_IMPORT_KIND, DATA_QUEUE, DATA_SYNC_KIND, IMPORT_SNAPSHOT, check_import_snapshot
from reef.core.work.queue import (
    ATTEMPT_DEADLINE,
    DEFERRED_ATTEMPTS,
    FINAL_STATES,
    HELD_STATES,
    TAKE_RESERVED_METADATA,
    NewWork,
    WorkItem,
    is_finite_time,
)
from reef.core.work.training import JOBS_QUEUE, RECORD_UPLOADS_KEY, job_records_content, record_uploads
from reef.protocol.base import JsonValue, ReefError, canonical_json, failure_text, require_text
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError, WorkQueue
from reef.storage.sql.coordination.database import (
    CoordinationDatabase,
    QueueCounters,
    ReadTransactionCoordinationDatabase,
    TransactionCoordinationDatabase,
)
from reef.storage.sql.coordination.training_stops import SQLTrainingStops
from reef.storage.sql.coordination.work_queue_claims import SQLWorkClaims
from reef.storage.sql.coordination.work_queue_logs import SQLWorkLogs
from reef.storage.sql.coordination.work_queue_maintenance import SQLWorkMaintenance
from reef.storage.sql.coordination.work_queue_rows import item_from_row, queue_operation, settle_training_stops
from reef.storage.sql.setup import sqlite_filter
from reef.storage.sql.tables import batches


def check_transition_metadata(queue: str, metadata: Mapping[str, JsonValue] | None) -> None:
    """A failure, handback or retry must preserve the queue's assignment and upload history."""
    if metadata is None:
        return
    for reserved in TAKE_RESERVED_METADATA | {IMPORT_SNAPSHOT}:
        if reserved in metadata:
            raise ValueError(f"{reserved} is reserved for queue assignments")
    if queue == JOBS_QUEUE and RECORD_UPLOADS_KEY in metadata:
        raise ValueError("record uploads can only be registered under the current claim")


#: How often a change of one item tries without a lock before it takes the lock first.
UNLOCKED_TRIES = 3


def finish_changes(moment: float, result: Mapping[str, JsonValue]) -> dict[str, object]:
    """The changes that finish an item at ``moment`` with ``result``."""
    return {
        "state": "finished",
        "result": dict(result),
        "worker_id": None,
        "lease_expires_at": None,
        "ended_at": moment,
    }


class SQLWorkQueue(SQLWorkClaims):
    """Work queues in a coordination database.

    Every numbered change holds the counter row of its queue, so the numbered changes of one queue are serialized:
    two workers that take at once never get the same item, and work on one queue does not wait for another. Lease-only
    extensions (``extend_lease``) lock only the item row and take no counter. On PostgreSQL, a claim and a change of
    one item hold the counter for one statement (``take``, ``change_item``), except in ``transaction``.
    """

    unavailable_errors: ClassVar[tuple[type[Exception], ...]] = (
        *WorkQueue.unavailable_errors,
        OperationalError,
        InterfaceError,
        PoolTimeoutError,
    )

    def __init__(
        self,
        database: CoordinationDatabase,
        *,
        lease_seconds: float = 60.0,
        max_attempts: Mapping[str, int] | None = None,
        default_attempts: int = 3,
    ) -> None:
        super().__init__(lease_seconds=lease_seconds, max_attempts=max_attempts, default_attempts=default_attempts)
        self.database = database
        self.table = database.tables.work_item
        self.training_stops = SQLTrainingStops(self)
        self.logs: SQLWorkLogs = SQLWorkLogs(database)
        self.maintenance: SQLWorkMaintenance = SQLWorkMaintenance(self)

    @contextmanager
    def transaction(self, *queues: str) -> Iterator[SQLWorkQueue]:
        """Run operations on ``queues`` and their preconditions on one connection, under the locks of their counters.

        The yielded queue has this queue's settings and is valid only in the context. An operation that changes
        another queue raises ``ReefError``, and a sweep of ``maintenance`` leaves the other queues alone. Exceptions roll back
        every operation, including a caught failure inside a nested queue operation. No network work belongs here.
        """
        with self.database.write_queues(queues) as (connection, counters):
            database = TransactionCoordinationDatabase(self.database, connection, counters)
            bound = SQLWorkQueue(
                database,
                lease_seconds=self.lease_seconds,
                max_attempts=self.max_attempts,
                default_attempts=self.default_attempts,
            )
            try:
                yield bound
                if database.failed:
                    raise ReefError("a failed queue operation cannot commit its request transaction")
            finally:
                database.close()
        # The operations of the transaction are stored now: wake the workers that wait for their queues.
        for queue in bound.announced:
            self.announce(queue)

    @contextmanager
    def changes(self, *queues: str, announce: bool = True) -> Iterator[tuple[Connection, QueueCounters]]:
        """A write transaction under the counters of ``queues``. With ``announce``, it can give ``queues`` an item to
        take: after it is stored, the workers of this process that wait for one of them look again
        (``WorkQueue.announce``). In a queue of ``transaction``, the outer transaction stores the change and wakes
        them."""
        with self.database.write_queues(queues) as opened:
            yield opened
        for queue in queues if announce else ():
            self.announce(queue)

    @contextmanager
    def read_transaction(self) -> Iterator[SQLWorkQueue]:
        """Run queue reads on one consistent read-only snapshot connection without taking a counter."""
        with self.database.connection(write=False, repeatable_read=True) as connection:
            database = ReadTransactionCoordinationDatabase(self.database, connection)
            bound = SQLWorkQueue(
                database,
                lease_seconds=self.lease_seconds,
                max_attempts=self.max_attempts,
                default_attempts=self.default_attempts,
            )
            try:
                yield bound
            finally:
                database.close()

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

    def current_time(self) -> float:
        return self.database.current_time()

    def change_item(
        self,
        queue: str,
        item_id: str,
        moment: float | None,
        change: Callable[[WorkItem | None], Mapping[str, object] | None],
        *,
        announce: bool = False,
        select_records: bool = False,
        claim: WorkItem | None = None,
        locked: bool = False,
    ) -> WorkItem | None:
        """Store the change that ``change`` decides for one item at ``moment``, and return the stored item. ``moment``
        is None for the time at which the change is decided.

        ``change`` gets the item, or None when there is none. It returns the changes (``changed_values``), or None to
        leave the item as it is. It can run several times, so it must only decide, from its argument alone.
        ``announce`` wakes the workers that wait for the queue after the change. With ``select_records``, a
        change that ends the item also selects the records of its job under ``claim`` (``select_job_records``).

        On a database that ``commits_statements``, the item is read and decided without a lock, and the write checks
        that no other change came between. So the counter is held for one statement. A refusal or a write that loses
        several times is decided again under the lock, and so is each change of ``JOBS_QUEUE``, which can change
        other tables with the item. ``locked`` asks for the lock from the start, for a ``change`` that compares a
        lease with the time after the wait for the lock.
        """
        if self.database.commits_statements and queue != JOBS_QUEUE and not locked:
            for _ in range(UNLOCKED_TRIES):
                with self.database.connection() as connection:
                    item = self.row(connection, queue, item_id)
                    try:
                        changes = change(item)
                    except WorkLeaseLostError:
                        break
                    if item is None or changes is None:
                        return item
                    saved = self.write_unchanged_item(connection, item, self.database.moment(moment), changes)
                if saved is not None:
                    if announce:
                        self.announce(queue)
                    return saved
        with self.changes(queue, announce=announce) as (connection, counters):
            item = self.row(connection, queue, item_id, lock=True)
            changes = change(item)
            if item is None or changes is None:
                return item
            if select_records and changes.get("state") in FINAL_STATES:
                self.select_job_records(connection, item, claim)
            return self.write_item(connection, counters, item, self.database.moment(moment), **changes)

    def change_held_item(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        moment: float,
        change: Callable[[WorkItem], Mapping[str, object] | None],
        *,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        announce: bool = False,
        select_records: bool = False,
    ) -> WorkItem:
        """``change_item`` for an item that ``worker_id`` holds at ``moment``; ``WorkLeaseLostError`` when it does not."""

        def change_held(item: WorkItem | None) -> Mapping[str, object] | None:
            return change(self.check_holder(item, queue, item_id, worker_id, moment, attempt, claim))

        changed = self.change_item(
            queue, item_id, moment, change_held, announce=announce, select_records=select_records, claim=claim
        )
        if changed is None:
            raise ReefError(f"work item {queue}/{item_id} disappeared")
        return changed

    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        return self.append_many((work,), now=now)[0]

    @queue_operation
    def append_many(self, works: Sequence[NewWork], *, now: float | None = None) -> tuple[WorkItem, ...]:
        if not works:
            return ()
        moment = self.database.moment(now)
        encoded = [canonical_json(dict(work.payload)) for work in works]
        by_queue: dict[str, list[str]] = {}
        for work in works:
            by_queue.setdefault(work.queue, []).append(work.id)
        seen: dict[tuple[str, str], tuple[str, WorkItem]] = {}
        results: list[WorkItem] = []
        with self.changes(*by_queue) as (connection, counters):
            for queue_name, ids in by_queue.items():
                for batch in batches(dict.fromkeys(ids)):
                    rows = (
                        connection.execute(
                            select(self.table).where(self.table.c.queue == queue_name, self.table.c.item_id.in_(batch))
                        )
                        .mappings()
                        .all()
                    )
                    for row in rows:
                        existing = item_from_row(row)
                        seen[(queue_name, existing.id)] = (canonical_json(dict(existing.payload)), existing)
            new_rows: list[dict[str, object]] = []
            for work, payload in zip(works, encoded, strict=True):
                key = (work.queue, work.id)
                prior = seen.get(key)
                if prior is None:
                    queue_name = require_text(work.queue, "queue")
                    item_id = require_text(work.id, "id")
                    scenario = require_text(work.scenario, "scenario")
                    kind = require_text(work.kind, "kind")
                    sequence = counters.next(queue_name)
                    available_at = moment if work.available_at is None else work.available_at
                    new_rows.append(
                        {
                            "queue": queue_name,
                            "item_id": item_id,
                            "scenario": scenario,
                            "kind": kind,
                            "payload_json": payload,
                            "state": "queued",
                            "submission_mode": "append",
                            "serial_key": work.serial_key,
                            "available_at": available_at,
                            "created_at": moment,
                            "changed_at": moment,
                            "attempt_count": 0,
                            "progress_json": "[]",
                            "metadata_json": "{}",
                            "created_sequence": sequence,
                            "changed_sequence": sequence,
                        }
                    )
                    item = WorkItem(
                        queue=queue_name,
                        id=item_id,
                        scenario=scenario,
                        kind=kind,
                        payload=dict(work.payload),
                        state="queued",
                        serial_key=work.serial_key,
                        available_at=available_at,
                        created_at=moment,
                        started_at=None,
                        ended_at=None,
                        attempt_count=0,
                        stopped_attempt_count=0,
                        worker_id=None,
                        lease_expires_at=None,
                        progress=(),
                        result=None,
                        error=None,
                        metadata={},
                        created_sequence=sequence,
                        changed_sequence=sequence,
                        submission_mode="append",
                        cancelled=False,
                    )
                    prior = (payload, item)
                    seen[key] = prior
                elif prior[0] != payload:
                    raise WorkConflictError(f"{work.queue}/{work.id} exists with a different payload")
                results.append(prior[1])
            if new_rows:
                connection.execute(insert(self.table), new_rows)
        return tuple(results)

    @queue_operation
    def request(
        self,
        queue: str,
        scenario: str,
        kind: str,
        serial_key: str,
        payload: Mapping[str, JsonValue],
        *,
        available_at: float | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = self.database.moment(now)
        wanted = moment if available_at is None else available_at
        # The serial index covers only active rows. Keep the literal predicate that proves its applicability
        # and disqualify broader equality indexes whose tie SQLite otherwise breaks by creation order.
        state = self.table.c.state if self.database.locks_rows else sqlite_filter(self.table.c.state)
        scenario_column = self.table.c.scenario if self.database.locks_rows else sqlite_filter(self.table.c.scenario)
        waiting = (
            select(self.table)
            .where(
                self.table.c.queue == queue,
                self.table.c.serial_key == serial_key,
                state == "queued",
                self.table.c.submission_mode == "coalesce",
                scenario_column == scenario,
                self.table.c.kind == kind,
            )
            .order_by(self.table.c.created_sequence)
            .limit(1)
        )
        if not self.database.locks_rows:
            waiting = waiting.where(sqlalchemy.literal_column("state IN ('queued', 'assigned', 'running')"))
        owner = read_text(payload, "owner") if kind == DATA_SYNC_KIND else None
        # Check for an already-queued matching item without taking the lock of the queue's counter.
        with self.database.read() as connection:
            read_waiting = waiting
            if owner is not None:
                if connection.dialect.name == "sqlite":
                    read_waiting = read_waiting.where(func.json_extract(self.table.c.payload_json, "$.owner") == owner)
                else:
                    read_waiting = read_waiting.where(
                        sqlalchemy.cast(self.table.c.payload_json, JSONB).contains({"owner": owner})
                    )
            found_read = connection.execute(read_waiting).mappings().first()
            if found_read is not None:
                queued_read = item_from_row(found_read)
                if queued_read.available_at <= wanted:
                    return queued_read
        with self.changes(queue) as (connection, counters):
            if owner is not None:
                if connection.dialect.name == "sqlite":
                    waiting = waiting.where(func.json_extract(self.table.c.payload_json, "$.owner") == owner)
                else:
                    waiting = waiting.where(
                        sqlalchemy.cast(self.table.c.payload_json, JSONB).contains({"owner": owner})
                    )
            found = connection.execute(waiting).mappings().first()
            if found is not None:
                queued = item_from_row(found)
                if queued.available_at <= wanted:
                    return queued
                return self.write_item(connection, counters, queued, moment, available_at=wanted)
            sequence = counters.next(queue)
            work = NewWork(
                queue,
                f"{serial_key}:{sequence}",
                scenario,
                kind,
                payload,
                serial_key=serial_key,
                available_at=available_at,
            )
            return self.append_item(connection, work, sequence, moment, submission_mode="coalesce")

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

    @queue_operation
    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = self.database.moment(now)
        # A lease extension numbers no change, so it takes no counter. ``held`` locks the item's row (PostgreSQL) or
        # the database (SQLite), so no other write changes the item between the check and the update.
        with self.database.connection(write=True) as connection:
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            # A clock that was set back must not take time from the lease that the worker counts on.
            lease_expires_at = max(moment + self.lease_seconds, item.lease_expires_at or 0.0)
            connection.execute(
                update(self.table).where(*self.key(item.queue, item.id)).values(lease_expires_at=lease_expires_at)
            )
            return replace(item, lease_expires_at=lease_expires_at)

    @queue_operation
    def start(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = self.database.moment(now)
        return self.change_held_item(
            queue,
            item_id,
            worker_id,
            moment,
            lambda item: None if item.state == "running" else {"state": "running"},
            claim=claim,
        )

    @queue_operation
    def append_progress(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        progress: Mapping[str, JsonValue],
        *,
        number: int,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = self.database.moment(now)

        def add(item: WorkItem) -> Mapping[str, object] | None:
            if number < len(item.progress):
                return None
            if number != len(item.progress):
                raise ValueError(f"progress number {number} skips {len(item.progress)}")
            return {"progress": (*item.progress, dict(progress))}

        return self.change_held_item(queue, item_id, worker_id, moment, add, attempt=attempt, claim=claim)

    @queue_operation
    def retained_job_records(self, scenario: str, job_id: str) -> str | None:
        table = self.database.tables.job_record_selection
        with self.database.read() as connection:
            selected = connection.execute(
                select(table.c.content).where(table.c.scenario == scenario, table.c.job_id == job_id)
            ).first()
        return job_records_content(job_id) if selected is None else selected.content

    @queue_operation
    def forget_job_records(self, scenario: str) -> None:
        table = self.database.tables.job_record_selection
        with self.database.write_queues((JOBS_QUEUE,)) as (connection, _):
            connection.execute(delete(table).where(table.c.scenario == scenario))

    def select_job_records(self, connection: Connection, item: WorkItem, claim: WorkItem | None) -> None:
        """Select a confirmed upload or explicit absence under the same queue lock as the terminal claim.

        An interrupted upload selects absence. Attempts without a registration preserve the legacy lookup.
        """
        if item.queue != JOBS_QUEUE:
            return
        state = record_uploads(item).get(str(item.attempt_count))
        if state is None:
            return
        if claim is None:
            raise WorkLeaseLostError("selecting job records requires the current claim")
        content = None
        if state == "stored":
            content = job_records_content(item.id, created_sequence=item.created_sequence, attempt=item.attempt_count)
        table = self.database.tables.job_record_selection
        connection.execute(delete(table).where(table.c.scenario == item.scenario, table.c.job_id == item.id))
        connection.execute(insert(table).values(scenario=item.scenario, job_id=item.id, content=content))

    @queue_operation
    def finish(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        result: Mapping[str, JsonValue],
        *,
        claim: WorkItem | None = None,
        now: float | None = None,
    ) -> WorkItem:
        moment = self.database.moment(now)
        return self.change_held_item(
            queue,
            item_id,
            worker_id,
            moment,
            lambda _: finish_changes(moment, result),
            claim=claim,
            announce=True,
            select_records=True,
        )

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

    @queue_operation
    def fail(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        error: str,
        *,
        retryable: bool,
        now: float | None = None,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        available_at: float | None = None,
        requeue_at_back: bool = False,
    ) -> WorkItem:
        error = failure_text(error)
        check_transition_metadata(queue, metadata)
        if available_at is not None and not is_finite_time(available_at):
            raise ValueError("available_at is a finite time or None")
        moment = self.database.moment(now)

        def end_attempt(item: WorkItem) -> Mapping[str, object]:
            again = retryable and self.has_attempts_left(item)
            changes: dict[str, object] = {
                "state": "queued" if again else "failed",
                "error": error,
                "worker_id": None,
                "lease_expires_at": None,
                "ended_at": None if again else moment,
                "metadata_json": canonical_json({**item.metadata, **(metadata or {})}),
            }
            if again and available_at is not None:
                changes["available_at"] = float(available_at)
            changes["requeue_at_back"] = again and requeue_at_back
            return changes

        return self.change_held_item(
            queue,
            item_id,
            worker_id,
            moment,
            end_attempt,
            attempt=attempt,
            claim=claim,
            announce=True,
            select_records=True,
        )

    @queue_operation
    def give_back(
        self,
        queue: str,
        item_id: str,
        worker_id: str,
        *,
        now: float | None = None,
        available_at: float | None = None,
        error: str = "the worker stopped",
        deferred: bool = False,
        attempt: int | None = None,
        claim: WorkItem | None = None,
        final: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem:
        error = failure_text(error)
        check_transition_metadata(queue, metadata)
        if available_at is not None and not is_finite_time(available_at):
            raise ValueError("available_at is a finite time or None")
        moment = self.database.moment(now)

        def end_attempt(item: WorkItem) -> Mapping[str, object]:
            # The count grows from the stored row in the give-back's own change, so a deferral counts once, and an
            # attempt that no longer holds the item counts none.
            written = {**item.metadata, **(metadata or {})}
            if deferred:
                written[DEFERRED_ATTEMPTS] = item.deferred_attempt_count + 1
            stopped_count = item.stopped_attempt_count + 1
            # Every attempt so far was given back without completing or failing; clear started_at so deferral/stop
            # wait time does not count as execution time.
            reset_started = stopped_count == item.attempt_count
            return {
                "state": "failed" if final else "queued",
                "error": error,
                "worker_id": None,
                "lease_expires_at": None,
                "started_at": None if reset_started else item.started_at,
                "ended_at": moment if final else None,
                "available_at": moment if available_at is None else available_at,
                "stopped_attempt_count": stopped_count,
                "metadata_json": canonical_json(written),
            }

        return self.change_held_item(
            queue, item_id, worker_id, moment, end_attempt, attempt=attempt, claim=claim, announce=True
        )

    @queue_operation
    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        expected_attempt: int | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        check_transition_metadata(queue, metadata)
        moment = self.database.moment(now)

        def queue_again(item: WorkItem | None) -> Mapping[str, object] | None:
            if (
                item is None
                or not item.final
                or (expected_attempt is not None and item.attempt_count != expected_attempt)
            ):
                return None
            # The retry waits for capacity as a new item does: an item that failed after its last deferral would
            # otherwise fail again at the first refusal. Its attempt also gets a new deadline.
            written = {
                name: value
                for name, value in item.metadata.items()
                if keep_deferrals or name not in (DEFERRED_ATTEMPTS, ATTEMPT_DEADLINE)
            }
            written.update(metadata or {})
            return {
                "state": "queued",
                "cancelled": False,
                "result": None,
                "ended_at": None,
                "available_at": moment,
                "metadata_json": canonical_json(written),
            }

        return self.change_item(queue, item_id, moment, queue_again, announce=True)

    @queue_operation
    def relabel_failed(
        self, queue: str, item_id: str, error: str, metadata: Mapping[str, JsonValue]
    ) -> WorkItem | None:
        error = failure_text(error)
        check_transition_metadata(queue, metadata)
        moment = self.database.current_time()

        def relabel(item: WorkItem | None) -> Mapping[str, object] | None:
            if item is None or item.state != "failed":
                return None
            return {"error": error, "metadata_json": canonical_json({**item.metadata, **metadata})}

        return self.change_item(queue, item_id, moment, relabel)

    @queue_operation
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        error = failure_text(error)
        moment = self.database.current_time()

        def end(item: WorkItem | None) -> Mapping[str, object] | None:
            if item is None or item.final:
                return None
            return {
                "state": "failed",
                "cancelled": True,
                "error": error,
                "worker_id": None,
                "lease_expires_at": None,
                "ended_at": moment,
            }

        return self.change_item(queue, item_id, moment, end, announce=True)

    @queue_operation
    def cancel_items(
        self, queue: str, item_ids: Sequence[str], error: str, *, metadata: Mapping[str, JsonValue] | None = None
    ) -> int:
        error = failure_text(error)
        check_transition_metadata(queue, metadata or {})
        open_items = select(self.table.c.item_id, self.table.c.metadata_json).where(
            self.table.c.queue == queue, self.table.c.state.not_in(sorted(FINAL_STATES))
        )
        if self.database.locks_rows:
            open_items = open_items.with_for_update()
        cancel_item = (
            update(self.table)
            .where(self.table.c.queue == queue, self.table.c.item_id == bindparam("cancelled_item_id"))
            .values(
                changed_sequence=bindparam("cancel_sequence"),
                changed_at=bindparam("cancel_time"),
                cancelled=True,
                state="failed",
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=bindparam("cancel_time"),
                metadata_json=bindparam("cancel_metadata"),
            )
        )
        cancelled_count = 0
        # One transaction for each batch: the counter row, which every numbered change of the queue waits for, is held for one
        # batch of items and not for all of them.
        for batch in batches(dict.fromkeys(item_ids)):
            moment = self.database.current_time()
            with self.changes(queue) as (connection, counters):
                found = {
                    row.item_id: row.metadata_json
                    for row in connection.execute(open_items.where(self.table.c.item_id.in_(batch)))
                }
                changes = [
                    {
                        "cancelled_item_id": item_id,
                        "cancel_sequence": counters.next(queue),
                        "cancel_time": moment,
                        "cancel_metadata": (
                            canonical_json({**json.loads(found[item_id]), **metadata}) if metadata else found[item_id]
                        ),
                    }
                    for item_id in batch
                    if item_id in found
                ]
                if changes:
                    connection.execute(cancel_item, changes)
                    settle_training_stops(
                        connection, self.database.tables.training_stop, queue, set(found), now=moment
                    )
                cancelled_count += len(changes)
        return cancelled_count

    @queue_operation
    def write_metadata(
        self, queue: str, item_id: str, name: str, value: JsonValue, *, lease: WorkItem | tuple[str, int] | None = None
    ) -> WorkItem | None:
        require_text(name, "name")
        if name in TAKE_RESERVED_METADATA:
            raise ValueError(f"{name} is reserved for queue assignments")

        def set_value(item: WorkItem | None) -> Mapping[str, object] | None:
            moment = self.database.current_time()
            if isinstance(lease, WorkItem):
                if lease.worker_id is None:
                    raise WorkLeaseLostError(f"no worker holds the claim for {queue}/{item_id}")
                self.check_holder(item, queue, item_id, lease.worker_id, moment, claim=lease)
            elif lease is not None:
                worker_id, attempt = lease
                self.check_holder(item, queue, item_id, worker_id, moment, attempt)
            if queue == JOBS_QUEUE and name == RECORD_UPLOADS_KEY and item is not None:
                if not isinstance(lease, WorkItem):
                    raise WorkLeaseLostError("record uploads require the job's current claim")
                previous = record_uploads(item)
                uploads = record_uploads(replace(item, metadata={name: value}))
                key = str(item.attempt_count)
                if key not in uploads or uploads != {**previous, key: uploads[key]}:
                    raise ValueError("only the current attempt can register a record upload")
                if uploads[key] != previous.get(key) and (
                    (previous.get(key), uploads[key])
                    not in ((None, "absent"), (None, "uploading"), ("absent", "uploading"), ("uploading", "stored"))
                ):
                    raise ValueError("invalid record upload transition")
            if name == IMPORT_SNAPSHOT:
                if (
                    not isinstance(lease, WorkItem)
                    or item is None
                    or (lease.queue, lease.id) != (queue, item_id)
                    or queue != DATA_QUEUE
                    or item.kind != DATA_IMPORT_KIND
                    or item.lease_expires_at is None
                    or item.lease_expires_at <= self.database.current_time()
                    or item.payload != lease.payload
                    or item.scenario != lease.scenario
                ):
                    raise WorkLeaseLostError("an import snapshot requires the current import claim")
                check_import_snapshot(value)
                # The first claim marks an unstarted import with {} before any source access. A previous
                # attempt without this marker could have committed an unreported batch on older software.
                if name not in item.metadata and (item.attempt_count > 1 or item.progress):
                    return None
                # An empty proposal reads the winning selection under the claim. Never overwrite a winner.
                if name in item.metadata and item.metadata[name] != {}:
                    return None
            if item is None or (
                name in item.metadata and canonical_json(item.metadata[name]) == canonical_json(value)
            ):
                return None
            return {"metadata_json": canonical_json({**item.metadata, name: value})}

        return self.change_item(queue, item_id, None, set_value, locked=lease is not None)


__all__ = ["SQLWorkQueue"]

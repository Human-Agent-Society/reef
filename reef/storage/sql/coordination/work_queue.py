"""The work queues in the coordination tables (``SQLWorkQueue``): the SQL implementation of
``reef.storage.coordination.work_queue``."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property
from typing import ClassVar, Literal

import sqlalchemy
from sqlalchemy import (
    ColumnElement,
    Select,
    and_,
    bindparam,
    case,
    exists,
    func,
    insert,
    literal_column,
    not_,
    select,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from reef.core.messages import read_text
from reef.core.work.data import DATA_SYNC_KIND
from reef.core.work.queue import (
    DEFERRED_ATTEMPTS,
    FINAL_STATES,
    HELD_STATES,
    OPEN_STATES,
    RUN_SCOPE,
    NewWork,
    WorkItem,
    is_finite_time,
)
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.work_queue import (
    FairGroup,
    WorkBacklog,
    WorkConflictError,
    WorkLeaseLostError,
    WorkQueue,
    check_kinds,
)
from reef.storage.sql.coordination.database import (
    WORK_SEQUENCE,
    CoordinationDatabase,
    ReadTransactionCoordinationDatabase,
    SequenceCounter,
    TransactionCoordinationDatabase,
)
from reef.storage.sql.coordination.work_queue_logs import SQLWorkLogs
from reef.storage.sql.coordination.work_queue_maintenance import SQLWorkMaintenance
from reef.storage.sql.coordination.work_queue_rows import SQLWorkQueueBase, item_from_row, queue_operation
from reef.storage.sql.tables import batches, item_row_batches


class SQLWorkQueue(SQLWorkQueueBase):
    """Work queues in a coordination database.

    Every numbered change holds the ``WORK_SEQUENCE`` counter row, so those changes across all queues are serialized:
    two workers that take at once never get the same item. Lease-only extensions (``extend_lease``) lock only the
    item row and take no counter. ``take`` selects the oldest item that the worker can take.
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
        self.logs: SQLWorkLogs = SQLWorkLogs(database)
        self.maintenance: SQLWorkMaintenance = SQLWorkMaintenance(self)

    @contextmanager
    def transaction(self) -> Iterator[SQLWorkQueue]:
        """Run queue operations and their preconditions on one connection under the work counter lock.

        The yielded queue has this queue's settings and is valid only in the context. Exceptions roll back
        every operation, including a caught failure inside a nested queue operation. No network work belongs here.
        """
        # A due sample of the time is taken here, because the operations inside the transaction take none.
        self.database.current_time()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            database = TransactionCoordinationDatabase(self.database, connection, counter)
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

    @contextmanager
    def read_transaction(self) -> Iterator[SQLWorkQueue]:
        """Run queue reads on one consistent read-only snapshot connection without taking ``WORK_SEQUENCE``."""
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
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
                    sequence = counter.next()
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
            for chunk in item_row_batches(new_rows):
                connection.execute(insert(self.table).values(chunk))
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
        waiting = (
            select(self.table)
            .where(
                self.table.c.queue == queue,
                self.table.c.serial_key == serial_key,
                self.table.c.state == "queued",
                self.table.c.submission_mode == "coalesce",
                self.table.c.scenario == scenario,
                self.table.c.kind == kind,
            )
            .order_by(self.table.c.created_sequence)
            .limit(1)
        )
        owner = read_text(payload, "owner") if kind == DATA_SYNC_KIND else None
        # Check for an already-queued matching item without taking the global WORK_SEQUENCE write lock.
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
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
                return self.write_item(connection, counter, queued, moment, available_at=wanted)
            sequence = counter.next()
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

    @staticmethod
    def _group_key(col: ColumnElement[str], dialect: str) -> ColumnElement[str]:
        if dialect == "sqlite":
            pos = func.instr(col, ":")
            return case((pos > 0, func.substr(col, 1, pos - 1)), else_=col)
        pos = func.strpos(col, ":")
        return case((pos > 0, func.split_part(col, ":", 1)), else_=col)

    @cached_property
    def ready(self) -> ColumnElement[bool]:
        """Whether an item waits for no more than a worker: it is queued, available at ``look_moment``, and has no
        earlier open item of its serial key."""
        item = self.table
        earlier = self.table.alias("earlier")
        blocked = exists(
            select(earlier.c.item_id).where(
                earlier.c.queue == item.c.queue,
                earlier.c.serial_key == item.c.serial_key,
                earlier.c.serial_key.is_not(None),
                earlier.c.created_sequence < item.c.created_sequence,
                # Literal predicate lets SQLite and PostgreSQL match the partial index at prepare time.
                literal_column("earlier.state IN ('queued', 'assigned', 'running')"),
            )
        )
        return and_(
            item.c.state == "queued",
            item.c.available_at <= bindparam("look_moment"),
            not_(and_(item.c.serial_key.is_not(None), blocked)),
        )

    @cached_property
    def takeable(self) -> tuple[ColumnElement[bool], ...]:
        """The conditions of an item that a worker can take: ``ready``, in the queue ``look_queue`` and of one of the
        kinds ``look_kinds``."""
        return (
            self.table.c.queue == bindparam("look_queue"),
            self.table.c.kind.in_(bindparam("look_kinds", expanding=True)),
            self.ready,
        )

    @cached_property
    def any_takeable(self) -> Select[tuple[str]]:
        """The query of a look for an item. Each idle worker runs it several times a second, and to build it takes
        longer than to run it."""
        return select(self.table.c.item_id).where(*self.takeable).limit(1)

    def has_claimable(
        self,
        queue: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        exclude_item_ids: Collection[str] = (),
    ) -> bool:
        """Whether at least one item in ``queue`` matches ``take`` without acquiring ``WORK_SEQUENCE``."""
        if not kinds:
            return False
        any_takeable = self.any_takeable
        if exclude_item_ids:
            any_takeable = any_takeable.where(self.table.c.item_id.not_in(sorted(exclude_item_ids)))
        look = {"look_queue": queue, "look_kinds": list(kinds), "look_moment": self.database.moment(now)}
        with self.database.read() as connection:
            return connection.execute(any_takeable, look).first() is not None

    @queue_operation
    def backlog(self, queue: str, *, kinds: Sequence[str] | None = None, now: float | None = None) -> WorkBacklog:
        check_kinds(kinds)
        moment = self.database.moment(now)
        item = self.table
        # Equality on the queue and the open states: the index by queue and state skips the ended items.
        conditions = [item.c.queue == queue, item.c.state.in_(sorted(OPEN_STATES))]
        if kinds is not None:
            conditions.append(item.c.kind.in_(list(kinds)))
        look = select(item.c.state, item.c.available_at, self.ready.label("ready")).where(*conditions).subquery("look")
        query = select(
            func.count(),
            func.count(case((look.c.ready, 1))),
            func.count(case((look.c.state.in_(sorted(HELD_STATES)), 1))),
            func.min(case((look.c.ready, look.c.available_at))),
        )
        with self.database.read() as connection:
            open_count, ready, held, first_available = connection.execute(query, {"look_moment": moment}).one()
        return WorkBacklog(
            ready=ready,
            waiting=open_count - ready - held,
            held=held,
            oldest_ready_age_seconds=None if first_available is None else moment - first_available,
        )

    @queue_operation
    def take(
        self,
        queue: str,
        worker_id: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        run_scope: str | None = None,
        exclude_item_ids: Collection[str] = (),
        fair_group: FairGroup | None = None,
        item_ids: Collection[str] | None = None,
    ) -> WorkItem | None:
        """Claim an eligible item, keeping earlier serial predecessors in the blocking query."""
        require_text(worker_id, "worker_id")
        if run_scope is not None:
            require_text(run_scope, "run_scope")
        if fair_group is not None and fair_group not in ("scenario", "id_prefix"):
            raise ValueError(f"unknown fair_group {fair_group!r}")
        if not kinds:
            return None
        moment = self.database.moment(now)
        item = self.table
        conditions = list(self.takeable)
        any_takeable = self.any_takeable
        if exclude_item_ids:
            not_excluded = item.c.item_id.not_in(sorted(exclude_item_ids))
            conditions.append(not_excluded)
            any_takeable = any_takeable.where(not_excluded)
        if item_ids is not None:
            named = item.c.item_id.in_(sorted(item_ids))
            conditions.append(named)
            any_takeable = any_takeable.where(named)
        look = {"look_queue": queue, "look_kinds": list(kinds), "look_moment": moment}
        # Most looks find nothing: read first, so that an idle worker takes no write lock. The write runs the query
        # again, so an item that another worker took meanwhile is not taken twice.
        with self.database.read() as connection:
            dialect = connection.dialect.name
            if connection.execute(any_takeable, look).first() is None:
                return None
        base_query = select(item).where(*conditions)
        order_sequence = func.coalesce(item.c.queue_sequence, item.c.created_sequence)
        if fair_group is None:
            query = base_query.order_by(order_sequence).limit(1)
        else:
            active = self.table.alias("active")
            active_branches = []
            for state in sorted(HELD_STATES):
                if fair_group == "scenario":
                    branch_group: ColumnElement[str] = active.c.scenario
                else:
                    branch_group = self._group_key(active.c.item_id, dialect)
                active_branches.append(
                    select(branch_group.label("group_key")).where(active.c.queue == queue, active.c.state == state)
                )
            if fair_group == "scenario":
                item_group: ColumnElement[str] = item.c.scenario
            else:
                item_group = self._group_key(item.c.item_id, dialect)
            # Split HELD_STATES via UNION ALL so SQLite probes the (queue, state) index instead of scanning
            # work_item_by_scenario, and group in a subquery so PostgreSQL never sees mismatched GROUP BY binds.
            active_keys = union_all(*active_branches).subquery("active_keys")
            active_counts = (
                select(active_keys.c.group_key, func.count().label("active_count"))
                .group_by(active_keys.c.group_key)
                .cte("active_counts")
            )
            query = (
                select(item)
                .select_from(item.outerjoin(active_counts, active_counts.c.group_key == item_group))
                .where(*conditions)
                .order_by(func.coalesce(active_counts.c.active_count, 0), order_sequence)
                .limit(1)
            )
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True, of=item)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if now is None:
                # The wait for the counter can be longer than a lease, which starts now.
                moment = self.database.transaction_time()
            found = connection.execute(query, {**look, "look_moment": moment}).mappings().first()
            if found is None:
                return None
            chosen = item_from_row(found)
            metadata = dict(chosen.metadata)
            if run_scope is not None:
                metadata[RUN_SCOPE] = {"attempt": chosen.attempt_count + 1, "scope": run_scope}
            else:
                metadata.pop(RUN_SCOPE, None)
            return self.write_item(
                connection,
                counter,
                chosen,
                moment,
                state="assigned",
                worker_id=worker_id,
                lease_expires_at=moment + self.lease_seconds,
                attempt_count=chosen.attempt_count + 1,
                metadata_json=canonical_json(metadata),
                started_at=moment if chosen.started_at is None else chosen.started_at,
                error=None,
            )

    @queue_operation
    def extend_lease(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = self.database.moment(now)
        lease_expires_at = moment + self.lease_seconds
        # A lease extension numbers no change, so it takes no counter. ``held`` locks the item's row (PostgreSQL) or
        # the database (SQLite), so no other write changes the item between the check and the update.
        with self.database.connection(write=True) as connection:
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            connection.execute(
                update(self.table).where(*self.key(item.queue, item.id)).values(lease_expires_at=lease_expires_at)
            )
            return replace(item, lease_expires_at=lease_expires_at)

    @queue_operation
    def start(
        self, queue: str, item_id: str, worker_id: str, *, claim: WorkItem | None = None, now: float | None = None
    ) -> WorkItem:
        moment = self.database.moment(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            return (
                item
                if item.state == "running"
                else self.write_item(connection, counter, item, moment, state="running")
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
            if number < len(item.progress):
                return item
            if number != len(item.progress):
                raise ValueError(f"progress number {number} skips {len(item.progress)}")
            return self.write_item(connection, counter, item, moment, progress=(*item.progress, dict(progress)))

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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
            return self.finish_item(connection, counter, item, moment, result)

    def finish_item(
        self,
        connection: Connection,
        counter: SequenceCounter,
        item: WorkItem,
        moment: float,
        result: Mapping[str, JsonValue],
    ) -> WorkItem:
        """Finish an item in its caller's transaction after the caller has checked its claim or created it."""
        return self.write_item(
            connection,
            counter,
            item,
            moment,
            state="finished",
            result=dict(result),
            worker_id=None,
            lease_expires_at=None,
            ended_at=moment,
        )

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
        require_text(error, "error")
        if metadata is not None and RUN_SCOPE in metadata:
            raise ValueError(f"{RUN_SCOPE} is reserved for queue assignments")
        if available_at is not None and not is_finite_time(available_at):
            raise ValueError("available_at is a finite time or None")
        moment = self.database.moment(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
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
            if again and requeue_at_back:
                changes["queue_sequence"] = counter.next()
            return self.write_item(connection, counter, item, moment, **changes)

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
        require_text(error, "error")
        if available_at is not None and not is_finite_time(available_at):
            raise ValueError("available_at is a finite time or None")
        moment = self.database.moment(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, attempt, claim)
            # The count grows from the stored row in the give-back's own change, so a deferral counts once, and an
            # attempt that no longer holds the item counts none.
            written = {**item.metadata, **(metadata or {})}
            if deferred:
                written[DEFERRED_ATTEMPTS] = item.deferred_attempt_count + 1
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="failed" if final else "queued",
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment if final else None,
                available_at=moment if available_at is None else available_at,
                stopped_attempt_count=item.stopped_attempt_count + 1,
                metadata_json=canonical_json(written),
            )

    @queue_operation
    def retry(
        self,
        queue: str,
        item_id: str,
        *,
        now: float | None = None,
        keep_deferrals: bool = False,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> WorkItem | None:
        moment = self.database.moment(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or not item.final:
                return item
            # The retry waits for capacity as a new item does: an item that failed after its last deferral would
            # otherwise fail again at the first refusal.
            written = {
                name: value for name, value in item.metadata.items() if keep_deferrals or name != DEFERRED_ATTEMPTS
            }
            written.update(metadata or {})
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="queued",
                cancelled=False,
                result=None,
                ended_at=None,
                available_at=moment,
                metadata_json=canonical_json(written),
            )

    @queue_operation
    def relabel_failed(
        self, queue: str, item_id: str, error: str, metadata: Mapping[str, JsonValue]
    ) -> WorkItem | None:
        require_text(error, "error")
        if RUN_SCOPE in metadata:
            raise ValueError(f"{RUN_SCOPE} is reserved for queue assignments")
        moment = self.database.current_time()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or item.state != "failed":
                return item
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                error=error,
                metadata_json=canonical_json({**item.metadata, **metadata}),
            )

    @queue_operation
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        require_text(error, "error")
        moment = self.database.current_time()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or item.final:
                return item
            return self.write_item(
                connection,
                counter,
                item,
                moment,
                state="failed",
                cancelled=True,
                error=error,
                worker_id=None,
                lease_expires_at=None,
                ended_at=moment,
            )

    @queue_operation
    def cancel_items(self, queue: str, item_ids: Sequence[str], error: str) -> int:
        require_text(error, "error")
        open_items = select(self.table.c.item_id).where(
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
            )
        )
        cancelled_count = 0
        # One transaction for each batch: the counter row, which every numbered change waits for, is held for one
        # batch of items and not for all of them.
        for batch in batches(dict.fromkeys(item_ids)):
            moment = self.database.current_time()
            with self.database.write(WORK_SEQUENCE) as (connection, counter):
                found = set(connection.execute(open_items.where(self.table.c.item_id.in_(batch))).scalars())
                changes = [
                    {"cancelled_item_id": item_id, "cancel_sequence": counter.next(), "cancel_time": moment}
                    for item_id in batch
                    if item_id in found
                ]
                if changes:
                    connection.execute(cancel_item, changes)
                cancelled_count += len(changes)
        return cancelled_count

    @queue_operation
    def write_metadata(
        self, queue: str, item_id: str, name: str, value: JsonValue, *, lease: WorkItem | tuple[str, int] | None = None
    ) -> WorkItem | None:
        require_text(name, "name")
        if name == RUN_SCOPE:
            raise ValueError(f"{name} is reserved for queue assignments")
        # A due sample of the time is taken before the transaction, which other writers wait for.
        self.database.current_time()
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            moment = self.database.transaction_time()
            if lease is None:
                item = self.row(connection, queue, item_id, lock=True)
            elif isinstance(lease, WorkItem):
                if lease.worker_id is None:
                    raise WorkLeaseLostError(f"no worker holds the claim for {queue}/{item_id}")
                item = self.held(connection, queue, item_id, lease.worker_id, moment, claim=lease)
            else:
                worker_id, attempt = lease
                item = self.held(connection, queue, item_id, worker_id, moment, attempt)
            if item is None or (
                name in item.metadata and canonical_json(item.metadata[name]) == canonical_json(value)
            ):
                return item
            return self.write_item(
                connection, counter, item, moment, metadata_json=canonical_json({**item.metadata, name: value})
            )


__all__ = ["SQLWorkQueue"]

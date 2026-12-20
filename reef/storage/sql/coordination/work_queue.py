"""The work queues in the coordination tables (``SQLWorkQueue``): the SQL implementation of
``reef.storage.coordination.work_queue``."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from typing import ClassVar, Concatenate, Literal, cast

import sqlalchemy
from sqlalchemy import (
    ColumnElement,
    Select,
    Table,
    and_,
    bindparam,
    case,
    delete,
    exists,
    func,
    insert,
    literal,
    literal_column,
    not_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from reef.core.errors import ReefError
from reef.core.messages import read_text
from reef.core.values import canonical_json, require_integer, require_text
from reef.core.work.data import DATA_SYNC_KIND
from reef.core.work.inference import SERVING_KIND, SERVING_QUEUE
from reef.storage.coordination.work_queue import (
    DEFERRED_ATTEMPTS,
    FINAL_STATES,
    HELD_STATES,
    RUN_SCOPE,
    WORK_STATES,
    FairGroup,
    JsonValue,
    NewWork,
    WorkConflictError,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkLogs,
    WorkMaintenance,
    WorkQueue,
    check_id_prefix,
    check_log_page,
    check_page,
    check_prefix_state_counts,
    check_states,
    clock,
    is_finite_time,
)
from reef.storage.sql.coordination.database import (
    WORK_SEQUENCE,
    CoordinationDatabase,
    SequenceCounter,
    TransactionCoordinationDatabase,
)
from reef.storage.sql.setup import prefix_range
from reef.storage.sql.tables import batches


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
    S: SQLWorkQueue | SQLWorkLogs | SQLWorkMaintenance, **P, R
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


class SQLWorkQueue(WorkQueue):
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

    @queue_operation
    def signing_key(self) -> str:
        """The deployment's persistent server-only HMAC key: 32 random bytes encoded as 64 hex characters.

        Create it lazily under the work lock. HTTP authentication credentials and issued lease tokens are not stored.
        """
        table = self.database.tables.work_signing_key
        with self.database.write(WORK_SEQUENCE) as (connection, _counter):
            existing = connection.execute(select(table.c.secret).where(table.c.id == 1)).scalar_one_or_none()
            if existing is not None:
                return str(existing)
            secret = secrets.token_hex(32)
            connection.execute(insert(table).values(id=1, secret=secret))
            return secret

    @queue_operation
    def request_transaction(
        self,
        principal: str,
        method: str,
        path: str,
        key: str,
        fingerprint: str,
        operation: Callable[[SQLWorkQueue], dict[str, JsonValue]],
        *,
        now: float | None = None,
        retention_seconds: float = 604800,
    ) -> tuple[dict[str, JsonValue], bool]:
        """Commit an operation and its token-free JSON reply together, or replay a retained reply.

        The database identifies the deployment. The key scope is principal, uppercase HTTP method and canonical
        path; the caller authorizes every request before this call. ``fingerprint`` is the normalized request's
        lowercase SHA-256 hex digest. A different fingerprint raises WorkRequestConflictError before execution.
        ``operation`` receives a transaction-bound queue. Exceptions leave neither its effects nor a receipt.
        A true second result means replay; mutation preconditions are not rechecked by replay.
        Receipts expire after positive finite ``retention_seconds``; prune at most 100 expired receipts per call.
        The caller derives claim tokens after this method returns, including on replay.
        """
        for value, name in ((principal, "principal"), (method, "method"), (path, "path"), (key, "key")):
            require_text(value, name)
        if method != method.upper() or not path.startswith("/"):
            raise ValueError("request scope requires an uppercase method and an absolute canonical path")
        if len(fingerprint) != 64 or any(character not in "0123456789abcdef" for character in fingerprint):
            raise ValueError("fingerprint must be a lowercase SHA-256 hex digest")
        if not is_finite_time(retention_seconds) or retention_seconds <= 0:
            raise ValueError("retention_seconds must be positive and finite")
        moment = clock(now)
        expires_at = moment + retention_seconds
        if not math.isfinite(expires_at):
            raise ValueError("request expiry must be finite")
        request_id = hashlib.sha256(canonical_json([principal, method, path, key]).encode()).hexdigest()
        table = self.database.tables.work_request
        with self.transaction() as bound, bound.database.connection(write=True) as connection:
            existing = connection.execute(select(table).where(table.c.request_id == request_id)).mappings().first()
            if existing is not None and existing["expires_at"] > moment:
                if existing["fingerprint"] != fingerprint:
                    raise WorkRequestConflictError("the idempotency key already names a different request")
                return cast(dict[str, JsonValue], json.loads(existing["reply_json"])), True
            cleanup_limit = 100
            if existing is not None:
                connection.execute(delete(table).where(table.c.request_id == request_id))
                cleanup_limit -= 1
            expired = (
                select(table.c.request_id)
                .where(table.c.expires_at <= moment)
                .order_by(table.c.expires_at)
                .limit(cleanup_limit)
            )
            connection.execute(delete(table).where(table.c.request_id.in_(expired)))
            reply = operation(bound)
            if not isinstance(reply, dict):
                raise TypeError("a request receipt must be a JSON object")
            pending: list[JsonValue] = [reply]
            while pending:
                receipt_value = pending.pop()
                if isinstance(receipt_value, dict):
                    for name, child in receipt_value.items():
                        if (
                            name in {"lease", "claim", "owner_claim", "control_claim"}
                            and isinstance(child, dict)
                            and "token" in child
                        ):
                            raise ValueError("request receipts must not contain lease tokens")
                        if name not in {"payload", "message", "result", "progress", "metadata"}:
                            pending.append(child)
                elif isinstance(receipt_value, list):
                    pending.extend(receipt_value)
            reply_json = json.dumps(reply, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            connection.execute(
                insert(table).values(
                    request_id=request_id,
                    fingerprint=fingerprint,
                    reply_json=reply_json,
                    expires_at=expires_at,
                )
            )
            return cast(dict[str, JsonValue], json.loads(reply_json)), False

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

    @queue_operation
    def append(self, work: NewWork, *, now: float | None = None) -> WorkItem:
        moment = clock(now)
        payload = canonical_json(dict(work.payload))
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            existing = self.row(connection, work.queue, work.id)
            if existing is not None:
                if canonical_json(dict(existing.payload)) != payload:
                    raise WorkConflictError(f"{work.queue}/{work.id} exists with a different payload")
                return existing
            return self.append_item(connection, work, counter.next(), moment)

    @queue_operation
    def append_many(self, works: Sequence[NewWork], *, now: float | None = None) -> tuple[WorkItem, ...]:
        if not works:
            return ()
        moment = clock(now)
        encoded = [canonical_json(dict(work.payload)) for work in works]
        results: list[WorkItem] = []
        seen: dict[tuple[str, str], tuple[str, WorkItem]] = {}
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            for work, payload in zip(works, encoded, strict=True):
                key = (work.queue, work.id)
                if key in seen:
                    prior_payload, prior_item = seen[key]
                    if prior_payload != payload:
                        raise WorkConflictError(f"{work.queue}/{work.id} exists with a different payload")
                    results.append(prior_item)
                    continue
                existing = self.row(connection, work.queue, work.id)
                if existing is not None:
                    if canonical_json(dict(existing.payload)) != payload:
                        raise WorkConflictError(f"{work.queue}/{work.id} exists with a different payload")
                    seen[key] = (payload, existing)
                    results.append(existing)
                    continue
                added = self.append_item(connection, work, counter.next(), moment)
                seen[key] = (payload, added)
                results.append(added)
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
        moment = clock(now)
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if kind == DATA_SYNC_KIND:
                owner = read_text(payload, "owner")
                if connection.dialect.name == "sqlite":
                    waiting = waiting.where(func.json_extract(self.table.c.payload_json, "$.owner") == owner)
                else:
                    waiting = waiting.where(
                        sqlalchemy.cast(self.table.c.payload_json, JSONB).contains({"owner": owner})
                    )
            found = connection.execute(waiting).mappings().first()
            if found is not None:
                queued = item_from_row(found)
                wanted = moment if available_at is None else available_at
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
    ) -> WorkItem | None:
        """Claim an eligible item, keeping earlier serial predecessors in the blocking query."""
        require_text(worker_id, "worker_id")
        if run_scope is not None:
            require_text(run_scope, "run_scope")
        if fair_group is not None and fair_group not in ("scenario", "id_prefix"):
            raise ValueError(f"unknown fair_group {fair_group!r}")
        if not kinds:
            return None
        moment = clock(now)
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
        conditions = [
            item.c.queue == queue,
            item.c.state == "queued",
            item.c.kind.in_(list(kinds)),
            item.c.available_at <= moment,
            not_(and_(item.c.serial_key.is_not(None), blocked)),
        ]
        if exclude_item_ids:
            conditions.append(item.c.item_id.not_in(sorted(exclude_item_ids)))
        base_query = select(item).where(*conditions)
        # Most looks find nothing: read first, so that an idle worker takes no write lock. The write runs the query
        # again, so an item that another worker took meanwhile is not taken twice.
        with self.database.read() as connection:
            dialect = connection.dialect.name
            if connection.execute(base_query.limit(1)).first() is None:
                return None
        order_sequence = func.coalesce(item.c.queue_sequence, item.c.created_sequence)
        if fair_group is None:
            query = base_query.order_by(order_sequence).limit(1)
        else:
            active = self.table.alias("active")
            if fair_group == "scenario":
                same_group = active.c.scenario == item.c.scenario
            else:
                same_group = self._group_key(active.c.item_id, dialect) == self._group_key(item.c.item_id, dialect)
            active_count = (
                select(func.count())
                .select_from(active)
                .where(active.c.queue == item.c.queue, active.c.state.in_(sorted(HELD_STATES)), same_group)
                .correlate(item)
                .scalar_subquery()
            )
            query = base_query.order_by(active_count, order_sequence).limit(1)
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True, of=item)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            found = connection.execute(query).mappings().first()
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
        moment = clock(now)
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
        moment = clock(now)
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
        moment = clock(now)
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
        moment = clock(now)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.held(connection, queue, item_id, worker_id, moment, claim=claim)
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
        moment = clock(now)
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
        moment = clock(now)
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
        moment = clock(now)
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            item = self.row(connection, queue, item_id, lock=True)
            if item is None or item.state != "failed":
                return item
            return self.write_item(
                connection,
                counter,
                item,
                time.time(),
                error=error,
                metadata_json=canonical_json({**item.metadata, **metadata}),
            )

    @queue_operation
    def cancel(self, queue: str, item_id: str, error: str) -> WorkItem | None:
        require_text(error, "error")
        moment = time.time()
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
            moment = time.time()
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
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            moment = time.time()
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


class SQLWorkLogs(WorkLogs):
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


class SQLWorkMaintenance(WorkMaintenance):
    """The sweeps over the items of one ``SQLWorkQueue``.

    Values: ``work_queue`` is the queue that holds this part; ``database`` and ``table`` are its database and its item
    table. Each numbered change holds the ``WORK_SEQUENCE`` counter row, as the changes of ``work_queue`` do.

    Purpose: ``SQLWorkQueue.maintenance``.
    """

    def __init__(self, work_queue: SQLWorkQueue) -> None:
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


__all__ = ["SQLWorkLogs", "SQLWorkMaintenance", "SQLWorkQueue"]

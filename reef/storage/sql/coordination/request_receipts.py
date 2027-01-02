"""Persist the signing key and commit each idempotent request with its token-free reply."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections.abc import Callable, Collection
from contextlib import suppress
from dataclasses import dataclass
from typing import cast

from sqlalchemy import Table, bindparam, delete, insert, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from reef.core.work.queue import is_finite_time
from reef.protocol.base import JsonValue, ReefError, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkConflictError, clock
from reef.storage.sql.coordination.database import CoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_rows import queue_operation
from reef.storage.sql.postgres_engine import NO_ANSWER

#: How many new requests of a process come from one look for expired receipts to the next, and how many receipts one
#: look deletes. No request waits for the deletion, so most do not pay for a look. A look deletes more receipts than the
#: requests since the last one wrote, so expired receipts do not pile up.
PRUNE_INTERVAL = 50
PRUNE_LIMIT = 200


class WorkRequestConflictError(WorkConflictError):
    """An idempotency key in one principal/method/path scope names another request fingerprint."""


@queue_operation
def signing_key(queue: SQLWorkQueue) -> str:
    """The deployment's persistent server-only HMAC key: 32 random bytes encoded as 64 hex characters.

    The first caller creates it, and each caller reads the one that is stored. HTTP authentication credentials and issued lease tokens are not stored.
    """
    table = queue.database.tables.work_signing_key
    with queue.database.connection(write=True) as connection:
        create = sqlite_insert if connection.dialect.name == "sqlite" else postgresql_insert
        connection.execute(create(table).values(id=1, secret=secrets.token_hex(32)).on_conflict_do_nothing())
        return str(connection.execute(select(table.c.secret).where(table.c.id == 1)).scalar_one())


def request_receipt_id(principal: str, method: str, path: str, key: str) -> str:
    """The deterministic SHA-256 primary key of an idempotency receipt in ``work_request``."""
    return hashlib.sha256(canonical_json([principal, method, path, key]).encode()).hexdigest()


def has_active_receipt(queue: SQLWorkQueue, request_id: str, *, now: float | None = None) -> bool:
    """Whether ``work_request`` holds an unexpired receipt for ``request_id``, checked without a counter."""
    moment = clock(now)
    table = queue.database.tables.work_request
    with queue.database.read() as connection:
        return (
            connection.execute(
                select(table.c.request_id)
                .where(table.c.request_id == request_id, table.c.expires_at > moment)
                .limit(1)
            ).first()
            is not None
        )


def prune_receipts(connection: Connection, table: Table, moment: float, *, locks_rows: bool) -> None:
    """Delete at most ``PRUNE_LIMIT`` receipts that expired by ``moment``, the oldest first."""
    expired = select(table.c.request_id).where(table.c.expires_at <= moment).order_by(table.c.expires_at)
    if locks_rows:
        # Requests of other queues clean up at the same time. To wait for their rows could deadlock.
        expired = expired.with_for_update(skip_locked=True)
    gone = connection.execute(expired.limit(PRUNE_LIMIT)).scalars().all()
    if gone:
        connection.execute(delete(table).where(table.c.request_id.in_(gone)))


@queue_operation
def request_transaction(
    queue: SQLWorkQueue,
    principal: str,
    method: str,
    path: str,
    key: str,
    fingerprint: str,
    operation: Callable[[SQLWorkQueue], dict[str, JsonValue]],
    *,
    queues: Collection[str],
    now: float | None = None,
    retention_seconds: float = 604800,
    unlocked: bool = False,
) -> tuple[dict[str, JsonValue], bool]:
    """Commit an operation and its token-free JSON reply together, or replay a retained reply.

    The database identifies the deployment. The key scope is principal, uppercase HTTP method and canonical
    path; the caller authorizes every request before this call. ``fingerprint`` is the normalized request's
    lowercase SHA-256 hex digest. A different fingerprint raises WorkRequestConflictError before execution.
    ``operation`` receives a queue bound to a transaction that can change ``queues``. Two requests of the same key scope
    name a common queue, so the second waits for the first and replays its reply. Exceptions leave neither its effects nor a receipt.
    A true second result means replay; mutation preconditions are not rechecked by replay.
    Receipts expire after positive finite ``retention_seconds``. The first new request of a process and each
    ``PRUNE_INTERVAL``-th one after it prune at most ``PRUNE_LIMIT`` expired receipts.
    The caller derives claim tokens after this method returns, including on replay.

    ``unlocked`` is for an operation that decides each change from what it reads of the changed item alone. On a database
    that ``commits_statements`` it first runs in ``SQLWorkQueue.unlocked_transaction``, and looks for no earlier receipt:
    one would refuse the new receipt, whose key is the primary key. After a refusal or any other failure, the
    operation runs again under the counters, which decides it. So ``operation`` can run several times.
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
    if not queues:
        raise ValueError("a request names at least one queue")
    receipt = Receipt(request_receipt_id(principal, method, path, key), fingerprint, expires_at)
    prunes = next(queue.database.receipts_written) % PRUNE_INTERVAL == 0
    if unlocked and queue.database.commits_statements and not prunes:
        with suppress(ReefError, ValueError, PermissionError, IntegrityError):
            with queue.unlocked_transaction() as bound, bound.database.connection(write=True) as connection:
                reply = operation(bound)
                receipt.store(connection, queue.database, reply)
            return reply, False
    try:
        return locked_request(queue, queues, receipt, operation, moment, prunes=prunes)
    except IntegrityError:
        # An unlocked request of the same key that changed nothing held no counter, and stored its receipt meanwhile.
        return locked_request(queue, queues, receipt, operation, moment, prunes=False)


@dataclass(frozen=True)
class Receipt:
    """What ``work_request`` keeps of one request beside its reply: the ID, the fingerprint and the expiry time."""

    request_id: str
    fingerprint: str
    expires_at: float

    def store(self, connection: Connection, database: CoordinationDatabase, reply: dict[str, JsonValue]) -> None:
        """Insert the receipt with ``reply`` at the end of its transaction. ``IntegrityError``, at the commit on
        PostgreSQL, when the request has one."""
        check_reply(reply)
        reply_json = json.dumps(reply, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        connection.execute(
            database.statements.get(("write receipt",), lambda: insert(database.tables.work_request).inline()),
            {
                "request_id": self.request_id,
                "fingerprint": self.fingerprint,
                "reply_json": reply_json,
                "expires_at": self.expires_at,
            },
            execution_options=NO_ANSWER,
        )


def check_reply(reply: dict[str, JsonValue]) -> None:
    """Refuse a reply that is no JSON object, or that holds a lease token."""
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


def locked_request(
    queue: SQLWorkQueue,
    queues: Collection[str],
    receipt: Receipt,
    operation: Callable[[SQLWorkQueue], dict[str, JsonValue]],
    moment: float,
    *,
    prunes: bool,
) -> tuple[dict[str, JsonValue], bool]:
    """``request_transaction`` under the counters of ``queues``."""
    database = queue.database
    table = database.tables.work_request
    with queue.transaction(*queues) as bound, bound.database.connection(write=True) as connection:
        read = database.statements.get(
            ("receipt",), lambda: select(table).where(table.c.request_id == bindparam("receipt_id"))
        )
        existing = connection.execute(read, {"receipt_id": receipt.request_id}).mappings().first()
        if existing is not None and existing["expires_at"] > moment:
            if existing["fingerprint"] != receipt.fingerprint:
                raise WorkRequestConflictError("the idempotency key already names a different request")
            return cast(dict[str, JsonValue], json.loads(existing["reply_json"])), True
        if existing is not None:
            connection.execute(delete(table).where(table.c.request_id == receipt.request_id))
        if prunes:
            prune_receipts(connection, table, moment, locks_rows=database.locks_rows)
        reply = operation(bound)
        receipt.store(connection, database, reply)
        return reply, False

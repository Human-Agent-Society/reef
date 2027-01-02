"""Persist the signing key and commit each idempotent request with its token-free reply."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections.abc import Callable, Collection
from typing import cast

from sqlalchemy import Table, bindparam, delete, insert, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection

from reef.core.work.queue import is_finite_time
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkConflictError, clock
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_rows import queue_operation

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
    request_id = request_receipt_id(principal, method, path, key)
    database = queue.database
    table = database.tables.work_request
    if not queues:
        raise ValueError("a request names at least one queue")
    with queue.transaction(*queues) as bound, bound.database.connection(write=True) as connection:
        read = database.statement(
            ("receipt",), lambda: select(table).where(table.c.request_id == bindparam("receipt_id"))
        )
        existing = connection.execute(read, {"receipt_id": request_id}).mappings().first()
        if existing is not None and existing["expires_at"] > moment:
            if existing["fingerprint"] != fingerprint:
                raise WorkRequestConflictError("the idempotency key already names a different request")
            return cast(dict[str, JsonValue], json.loads(existing["reply_json"])), True
        if existing is not None:
            connection.execute(delete(table).where(table.c.request_id == request_id))
        if next(database.receipts_written) % PRUNE_INTERVAL == 0:
            prune_receipts(connection, table, moment, locks_rows=database.locks_rows)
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
            database.statement(("write receipt",), lambda: insert(table)),
            {
                "request_id": request_id,
                "fingerprint": fingerprint,
                "reply_json": reply_json,
                "expires_at": expires_at,
            },
        )
        return reply, False

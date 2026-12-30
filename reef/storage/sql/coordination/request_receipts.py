"""Persist the signing key and commit each idempotent request with its token-free reply."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections.abc import Callable
from typing import cast

from sqlalchemy import delete, insert, select

from reef.core.work.queue import is_finite_time
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkConflictError, clock
from reef.storage.sql.coordination.database import WORK_SEQUENCE
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.coordination.work_queue_rows import queue_operation


class WorkRequestConflictError(WorkConflictError):
    """An idempotency key in one principal/method/path scope names another request fingerprint."""


@queue_operation
def signing_key(queue: SQLWorkQueue) -> str:
    """The deployment's persistent server-only HMAC key: 32 random bytes encoded as 64 hex characters.

    Create it lazily under the work lock. HTTP authentication credentials and issued lease tokens are not stored.
    """
    table = queue.database.tables.work_signing_key
    with queue.database.write(WORK_SEQUENCE) as (connection, _counter):
        existing = connection.execute(select(table.c.secret).where(table.c.id == 1)).scalar_one_or_none()
        if existing is not None:
            return str(existing)
        secret = secrets.token_hex(32)
        connection.execute(insert(table).values(id=1, secret=secret))
        return secret


def request_receipt_id(principal: str, method: str, path: str, key: str) -> str:
    """The deterministic SHA-256 primary key of an idempotency receipt in ``work_request``."""
    return hashlib.sha256(canonical_json([principal, method, path, key]).encode()).hexdigest()


def has_active_receipt(queue: SQLWorkQueue, request_id: str, *, now: float | None = None) -> bool:
    """Whether ``work_request`` holds an unexpired receipt for ``request_id``, checked without ``WORK_SEQUENCE``."""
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
    request_id = request_receipt_id(principal, method, path, key)
    table = queue.database.tables.work_request
    with queue.transaction() as bound, bound.database.connection(write=True) as connection:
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

"""Resource path checks, revision conflicts and private claims shared by Data clients and handlers."""

import hashlib
import hmac
import re

from reef.core.http.data import CLAIM_FIELDS, closed_fields, integer_value, object_value, task_incarnation
from reef.core.work.queue import HELD_STATES, WorkItem
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.storage.coordination.work_queue import WorkConflictError, WorkLeaseLostError


class RevisionConflictError(WorkConflictError):
    """The resource still exists, but a concurrent write changed its revision."""


def check_path_identifier(value: str, name: str) -> None:
    """Reject identifiers whose dot segments a URL parser or reverse proxy can normalize."""
    require_text(value, name)
    if any(segment in (".", "..") for segment in value.replace("\\", "/").split("/")):
        raise ValueError(f"{name} must not contain dot path segments")


def claim_token(item: WorkItem, secret: str, attempt: int, worker_id: str) -> str:
    """HMAC with a principal-specific server key over the immutable allocation/attempt identity.

    ``secret`` must be server-only key material, never the caller's bearer token.
    The authenticated server derives it separately for each principal.
    """
    require_text(secret, "claim secret")
    message = canonical_json(["reef-task-claim-v1", item.queue, item.id, item.created_sequence, attempt, worker_id])
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def claim_for(item: WorkItem, secret: str) -> dict[str, JsonValue]:
    """Mint a claim only for a held item returned by the claim operation."""
    if item.state not in HELD_STATES or item.worker_id is None or item.attempt_count < 1:
        raise WorkLeaseLostError("cannot issue a claim for work without an assigned attempt")
    return {
        "token": claim_token(item, secret, item.attempt_count, item.worker_id),
        "incarnation": task_incarnation(item),
        "attempt": item.attempt_count,
        "worker_id": item.worker_id,
    }


def verify_log_claim(item: WorkItem, claim: object, secret: str) -> tuple[str, int]:
    """Authenticate this principal's recorded attempt for diagnostics, even after its lease ends.

    An attempt can be historical, but it must belong to this same allocation and
    must not exceed the queue's current attempt count. No worker secret is read
    from metadata or returned by a read operation.
    """
    try:
        value = object_value(claim, "claim")
        closed_fields(value, set(CLAIM_FIELDS))
        worker = require_text(value["worker_id"], "claim.worker_id")
        attempt = integer_value(value["attempt"], "claim.attempt", minimum=1)
        token = require_text(value["token"], "claim.token")
        valid = (
            value["incarnation"] == task_incarnation(item)
            and attempt <= item.attempt_count
            and re.fullmatch(r"[0-9a-f]{64}", token) is not None
            and hmac.compare_digest(token, claim_token(item, secret, attempt, worker))
        )
    except (ValueError, TypeError, RecursionError) as exc:
        raise WorkLeaseLostError("invalid task claim") from exc
    if not valid:
        raise WorkLeaseLostError("task claim does not authenticate this attempt")
    return worker, attempt


def verify_claim(item: WorkItem, claim: object, secret: str) -> None:
    """Authenticate the current held attempt; the store still checks lease expiry atomically."""
    worker, attempt = verify_log_claim(item, claim, secret)
    if item.state not in HELD_STATES or worker != item.worker_id or attempt != item.attempt_count:
        raise WorkLeaseLostError("task claim no longer owns the current attempt")


__all__ = [
    "RevisionConflictError",
    "check_path_identifier",
    "claim_for",
    "claim_token",
    "verify_claim",
    "verify_log_claim",
]

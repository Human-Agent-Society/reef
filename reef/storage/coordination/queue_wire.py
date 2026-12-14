"""Explicit JSON codecs for the internal REST work queue.

``task`` follows the readable v1 task projection. Its sibling ``reef`` preserves
queue fields that the projection does not carry: ordering sequences, progress,
original numeric times and the original error string. Neither contains a lease
credential. Only the claim operation makes a credential with ``claim_for``.

The remote queue uses the complete envelope to restore a ``WorkItem`` exactly.
Claim checks authenticate an attempt; the store must still check its current
lease and revision inside the mutation transaction.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Literal, cast

from reef.core.values import JsonValue, canonical_json, require_text
from reef.storage.coordination.work_queue import (
    HELD_STATES,
    WORK_STATES,
    WorkItem,
    WorkLeaseLostError,
    WorkLogLine,
    WorkState,
)

UTC_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z")
TIME_FIELDS = ("available_at", "created_at", "started_at", "ended_at", "lease_expires_at")


def json_value(value: object, name: str) -> JsonValue:
    """Copy a finite JSON value with string object keys; reject other Python values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain only finite JSON numbers")
        return value
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{name} must have string object keys")
            result[key] = json_value(child, name)
        return result
    if isinstance(value, list):
        return [json_value(child, name) for child in value]
    raise ValueError(f"{name} must be a JSON value")


def object_value(value: object, name: str) -> dict[str, JsonValue]:
    """Copy a finite JSON object or raise ``ValueError`` naming the field."""
    try:
        copied = json_value(value, name)
    except RecursionError as exc:
        raise ValueError(f"{name} nests too deeply") from exc
    if not isinstance(copied, dict):
        raise ValueError(f"{name} must be a JSON object")
    return copied


def text_value(value: object, name: str) -> str:
    """Return a nonempty string without surrounding spaces."""
    return require_text(value, name)


def integer_value(value: object, name: str, *, minimum: int = 0) -> int:
    """Return an integer at least ``minimum``; booleans are not integers."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}")
    return value


def number_value(value: object, name: str) -> float:
    """Return a finite numeric value as seconds or another caller-defined quantity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def utc_time(value: float) -> str:
    """Format finite Unix seconds as a UTC RFC 3339 timestamp with microseconds."""
    seconds = number_value(value, "timestamp")
    try:
        return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("timestamp is outside the RFC 3339 calendar range") from exc


def parse_time(value: object, name: str) -> float:
    """Read UTC RFC 3339 with ``Z`` and at most six fractional digits; reject offsets and naive times."""
    if not isinstance(value, str) or UTC_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a UTC RFC 3339 timestamp ending in Z")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError(f"{name} must be a valid UTC timestamp") from exc


def optional_time(value: object, name: str) -> float | None:
    """Read a nullable UTC RFC 3339 timestamp."""
    return None if value is None else parse_time(value, name)


def closed_fields(value: Mapping[str, object], required: set[str], optional: set[str] | None = None) -> None:
    """Reject a JSON object's missing or unknown field names without including its values."""
    missing = required - value.keys()
    unknown = value.keys() - required - (optional or set())
    if missing or unknown:
        raise ValueError(f"invalid object fields: missing={sorted(missing)}, unknown={sorted(unknown)}")


def task_incarnation(item: WorkItem) -> str:
    """Stable UUID for one queue ID allocation; a new creation sequence changes it."""
    identity = canonical_json(["reef-work-v1", item.queue, item.id, item.created_sequence])
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def task_response(item: WorkItem, *, max_attempts: int = 3) -> dict[str, JsonValue]:
    """Return the token-free v1 task and a versioned, lossless Reef queue extension.

    Legacy items can lack their first-take time. Their readable projection uses
    creation time, while the extension preserves the original null. Float times
    in the extension retain precision beyond RFC 3339's displayed microseconds.
    """
    integer_value(max_attempts, "max_attempts", minimum=1)
    charged = item.attempt_count - item.stopped_attempt_count
    error: JsonValue = None
    if item.error is not None:
        error = {"code": "work_failed", "message": item.error or "Work failed", "retryable": item.state == "queued"}
    started = item.started_at
    if started is None and item.attempt_count:
        started = item.created_at
    terminal: JsonValue = None
    if item.state == "failed":
        terminal = "attempts_exhausted" if charged >= max_attempts else "permanent_error"
    task: dict[str, JsonValue] = {
        "queue": item.queue,
        "task_id": item.id,
        "incarnation": task_incarnation(item),
        "scenario": item.scenario,
        "message": {"kind": item.kind, "payload": object_value(item.payload, "payload")},
        "state": item.state,
        "revision": item.changed_sequence,
        "serial_key": item.serial_key,
        "available_at": utc_time(item.available_at),
        "deadline_at": None,
        "created_at": utc_time(item.created_at),
        "started_at": None if started is None else utc_time(started),
        "ended_at": None if item.ended_at is None else utc_time(item.ended_at),
        "attempt": item.attempt_count,
        "worker_id": item.worker_id,
        "lease_expires_at": None if item.lease_expires_at is None else utc_time(item.lease_expires_at),
        "run_scope": item.run_scope,
        "failure_budget": {"max_attempts": max_attempts, "charged_attempts": charged},
        "release_count": item.stopped_attempt_count,
        "deferral_count": item.deferred_attempt_count,
        "terminal_reason": terminal,
        "error": error,
        "result": None if item.result is None else {"kind": item.kind, "result": object_value(item.result, "result")},
        "metadata": object_value(item.metadata, "metadata"),
        "progress_count": len(item.progress),
        "submission_mode": item.submission_mode,
    }
    extension: dict[str, JsonValue] = {
        "version": 1,
        "created_sequence": item.created_sequence,
        "changed_sequence": item.changed_sequence,
        "stopped_attempt_count": item.stopped_attempt_count,
        "progress": [object_value(entry, "progress") for entry in item.progress],
        "times": {
            "available_at": item.available_at,
            "created_at": item.created_at,
            "started_at": item.started_at,
            "ended_at": item.ended_at,
            "lease_expires_at": item.lease_expires_at,
        },
        "error": item.error,
    }
    return {"task": task, "reef": extension}


def work_item(value: object) -> WorkItem:
    """Restore one token-free task envelope, rejecting inconsistent v1 and Reef fields."""
    response = object_value(value, "task response")
    closed_fields(response, {"task", "reef"}, {"lease"})
    task = object_value(response["task"], "task")
    extension = object_value(response["reef"], "reef")
    closed_fields(
        extension,
        {"version", "created_sequence", "changed_sequence", "stopped_attempt_count", "progress", "times", "error"},
    )
    if integer_value(extension["version"], "reef.version") != 1:
        raise ValueError("unsupported Reef task extension version")
    times = object_value(extension["times"], "reef.times")
    closed_fields(times, set(TIME_FIELDS))
    message = object_value(task.get("message"), "task.message")
    closed_fields(message, {"kind", "payload"})
    budget = object_value(task.get("failure_budget"), "task.failure_budget")
    closed_fields(budget, {"max_attempts", "charged_attempts"})
    maximum = integer_value(budget["max_attempts"], "max_attempts", minimum=1)
    integer_value(budget["charged_attempts"], "charged_attempts")
    for name in ("revision", "attempt", "progress_count", "release_count", "deferral_count"):
        integer_value(task.get(name), name, minimum=1 if name == "revision" else 0)
    state = text_value(task.get("state"), "state")
    if state not in WORK_STATES:
        raise ValueError("unknown task state")
    mode = text_value(task.get("submission_mode"), "submission_mode")
    if mode not in ("append", "coalesce"):
        raise ValueError("unknown submission_mode")
    raw_progress = extension["progress"]
    if not isinstance(raw_progress, list):
        raise ValueError("reef.progress must be an array")
    result = None
    if task.get("result") is not None:
        wrapped = object_value(task["result"], "task.result")
        closed_fields(wrapped, {"kind", "result"})
        if wrapped["kind"] != message["kind"]:
            raise ValueError("result kind does not match task kind")
        result = object_value(wrapped["result"], "result")
    error = extension["error"]
    if error is not None and not isinstance(error, str):
        raise ValueError("reef.error must be a string or null")
    serial_key = task.get("serial_key")
    worker_id = task.get("worker_id")
    item = WorkItem(
        queue=text_value(task.get("queue"), "queue"),
        id=text_value(task.get("task_id"), "task_id"),
        scenario=text_value(task.get("scenario"), "scenario"),
        kind=text_value(message["kind"], "kind"),
        payload=object_value(message["payload"], "payload"),
        state=cast(WorkState, state),
        serial_key=None if serial_key is None else text_value(serial_key, "serial_key"),
        available_at=number_value(times["available_at"], "available_at"),
        created_at=number_value(times["created_at"], "created_at"),
        started_at=None if times["started_at"] is None else number_value(times["started_at"], "started_at"),
        ended_at=None if times["ended_at"] is None else number_value(times["ended_at"], "ended_at"),
        attempt_count=integer_value(task.get("attempt"), "attempt"),
        stopped_attempt_count=integer_value(extension["stopped_attempt_count"], "stopped_attempt_count"),
        worker_id=None if worker_id is None else text_value(worker_id, "worker_id"),
        lease_expires_at=(
            None if times["lease_expires_at"] is None else number_value(times["lease_expires_at"], "lease_expires_at")
        ),
        progress=tuple(object_value(entry, "progress entry") for entry in raw_progress),
        result=result,
        error=error,
        metadata=object_value(task.get("metadata"), "metadata"),
        created_sequence=integer_value(extension["created_sequence"], "created_sequence", minimum=1),
        changed_sequence=integer_value(extension["changed_sequence"], "changed_sequence", minimum=1),
        submission_mode=cast(Literal["append", "coalesce"], mode),
    )
    expected = task_response(item, max_attempts=maximum)["task"]
    if canonical_json(expected) != canonical_json(task):
        raise ValueError("task projection does not match the Reef queue extension")
    return item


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
        closed_fields(value, {"token", "incarnation", "attempt", "worker_id"})
        worker = text_value(value["worker_id"], "claim.worker_id")
        attempt = integer_value(value["attempt"], "claim.attempt", minimum=1)
        token = text_value(value["token"], "claim.token")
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


def log_line(line: WorkLogLine) -> dict[str, JsonValue]:
    """Return the v1 log line; its time uses the same UTC format as task times."""
    return {
        "number": line.number,
        "at": utc_time(line.at),
        "level": line.level,
        "logger": line.logger,
        "message": line.message,
    }


def parse_log_line(value: object) -> WorkLogLine:
    """Read one closed v1 log object, with finite UTC time and a bounded message."""
    entry = object_value(value, "log line")
    closed_fields(entry, {"number", "at", "level", "logger", "message"})
    message = entry["message"]
    if not isinstance(message, str):
        raise ValueError("log message must be a string")
    return WorkLogLine(
        number=integer_value(entry["number"], "log number"),
        at=parse_time(entry["at"], "log time"),
        level=text_value(entry["level"], "log level"),
        logger=text_value(entry["logger"], "log logger"),
        message=message,
    )

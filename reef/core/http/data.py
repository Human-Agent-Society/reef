"""Readable resource JSON for the internal Data Service API.

Each response names its resource ID and typed input directly, such as ``job_id``
and ``job``. Numeric timestamps are exact finite Unix seconds; nullable legacy
values remain null. Progress, metadata and ordering sequences are ordinary
resource fields, so a remote queue can restore its ``WorkItem`` without loss.

Only assignment responses add ``lease`` credentials. Their ``expires_at`` is a
UTC RFC 3339 display timestamp; the resource's numeric ``lease_expires_at`` keeps
its exact precision. Data authenticates attempts. The store
checks its current lease and revision inside the mutation transaction.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Literal, cast

from reef.core.http.resources import RESOURCES
from reef.core.work.queue import WORK_STATES, WorkItem, WorkLogLine, WorkState
from reef.protocol.base import JsonValue, canonical_json, require_text

UTC_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z")
TIME_FIELDS = ("available_at", "created_at", "started_at", "ended_at", "lease_expires_at")


CLAIM_FIELDS = ("incarnation", "attempt", "worker_id", "token")
BUDGET_FIELDS = ("max_attempts", "charged_attempts")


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
        return datetime.fromisoformat(value).timestamp()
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


def own_object(value: JsonValue, name: str) -> dict[str, JsonValue]:
    """``value``, a part of a value that ``object_value`` copied, when it is a JSON object; else raise ``ValueError``
    naming the field, as ``object_value`` does."""
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def task_incarnation(item: WorkItem) -> str:
    """Stable UUID for one queue ID allocation; a new creation sequence changes it."""
    identity = canonical_json(["reef-work-v1", item.queue, item.id, item.created_sequence])
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def task_response(item: WorkItem, *, max_attempts: int = 3) -> dict[str, JsonValue]:
    """Return one token-free business resource, preserving the queue value exactly.

    The registry supplies its unique ID field, input field and public operation.
    Times are finite Unix seconds, including precision beyond microseconds. Error
    text, nullable legacy times, progress and metadata retain their original values.
    """
    integer_value(max_attempts, "max_attempts", minimum=1)
    if item.queue not in RESOURCES:
        raise ValueError("unknown queue resource")
    return resource_fields(
        item,
        max_attempts,
        object_value(item.payload, RESOURCES[item.queue].input_field),
        None if item.result is None else object_value(item.result, "result"),
        object_value(item.metadata, "metadata"),
        [object_value(entry, "progress") for entry in item.progress],
    )


def resource_fields(
    item: WorkItem,
    max_attempts: int,
    payload: JsonValue,
    result: JsonValue,
    metadata: JsonValue,
    progress: JsonValue,
) -> dict[str, JsonValue]:
    """The resource of ``item`` (``task_response``) with ``payload``, ``result``, ``metadata`` and ``progress`` in
    the fields that carry those four values of the item as they are. Each other field is derived from the item.
    ``work_item`` passes None for the four to compare only the derived fields."""
    integer_value(max_attempts, "max_attempts", minimum=1)
    if item.queue not in RESOURCES:
        raise ValueError("unknown queue resource")
    resource = RESOURCES[item.queue]
    charged = item.attempt_count - item.stopped_attempt_count
    terminal: JsonValue = None
    if item.cancelled:
        terminal = "cancelled"
    elif item.state == "failed":
        terminal = "attempts_exhausted" if charged >= max_attempts else "permanent_error"
    return {
        resource.id_field: item.id,
        "status": item.state,
        "scenario": item.scenario,
        resource.input_field: payload,
        "operation": resource.operation(item.kind),
        "incarnation": task_incarnation(item),
        "revision": item.changed_sequence,
        "ordering_key": item.serial_key,
        "available_at": number_value(item.available_at, "available_at"),
        "created_at": number_value(item.created_at, "created_at"),
        "started_at": None if item.started_at is None else number_value(item.started_at, "started_at"),
        "ended_at": None if item.ended_at is None else number_value(item.ended_at, "ended_at"),
        "attempt": item.attempt_count,
        "worker_id": item.worker_id,
        "lease_expires_at": (
            None if item.lease_expires_at is None else number_value(item.lease_expires_at, "lease_expires_at")
        ),
        "run_scope": item.run_scope,
        "failure_budget": {"max_attempts": max_attempts, "charged_attempts": charged},
        "release_count": item.stopped_attempt_count,
        "deferral_count": item.deferred_attempt_count,
        "terminal_reason": terminal,
        "error": item.error,
        "result": result,
        "metadata": metadata,
        "progress": progress,
        "progress_count": len(item.progress),
        "submission_mode": item.submission_mode,
        "created_sequence": item.created_sequence,
        "changed_sequence": item.changed_sequence,
    }


def work_item(value: object) -> WorkItem:
    """Restore one resource by its unique registered ID field and verify its derived fields.

    Optional assignment credentials are not part of the stored value. ``verify_claim``
    authenticates them separately; decoding a resource never grants mutation authority.
    """
    response = object_value(value, "resource response")
    matches = [(name, resource) for name, resource in RESOURCES.items() if resource.id_field in response]
    if len(matches) != 1:
        raise ValueError("a response must have exactly one registered resource ID field")
    name, resource = matches[0]
    closed_fields(
        response,
        {
            resource.id_field,
            resource.input_field,
            "status",
            "scenario",
            "operation",
            "incarnation",
            "revision",
            "ordering_key",
            *TIME_FIELDS,
            "attempt",
            "worker_id",
            "run_scope",
            "failure_budget",
            "release_count",
            "deferral_count",
            "terminal_reason",
            "error",
            "result",
            "metadata",
            "progress",
            "progress_count",
            "submission_mode",
            "created_sequence",
            "changed_sequence",
        },
        {"lease"},
    )
    budget = object_value(response["failure_budget"], "failure_budget")
    closed_fields(budget, set(BUDGET_FIELDS))
    maximum = integer_value(budget["max_attempts"], "max_attempts", minimum=1)
    integer_value(budget["charged_attempts"], "charged_attempts")
    for field in ("revision", "attempt", "progress_count", "release_count", "deferral_count"):
        integer_value(response[field], field, minimum=1 if field == "revision" else 0)
    status = require_text(response["status"], "status")
    if status not in WORK_STATES:
        raise ValueError("unknown resource status")
    mode = require_text(response["submission_mode"], "submission_mode")
    if mode not in ("append", "coalesce"):
        raise ValueError("unknown submission_mode")
    raw_progress = response["progress"]
    if not isinstance(raw_progress, list):
        raise ValueError("progress must be an array")
    # ``response`` is a copy that only this call holds, so the item takes its objects as they are.
    result = None if response["result"] is None else own_object(response["result"], "result")
    error = response["error"]
    if error is not None and not isinstance(error, str):
        raise ValueError("error must be a string or null")
    serial_key = response["ordering_key"]
    worker_id = response["worker_id"]
    item = WorkItem(
        queue=name,
        id=require_text(response[resource.id_field], resource.id_field),
        scenario=require_text(response["scenario"], "scenario"),
        kind=resource.kind(require_text(response["operation"], "operation")),
        payload=own_object(response[resource.input_field], resource.input_field),
        state=cast(WorkState, status),
        serial_key=None if serial_key is None else require_text(serial_key, "ordering_key"),
        available_at=number_value(response["available_at"], "available_at"),
        created_at=number_value(response["created_at"], "created_at"),
        started_at=None if response["started_at"] is None else number_value(response["started_at"], "started_at"),
        ended_at=None if response["ended_at"] is None else number_value(response["ended_at"], "ended_at"),
        attempt_count=integer_value(response["attempt"], "attempt"),
        stopped_attempt_count=integer_value(response["release_count"], "release_count"),
        worker_id=None if worker_id is None else require_text(worker_id, "worker_id"),
        lease_expires_at=(
            None
            if response["lease_expires_at"] is None
            else number_value(response["lease_expires_at"], "lease_expires_at")
        ),
        progress=tuple(own_object(entry, "progress entry") for entry in raw_progress),
        result=result,
        error=error,
        metadata=own_object(response["metadata"], "metadata"),
        created_sequence=integer_value(response["created_sequence"], "created_sequence", minimum=1),
        changed_sequence=integer_value(response["changed_sequence"], "changed_sequence", minimum=1),
        cancelled=response["terminal_reason"] == "cancelled",
        submission_mode=cast(Literal["append", "coalesce"], mode),
    )
    # The item holds the input, the result, the metadata and the progress of the response themselves, so a resource
    # made of the item has them as the response does. Only the fields derived from the item can differ.
    expected = resource_fields(item, maximum, None, None, None, None)
    carried = (resource.input_field, "result", "metadata", "progress")
    projection = {field: None if field in carried else child for field, child in response.items() if field != "lease"}
    for field in TIME_FIELDS:
        if projection[field] is not None:
            projection[field] = number_value(projection[field], field)
    if canonical_json(expected) != canonical_json(projection):
        raise ValueError("resource projection is inconsistent with its stored fields")
    return item


def log_line(line: WorkLogLine) -> dict[str, JsonValue]:
    """Return a log line with UTC time, preserving its logger name exactly."""
    if not isinstance(line.logger, str):
        raise ValueError("log logger must be a string")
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
    logger = entry["logger"]
    if not isinstance(logger, str):
        raise ValueError("log logger must be a string")
    return WorkLogLine(
        number=integer_value(entry["number"], "log number"),
        at=parse_time(entry["at"], "log time"),
        level=require_text(entry["level"], "log level"),
        logger=logger,
        message=message,
    )


def response_schemas() -> dict[str, dict[str, object]]:
    """Generate the common OpenAPI components for task status, budgets and assignment credentials."""
    claim: dict[str, object] = {
        "incarnation": {"type": "string", "format": "uuid"},
        "attempt": {"type": "integer", "minimum": 1},
        "worker_id": {"$ref": "#/components/schemas/Identifier"},
        "token": {"type": "string", "minLength": 1},
    }
    return {
        "Status": {"type": "string", "enum": list(WORK_STATES)},
        "Claim": {
            "type": "object",
            "properties": claim,
            "required": list(CLAIM_FIELDS),
            "additionalProperties": False,
        },
        "AssignmentLease": {
            "type": "object",
            "properties": {**claim, "expires_at": {"$ref": "#/components/schemas/UtcTime"}},
            "required": [*CLAIM_FIELDS, "expires_at"],
            "additionalProperties": False,
        },
        "FailureBudget": {
            "type": "object",
            "properties": {
                "max_attempts": {"type": "integer", "minimum": 1},
                "charged_attempts": {"type": "integer", "minimum": 0},
            },
            "required": list(BUDGET_FIELDS),
            "additionalProperties": False,
        },
    }

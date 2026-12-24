"""Strict Data REST decoding of record receipts for both read and write requests."""

from collections.abc import Mapping
from typing import Any

from reef.core.http.data import closed_fields, number_value, object_value
from reef.core.http.wire import ReportPayload, parse_request_headers, with_request_tags
from reef.core.messages import read_optional_text, read_text, read_texts
from reef.protocol.base import require_text
from reef.protocol.records import AgentRecord, RequestType


def record_from_json(value: object) -> AgentRecord:
    """Parse a complete record with finite JSON, a finite Unix timestamp, and explicit receipt references."""
    fields = object_value(value, "record")
    closed_fields(
        fields,
        {"agent_record_id", "scenario", "request_type", "payload", "created_at", "references", "artifact_id"},
    )
    return AgentRecord(
        agent_record_id=read_text(fields, "agent_record_id"),
        scenario=require_text(fields["scenario"], "scenario"),
        request_type=RequestType(require_text(fields["request_type"], "request_type")),
        payload=object_value(fields["payload"], "payload"),
        created_at=number_value(fields["created_at"], "created_at"),
        references=read_texts(fields, "references"),
        artifact_id=read_optional_text(fields, "artifact_id"),
    )


#: The most a record import takes in one request. A one-million-token trajectory is about 5 MB of JSON, so one
#: imported record or batch can hold it.
MAX_RECORD_IMPORT_BYTES = 10 * 1024 * 1024


#: Client-supplied training request IDs cannot use the namespace of calls from control.
RECIPE_CALL_PREFIX = "recipe:"
TRAINING_PREFIX = "training:"
#: The IDs of the training requests that the rounds of a recipe run file start with it.
ROUND_REQUEST_PREFIX = f"{RECIPE_CALL_PREFIX}round:"
#: The source URI of each artifact that a round imported starts with it. No built-in reader of import
#: sources takes the scheme, so a client cannot import from such a URI.
ROUND_SOURCE_PREFIX = "recipe-round:"


def reserved_request_id(request_id: str) -> bool:
    """Reserve both legacy local keys and the scenario-qualified keys of recipe training requests."""
    return request_id.startswith(RECIPE_CALL_PREFIX) or (
        request_id.startswith(TRAINING_PREFIX) and f":{RECIPE_CALL_PREFIX}" in request_id
    )


def normalize_request_payload(
    request_type: RequestType,
    payload: Mapping[str, Any],
) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """Normalize a typed Reef payload; a native provider body passes through."""
    if request_type is not RequestType.REPORT:
        return dict(payload), ()
    report = ReportPayload.from_dict(payload)
    return report.to_dict(), report.references


def import_record(headers: Mapping[str, str], body: Mapping[str, object]) -> AgentRecord:
    """Decode one public record import, preserving the supplied receipt and inference tags."""
    if body.keys() - {"agent_record_id", "request_type", "payload"}:
        raise ValueError("record fields must be agent_record_id, request_type and payload")
    record_id = body.get("agent_record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("agent_record_id must be a non-empty string")
    request_type = body.get("request_type")
    if not isinstance(request_type, str) or request_type not in ("inference", "report"):
        raise ValueError("import request_type must be 'inference' or 'report'")
    payload = body.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("record payload must be an object")
    parsed = parse_request_headers(headers, RequestType(request_type))
    normalized, references = normalize_request_payload(parsed.request_type, payload)
    return AgentRecord.create(
        scenario=parsed.scenario,
        request_type=parsed.request_type,
        payload=with_request_tags(normalized, parsed),
        agent_record_id=record_id,
        references=references,
        artifact_id=normalized.get("artifact_id"),
    )


def record_receipt(item: AgentRecord) -> dict[str, str]:
    """Return the public receipt shared by imported records, batches and reports."""
    return {
        "agent_record_id": item.agent_record_id,
        "scenario": item.scenario,
        "request_type": item.request_type.value,
    }


def request_identifier(payload: dict[str, object], *, training: bool = False) -> str | None:
    """Remove an optional retry ID, and reject the reserved training IDs and ``isolated``, which no request takes."""
    if training and "isolated" in payload:
        raise ValueError("a training request takes no isolated")
    if "agent_record_id" not in payload:
        return None
    request_id = payload.pop("agent_record_id")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("agent_record_id must be a non-empty string")
    if training and reserved_request_id(request_id):
        raise ValueError("agent_record_id uses a reserved recipe: training request ID")
    return request_id

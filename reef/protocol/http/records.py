"""Strict Data REST decoding of record receipts for both read and write requests."""

from reef.protocol.http.data import closed_fields, number_value, object_value, text_value
from reef.protocol.message import read_optional_text, read_text, read_texts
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
        scenario=text_value(fields["scenario"], "scenario"),
        request_type=RequestType(text_value(fields["request_type"], "request_type")),
        payload=object_value(fields["payload"], "payload"),
        created_at=number_value(fields["created_at"], "created_at"),
        references=read_texts(fields, "references"),
        artifact_id=read_optional_text(fields, "artifact_id"),
    )

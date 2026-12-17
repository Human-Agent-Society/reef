"""Compatibility imports for the values defined in reef.protocol.records."""

from dataclasses import dataclass

from reef.protocol.records import (
    ROLLOUT_HEADER,
    SCENARIO_HEADER,
    AgentRecord,
    RequestType,
    decode_record_artifact_id,
    parse_references,
    stored_record_artifact_id,
)


@dataclass(frozen=True)
class RecordLoss:
    """Durable capacity-eviction totals for one scenario's stored records or record items."""

    record_count: int = 0
    body_bytes: int = 0
    first_sequence: int = 0
    last_sequence: int = 0


__all__ = [
    "ROLLOUT_HEADER",
    "SCENARIO_HEADER",
    "AgentRecord",
    "RecordLoss",
    "RequestType",
    "decode_record_artifact_id",
    "parse_references",
    "stored_record_artifact_id",
]

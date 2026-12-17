"""Stored record compatibility, artifact identity and retention totals."""

from collections.abc import Mapping
from dataclasses import dataclass

from reef.core.http.wire import ROLLOUT_HEADER, SCENARIO_HEADER
from reef.protocol.records import AgentRecord, RequestType, parse_references


@dataclass(frozen=True)
class RecordLoss:
    """Durable capacity-eviction totals for one scenario's stored records or record items."""

    record_count: int = 0
    body_bytes: int = 0
    first_sequence: int = 0
    last_sequence: int = 0


def decode_record_artifact_id(value: object, payload: Mapping[str, object]) -> str | None:
    """Read a record's artifact ID: ``value``, or the ``artifact_id`` of ``payload`` when ``value`` is None."""
    identity = payload.get("artifact_id") if value is None else value
    if identity is not None and (not isinstance(identity, str) or not identity):
        raise ValueError("a record artifact_id must be a nonempty string or null")
    return identity


def stored_record_artifact_id(record: Mapping[str, object], payload: Mapping[str, object]) -> str | None:
    """The artifact ID of a stored or uploaded record mapping ``record`` with ``payload``."""
    return decode_record_artifact_id(record.get("artifact_id"), payload)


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

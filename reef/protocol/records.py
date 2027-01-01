"""Record and receipt formats: ``AgentRecord`` and ``RequestType``.

The stored entity is a record; its id keeps the wire spelling
(``agent_record_id``, header ``x-reef-agent-record-id``) — the "receipt" a
client quotes back.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RequestType(StrEnum):
    INFERENCE = "inference"
    REPORT = "report"


def parse_references(payload: Mapping[str, Any]) -> tuple[str, ...]:
    value = payload.get("references", ())
    if not isinstance(value, (list, tuple)) or any(not isinstance(reference, str) for reference in value):
        raise ValueError("references must be a list of strings")
    return tuple(value)


def inference_references(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Return ``parse_references(payload)`` when valid, else ``()`` so an inference call's body never drops its record."""
    try:
        return parse_references(payload)
    except ValueError:
        return ()


@dataclass(frozen=True)
class AgentRecord:
    """One inference or report, with its receipt, payload, time and referenced receipts.

    ``artifact_id`` is the nonempty opaque ID of the artifact that answered,
    or None when no artifact is known. Stores persist this value; training and
    record exports read it without resolving a storage snapshot.
    """

    agent_record_id: str
    scenario: str
    request_type: RequestType
    payload: Mapping[str, Any]
    created_at: float
    references: tuple[str, ...] = ()
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        if self.artifact_id is not None and (not isinstance(self.artifact_id, str) or not self.artifact_id):
            raise ValueError("a record artifact_id must be a nonempty string or null")

    def to_json(self) -> dict[str, Any]:
        """This record as a JSON object, which ``from_json`` reads back."""
        return {
            "agent_record_id": self.agent_record_id,
            "scenario": self.scenario,
            "request_type": self.request_type.value,
            "payload": dict(self.payload),
            "created_at": self.created_at,
            "references": list(self.references),
            "artifact_id": self.artifact_id,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> AgentRecord:
        """The record that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(
            agent_record_id=value["agent_record_id"],
            scenario=value["scenario"],
            request_type=RequestType(value["request_type"]),
            payload=dict(value["payload"]),
            created_at=value["created_at"],
            references=tuple(value["references"]),
            artifact_id=value["artifact_id"],
        )

    @classmethod
    def create(
        cls,
        *,
        scenario: str,
        request_type: RequestType,
        payload: Mapping[str, Any],
        agent_record_id: str | None = None,
        created_at: float | None = None,
        references: tuple[str, ...] | None = None,
        artifact_id: str | None = None,
    ) -> AgentRecord:
        return cls(
            agent_record_id=agent_record_id or uuid.uuid4().hex,
            scenario=scenario,
            request_type=request_type,
            payload=dict(payload),
            created_at=time.time() if created_at is None else created_at,
            references=parse_references(payload) if references is None else references,
            artifact_id=artifact_id,
        )


__all__ = ["AgentRecord", "RequestType", "inference_references", "parse_references"]

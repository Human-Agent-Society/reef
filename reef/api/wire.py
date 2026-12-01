"""The HTTP wire shapes: ``x-reef-*`` request headers, the report body, and the older keys of two answers.

Only the service reads these. ``AgentRecord`` — what a request becomes once
stored — lives in ``reef.core``; this module is the boundary between an
aiohttp request and that record.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from reef.core.errors import ReefError
from reef.core.records_types import RECORD_TRAINING_HEADER, SCENARIO_HEADER, RequestType, parse_references

#: Harness-stamped side-channel context. The
#: service carries each pair through to the INFERENCE record so a record-to-sample stage
#: can correlate on it, and reads no value itself. Header-free correlation stays the
#: fallback; a tag is what a harness offers when its agent does not resend
#: the transcript it is continuing.
TAG_HEADER_PREFIX = "x-reef-tag-"


class HeaderError(ReefError):
    """Raised when x-reef-* request headers are missing or invalid."""


@dataclass(frozen=True)
class RequestHeaders:
    """The x-reef-* headers of one request, as ``parse_request_headers`` reads them.

    Values: ``scenario`` is the non-empty scenario name of ``SCENARIO_HEADER``. ``request_type`` is the kind of
    request. ``tags`` maps each ``x-reef-tag-<name>`` header's lowercased name to its value. ``is_recording_training``
    is a bool: whether the call asks its record to keep the call's exact sample (``RECORD_TRAINING_HEADER``).
    Purpose: the inference service routes and records a request by these values.
    """

    scenario: str
    request_type: RequestType
    #: ``x-reef-tag-<name>`` pairs, lowercased names, opaque values.
    tags: Mapping[str, str] = field(default_factory=dict)
    #: Whether the call asks to keep its exact sample in its record (``RECORD_TRAINING_HEADER``).
    is_recording_training: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario:
            raise ValueError("request headers name a scenario")
        if not isinstance(self.request_type, RequestType):
            raise ValueError("request headers name a RequestType")
        if not isinstance(self.is_recording_training, bool):
            raise ValueError("is_recording_training must be a bool")


def scenario_header(headers: Mapping[str, str]) -> str:
    """The scenario that a request's headers name; ``HeaderError`` without a scenario."""
    normalized = {key.lower(): value for key, value in headers.items()}
    scenario = normalized.get(SCENARIO_HEADER, "").strip()
    if not scenario:
        raise HeaderError(f"missing or empty {SCENARIO_HEADER}")
    return scenario


def parse_request_headers(headers: Mapping[str, str], request_type: RequestType) -> RequestHeaders:
    normalized = {key.lower(): value for key, value in headers.items()}
    scenario = scenario_header(headers)

    tags = {
        key[len(TAG_HEADER_PREFIX) :]: value.strip()
        for key, value in normalized.items()
        if key.startswith(TAG_HEADER_PREFIX) and len(key) > len(TAG_HEADER_PREFIX) and value.strip()
    }

    recording = normalized.get(RECORD_TRAINING_HEADER, "").strip().lower()
    if recording not in ("", "0", "1", "false", "true"):
        raise HeaderError(f"{RECORD_TRAINING_HEADER} must be 1, true, 0 or false")

    return RequestHeaders(
        scenario=scenario,
        request_type=request_type,
        tags=tags,
        is_recording_training=recording in ("1", "true"),
    )


@dataclass(frozen=True)
class ReportPayload:
    """A report carries feedback about an inference, of which a numeric score is one
    optional, common form.

    ``feedback`` is intentionally opaque to reef's core: it can be a plain string for
    simple text feedback, or a structured object (a rubric breakdown, judge output,
    multi-dimensional scores, or whatever a given recipe cares about) when a recipe
    wants richer content. Reef's core only validates that it is a string or a JSON
    object — never a specific internal shape. Interpretation is left to whichever
    recipe's record-to-sample stage reads ``report.payload["feedback"]``, the same way ``metadata``,
    ``TrainingSignal.metrics`` are opaque payloads
    interpreted by consumers rather than validated centrally.
    """

    score: float | None = None
    feedback: str | Mapping[str, Any] | None = None
    references: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReportPayload:
        score = payload.get("score")
        if score is not None:
            if not isinstance(score, (int, float)) or isinstance(score, bool):
                raise ValueError("score must be a number")
            if not math.isfinite(score):
                raise ValueError("score must be finite")
            score = float(score)
        feedback = payload.get("feedback")
        if feedback is not None and not isinstance(feedback, (str, Mapping)):
            raise ValueError("feedback must be a string or an object")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be an object")
        return cls(
            score=score,
            feedback=dict(feedback) if isinstance(feedback, Mapping) else feedback,
            references=parse_references(payload),
            metadata=dict(metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.score is not None:
            result["score"] = self.score
        if self.feedback is not None:
            result["feedback"] = dict(self.feedback) if isinstance(self.feedback, Mapping) else self.feedback
        if self.references:
            result["references"] = list(self.references)
        if self.metadata:
            result["metadata"] = dict(self.metadata)
        return result


def with_request_tags(payload: Mapping[str, Any], parsed: RequestHeaders) -> Mapping[str, Any]:
    """Carry ``x-reef-tag-*`` through to the INFERENCE record's metadata.

    Only inference: a tag is context about a served exchange, and the
    stages that read one correlate on the inference side. This stores
    every pair as sent; the service reads no value.
    """
    if parsed.request_type is not RequestType.INFERENCE or not parsed.tags:
        return payload
    metadata = dict(payload.get("metadata") or {})
    metadata["tags"] = {**(metadata.get("tags") or {}), **parsed.tags}
    return {**payload, "metadata": metadata}


def status_with_older_keys(status: Mapping[str, Any]) -> dict[str, Any]:
    """``status`` as ``GET /reef/status`` answers it, for callers that read the older key.

    Each scenario block, and each block of its ``components``, holds its ``pipeline`` object also under
    ``processor``, the older name of that key. Only the route calls this function: no other code reads
    ``processor``.
    """

    def with_older_key(block: Mapping[str, Any]) -> dict[str, Any]:
        answer = dict(block)
        if "pipeline" in answer:
            answer["processor"] = answer["pipeline"]
        components = answer.get("components")
        if isinstance(components, Mapping):
            answer["components"] = {name: with_older_key(component) for name, component in components.items()}
        return answer

    answer = dict(status)
    scenarios = answer.get("scenarios")
    if isinstance(scenarios, Mapping):
        answer["scenarios"] = {name: with_older_key(block) for name, block in scenarios.items()}
    return answer


def contract_with_older_keys(contract: Mapping[str, Any]) -> dict[str, Any]:
    """``contract`` as ``GET /reef/scenarios/{scenario}/contract`` answers it: ``sample2job`` also under
    ``processor``, the older name of that key."""
    answer = dict(contract)
    if "sample2job" in answer:
        answer["processor"] = answer["sample2job"]
    return answer

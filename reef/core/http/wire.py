"""The HTTP wire shapes: ``x-reef-*`` request headers and the report body.

Service adapters and client code share these values. They parse mappings without
importing an HTTP server framework. ``AgentRecord`` holds the resulting stored
record in ``reef.protocol.records``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from email.message import Message
from typing import Any

from reef.protocol.base import ReefError
from reef.protocol.records import RequestType, parse_references

#: The request header that names the scenario of a request.
SCENARIO_HEADER = "x-reef-scenario"
#: The request header that marks an inference call of a rollout that Reef runs itself. The service
#: serves the call from the scenario's snapshot as it serves any other, keeps no record of it, and returns the
#: response with its training block. Such a rollout is not user data, so it never becomes a record.
ROLLOUT_HEADER = "x-reef-rollout"

#: Harness-stamped side-channel context. The
#: service carries each pair through to the INFERENCE record so a samples class
#: can correlate on it, and reads no value itself. Header-free correlation stays the
#: fallback; a tag is what a harness offers when its agent does not resend
#: the transcript it is continuing.
TAG_HEADER_PREFIX = "x-reef-tag-"
#: The receipt of the earlier call of the same scenario that a model call follows (RFC #1964). The service keeps it in
#: the record as ``metadata.parent``; the store links the call to that call when the content continues it.
PARENT_HEADER = "x-reef-parent"
CONTENT_LENGTH_DIGITS = re.compile(r"^[0-9]+$")


def parse_content_length(headers: Mapping[str, str] | Message) -> int:
    """Parse a non-negative integer ``Content-Length`` header value, or 0 when absent.

    Refuses empty, negative, non-ASCII-digit, or repeated ``Content-Length`` headers with ``ValueError``.
    """
    if isinstance(headers, Message):
        values = headers.get_all("Content-Length") or []
    else:
        values = [value for key, value in headers.items() if key.lower() == "content-length"]
    if not values:
        return 0
    if len(values) != 1:
        raise ValueError("multiple Content-Length headers are not allowed")
    raw = values[0]
    stripped = raw.strip(" \t")
    if not CONTENT_LENGTH_DIGITS.fullmatch(stripped):
        raise ValueError(f"invalid Content-Length: {raw!r}")
    return int(stripped)


class HeaderError(ReefError):
    """Raised when x-reef-* request headers are missing or invalid."""


@dataclass(frozen=True)
class RequestHeaders:
    scenario: str
    request_type: RequestType
    #: ``x-reef-tag-<name>`` pairs, lowercased names, opaque values.
    tags: Mapping[str, str] = field(default_factory=dict)
    #: The receipt that ``x-reef-parent`` names, or None.
    parent: str | None = None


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

    return RequestHeaders(
        scenario=scenario,
        request_type=request_type,
        tags=tags,
        parent=normalized.get(PARENT_HEADER, "").strip() or None,
    )


@dataclass(frozen=True)
class ReportPayload:
    """A report carries feedback about an inference, of which a numeric score is one
    optional, common form.

    Values: ``score`` is a finite number, or None for a report without one. ``feedback`` is a string, a JSON object,
    or None. ``references`` holds the IDs of the records that the report is about, as ``parse_references`` reads
    them. ``metadata`` is a JSON object, empty by default. ``from_dict`` makes a payload from the body of
    ``POST /reef/report`` and checks these conditions; ``ignored_fields`` names the keys of the body that it does not
    read. ``to_dict`` gives the stored form, without the empty fields.

    ``feedback`` is intentionally opaque to reef's core: it can be a plain string for
    simple text feedback, or a structured object (a rubric breakdown, judge output,
    multi-dimensional scores, or whatever a given recipe cares about) when a recipe
    wants richer content. Reef's core only validates that it is a string or a JSON
    object — never a specific internal shape. Interpretation is left to whichever
    recipe's samples class reads ``report.payload["feedback"]``, the same way ``metadata``,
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

    @classmethod
    def ignored_fields(cls, payload: Mapping[str, Any]) -> list[str]:
        """The keys of ``payload`` that ``from_dict`` does not read, sorted. Reef does not store them."""
        return sorted(payload.keys() - {known.name for known in fields(cls)})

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
    """Carry ``x-reef-tag-*`` and ``x-reef-parent`` through to the INFERENCE record's metadata, as ``tags`` and
    ``parent``.

    Only inference: a tag is context about a served exchange, and the
    stages that read one correlate on the inference side. This stores
    every pair as sent; the service reads no value. The store reads ``parent`` when it links the call
    (``reef.core.trajectory.index.declared_parent``).
    """
    if parsed.request_type is not RequestType.INFERENCE or not (parsed.tags or parsed.parent):
        return payload
    metadata = dict(payload.get("metadata") or {})
    if parsed.tags:
        metadata["tags"] = {**(metadata.get("tags") or {}), **parsed.tags}
    if parsed.parent:
        metadata["parent"] = parsed.parent
    return {**payload, "metadata": metadata}


#: A client's identifier of a conversation, which keeps the conversation on one artifact of a traffic split.
SESSION_KEY_HEADER = "x-reef-session-key"
#: The header that carries the ID of the request's record.
RECORD_HEADER = "x-reef-agent-record-id"
#: The header that carries the ID of the artifact that answered.
ARTIFACT_HEADER = "x-reef-artifact-id"
#: Optional strict-call headers: the selected binding and the caller's attempt identifier.
BINDING_HEADER = "x-reef-binding-id"
ATTEMPT_HEADER = "x-reef-attempt-id"
#: The client appends the record of a stream that it cuts itself, so the replica records no such stream.
CLIENT_RECORDS_CUT_HEADER = "x-reef-client-records-cut"

#: The request header with the engine-side name of the weights that a request selects. A remote inference
#: component that keeps each request on its weights admits the request only while it serves that name.
SERVED_MODEL_HEADER = "x-reef-served-model"

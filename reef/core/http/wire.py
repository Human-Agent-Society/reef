"""The HTTP wire shapes: ``x-reef-*`` request headers and the report body.

Service adapters and client code share these values. They parse mappings without
importing an HTTP server framework. ``AgentRecord`` holds the resulting stored
record in ``reef.protocol.records``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from email.message import Message
from typing import Any

from reef.protocol import headers as protocol_headers
from reef.protocol.base import ReefError
from reef.protocol.records import RequestType, parse_references

# Backward-compatible re-exports of the wire header constants defined in reef.protocol.headers.
ARTIFACT_HEADER = protocol_headers.ARTIFACT_HEADER
ATTEMPT_HEADER = protocol_headers.ATTEMPT_HEADER
BINDING_HEADER = protocol_headers.BINDING_HEADER
CLIENT_RECORDS_CUT_HEADER = protocol_headers.CLIENT_RECORDS_CUT_HEADER
PARENT_HEADER = protocol_headers.PARENT_HEADER
RECORD_HEADER = protocol_headers.RECORD_HEADER
ROLLOUT_HEADER = protocol_headers.ROLLOUT_HEADER
SCENARIO_HEADER = protocol_headers.SCENARIO_HEADER
SERVED_MODEL_HEADER = protocol_headers.SERVED_MODEL_HEADER
SESSION_KEY_HEADER = protocol_headers.SESSION_KEY_HEADER
TAG_HEADER_PREFIX = protocol_headers.TAG_HEADER_PREFIX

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
    #: A digest for grouping records. Do not put the routing key itself in the record.
    session_digest: str | None = None


def decode_header_value(value: str) -> str:
    """Decode an HTTP header string read with UTF-8 ``surrogateescape`` into valid Unicode.

    ASCII values return unchanged. Bytes that form valid UTF-8 stay UTF-8; bytes that do not (such as Latin-1 sent by
    ``http.client``, ``urllib``, or ``ReefClient``) are decoded as Latin-1. Any remaining lone surrogate is replaced
    with ``?`` so no surrogate enters stored records.
    """
    if value.isascii():
        return value
    try:
        raw = value.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return value.encode("utf-8", "replace").decode("utf-8")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def scenario_header(headers: Mapping[str, str]) -> str:
    """The scenario that a request's headers name; ``HeaderError`` without a scenario."""
    normalized = {decode_header_value(key).lower(): value for key, value in headers.items()}
    scenario = decode_header_value(normalized.get(SCENARIO_HEADER, "")).strip()
    if not scenario:
        raise HeaderError(f"missing or empty {SCENARIO_HEADER}")
    return scenario


def parse_request_headers(headers: Mapping[str, str], request_type: RequestType) -> RequestHeaders:
    normalized = {decode_header_value(key).lower(): decode_header_value(value) for key, value in headers.items()}
    scenario = scenario_header(headers)

    tags = {
        key[len(TAG_HEADER_PREFIX) :]: value.strip()
        for key, value in normalized.items()
        if key.startswith(TAG_HEADER_PREFIX) and len(key) > len(TAG_HEADER_PREFIX) and value.strip()
    }

    session = normalized.get(SESSION_KEY_HEADER, "").strip()
    return RequestHeaders(
        scenario=scenario,
        request_type=request_type,
        tags=tags,
        parent=normalized.get(PARENT_HEADER, "").strip() or None,
        session_digest=hashlib.sha256(session.encode("utf-8")).hexdigest() if session else None,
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
    recipe's script reads ``report.payload["feedback"]``, the same way ``metadata``,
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
            try:
                score = float(score)
            except OverflowError as exc:
                raise ValueError("score must be finite") from exc
            if not math.isfinite(score):
                raise ValueError("score must be finite")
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
    """Copy inference tags, the declared parent and a digest of the session header into record metadata.
    Only the header can set the digest. A proxy can set the trajectory-scope tag to partition its callers.

    Non-mapping ``metadata`` or ``metadata.tags`` values from the client body are ignored only when header values
    must be written, so tagging an answered call never fails record construction.
    """
    if parsed.request_type is not RequestType.INFERENCE:
        return payload
    supplied = payload.get("metadata")
    if not (parsed.tags or parsed.parent or parsed.session_digest) and not (
        isinstance(supplied, Mapping) and "session_key_sha256" in supplied
    ):
        return payload
    metadata = dict(supplied) if isinstance(supplied, Mapping) else {}
    metadata.pop("session_key_sha256", None)
    if parsed.session_digest:
        metadata["session_key_sha256"] = parsed.session_digest
    if parsed.tags:
        existing_tags = metadata.get("tags")
        metadata["tags"] = {**(existing_tags if isinstance(existing_tags, Mapping) else {}), **parsed.tags}
    if parsed.parent:
        metadata["parent"] = parsed.parent
    return {**payload, "metadata": metadata}

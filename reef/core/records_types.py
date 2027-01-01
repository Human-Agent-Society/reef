"""The artifact ID of a stored record, fallback payload encoding, and record-loss totals."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The payload key of a fallback record stored when an answered call's bodies cannot be linked or encoded.
FALLBACK_RECORD_KEY = "raw_record"
#: Errors raised when building, encoding, or linking an answered call's content (not when the store is unavailable).
UNENCODABLE_RECORD_ERRORS = (
    ValueError,
    TypeError,
    AttributeError,
    LookupError,
    RecursionError,
    OverflowError,
)


def replace_non_finite_floats(value: object, seen: set[int]) -> object:
    """Return ``value`` with non-finite floats replaced by ``"NaN"``, ``"Infinity"``, or ``"-Infinity"``."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict | list | tuple):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Circular reference detected")
        seen.add(obj_id)
        try:
            if isinstance(value, dict):
                return {
                    (
                        replace_non_finite_floats(key, seen)
                        if isinstance(key, float) and not math.isfinite(key)
                        else key
                    ): replace_non_finite_floats(item, seen)
                    for key, item in value.items()
                }
            if isinstance(value, list):
                return [replace_non_finite_floats(item, seen) for item in value]
            return tuple(replace_non_finite_floats(item, seen) for item in value)
        finally:
            seen.remove(obj_id)
    return value


def safe_ascii_json(value: object) -> str:
    """Encode ``value`` as valid RFC 8259 ASCII JSON text, escaping non-ASCII characters including lone surrogates.

    Replaces non-finite floats (``NaN``, ``Infinity``, ``-Infinity``) with string representations before encoding with
    ``allow_nan=False`` so strict JSON decoders accept the text without losing the surrounding structure. Falls back to
    ``repr`` (and then the type name, which loses body contents) when JSON encoding fails, so the returned text is
    always valid UTF-8 JSON text.
    """
    try:
        try:
            return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False)
        except ValueError:
            return json.dumps(
                replace_non_finite_floats(value, set()),
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
    except (TypeError, ValueError, RecursionError):
        try:
            return json.dumps(repr(value), ensure_ascii=True)
        except (TypeError, ValueError, RecursionError):
            return json.dumps(f"<unencodable {type(value).__name__}>", ensure_ascii=True)


def safe_reason(error: BaseException) -> str:
    """Return a short UTF-8-safe summary of ``error`` that never raises on lone surrogates."""
    name = type(error).__name__
    try:
        text = str(error).encode("utf-8", "replace").decode("utf-8")
    except UNENCODABLE_RECORD_ERRORS:
        return name
    return f"{name}: {text[:240]}" if text else name


def is_utf8_json(value: object) -> bool:
    """Whether ``value`` encodes as finite canonical strict UTF-8 JSON without error."""
    try:
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        return False
    return True


def fallback_record_payload(
    request_body: object,
    response_body: object,
    error: BaseException,
    *,
    artifact_id: str | None = None,
    kept_metadata_keys: tuple[str, ...] = (),
    include_response: bool = True,
) -> dict[str, Any]:
    """Build a link-free, strictly UTF-8-encodable fallback payload for an answered call.

    ``FALLBACK_RECORD_KEY`` holds ASCII JSON text for the original request and response bodies alongside the failure
    ``reason`` and ``encoding: "ascii_json"``. Conversation fields (``messages``, ``input``, ``system``,
    ``instructions``, ``tools``) are omitted so trajectory indexing never parses the unencodable bodies;
    ``response`` is ``{}`` (when ``include_response`` is true) so trajectory readers record ``text_available: False``
    in the step patch while keeping ``raw_record`` intact in the record summary. Valid ``artifact_id`` and encodable
    ``metadata`` (or the named ``kept_metadata_keys`` such as ``traffic`` or ``routing``) are preserved.
    """
    fallback: dict[str, Any] = {
        FALLBACK_RECORD_KEY: {
            "encoding": "ascii_json",
            "reason": safe_reason(error),
            "request_json": safe_ascii_json(request_body),
            "response_json": safe_ascii_json(response_body),
        },
    }
    if include_response:
        fallback["response"] = {}
    if isinstance(artifact_id, str) and artifact_id and is_utf8_json(artifact_id):
        fallback["artifact_id"] = artifact_id
    metadata = request_body.get("metadata") if isinstance(request_body, Mapping) else None
    if isinstance(metadata, Mapping):
        if is_utf8_json(metadata):
            fallback["metadata"] = dict(metadata)
        elif kept_metadata_keys:
            kept = {
                key: metadata[key] for key in kept_metadata_keys if key in metadata and is_utf8_json(metadata[key])
            }
            if kept:
                fallback["metadata"] = kept
    return fallback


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
    "FALLBACK_RECORD_KEY",
    "UNENCODABLE_RECORD_ERRORS",
    "RecordLoss",
    "decode_record_artifact_id",
    "fallback_record_payload",
    "is_utf8_json",
    "safe_ascii_json",
    "safe_reason",
    "stored_record_artifact_id",
]

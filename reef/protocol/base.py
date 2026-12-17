"""JSON values, text validation and the common error type used by Reef protocols."""

import json
import math
from collections.abc import Mapping

#: JSON-compatible values: what ``json.loads`` gives, with the keys of every object strings.
JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


class ReefError(Exception):
    """Base class for all Reef-raised exceptions."""


def require_text(value: object, name: str) -> str:
    """``value`` when it is a non-empty string without surrounding spaces; else ``ValueError`` naming ``name``."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding spaces")
    return value


def canonical_json(value: object) -> str:
    """Encode a JSON value with sorted keys, compact separators and unescaped Unicode."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def require_integer(value: object, name: str, *, minimum: int = 0) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is an integer from ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} is an integer from {minimum}")


def json_copy(value: object) -> JsonValue:
    """Copy a finite JSON value without coercing keys, tuples or other Python values."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    try:
        if isinstance(value, list):
            return [json_copy(item) for item in value]
        if isinstance(value, dict):
            return object_copy(value)
    except RecursionError as exc:
        raise ValueError("a recipe received cyclic or too deeply nested JSON") from exc
    raise ValueError("a recipe takes JSON values with string keys and finite numbers")


def object_copy(value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Copy the fields of one JSON object passed to a recipe or a step."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError("a recipe takes a JSON object with string keys")
    # A store can reorder object keys. Give the recipe the same iteration order on every replay.
    return {key: json_copy(value[key]) for key in sorted(value)}

"""JSON values, text validation and the common error type used by Reef protocols."""

import json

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

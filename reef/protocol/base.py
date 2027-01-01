"""JSON values, text validation and the common error type used by Reef protocols."""

import json
import math
import re
from collections.abc import Mapping
from numbers import Real
from typing import SupportsFloat

#: JSON-compatible values: what ``json.loads`` gives, with the keys of every object strings.
JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


#: The form of an error code: lower-case ASCII words joined by ``_``, such as ``scenario_not_found``.
ERROR_CODE_PATTERN = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")


def require_error_code(code: object, retryable: object) -> None:
    """Raise ``ValueError`` unless ``code`` matches ``ERROR_CODE_PATTERN`` and ``retryable`` is a bool."""
    if not isinstance(code, str) or ERROR_CODE_PATTERN.fullmatch(code) is None:
        raise ValueError(f"an error code is lower-case words joined by '_', not {code!r}")
    if type(retryable) is not bool:
        raise ValueError("an error's retryable is a bool")


class ReefError(Exception):
    """Base class for all Reef-raised exceptions.

    Values: ``code`` is the machine-readable name of the failure, a string that matches ``ERROR_CODE_PATTERN``.
    ``retryable`` is True when the same request can pass later without a change, and False when the caller must
    change something first. Each subclass fixes both as class attributes, or keeps the values of its base. A
    subclass can set them on each instance when they depend on the failure, such as the status of an upstream.
    The class refuses a subclass with an invalid ``code`` or ``retryable`` when Python makes the subclass.

    Purpose: a Reef service answers a refused request with ``code`` and ``retryable`` in its JSON error body, so a
    client acts on the code and not on the text of the message. The text may change without notice.
    """

    code: str = "invalid_request"
    retryable: bool = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        require_error_code(cls.code, cls.retryable)


class MessageError(ReefError, ValueError):
    """A stored JSON object is not a valid message: a key is missing, or its value has the wrong type or range.

    Values: ``key`` is the JSON key that the error names, or None for an error that names no one key, such as a
    value that is not a JSON object. The text of the error explains the fault to a person. The text may change
    without notice: code and tests depend on the class and on ``key`` (RFC #2188).
    """

    def __init__(self, message: str, *, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key


def require_text(value: object, name: str) -> str:
    """``value`` when it is a non-empty string without surrounding spaces; else ``ValueError`` naming ``name``."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding spaces")
    return value


def failure_text(text: str, *, default: str = "no message") -> str:
    """Turn any failure message into non-empty text that SQLite, PostgreSQL and UTF-8 stores keep.

    Escapes lone surrogates with ``backslashreplace``, replaces NUL characters with ``\\x00``, strips surrounding
    whitespace, and returns ``default`` when nothing remains.
    """
    if not isinstance(text, str):
        raise ValueError("error must be a string")
    kept = text.encode("utf-8", "backslashreplace").decode("utf-8").replace("\0", "\\x00")
    return kept.strip() or default


def canonical_json(value: object) -> str:
    """Encode a JSON value with sorted keys, compact separators and unescaped Unicode."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def require_integer(value: object, name: str, *, minimum: int = 0) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is an integer from ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} is an integer from {minimum}")


def finite_float(value: object) -> float | None:
    """Convert a JSON number to a finite float, returning None for other values and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return finite_float_value(value)


def is_finite_number(value: object) -> bool:
    """Accept real training and evaluation parameters, including fractions, only if they fit in a float."""
    return isinstance(value, Real) and not isinstance(value, bool) and finite_float_value(value) is not None


def finite_float_value(value: SupportsFloat) -> float | None:
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def json_equal(left: object, right: object) -> bool:
    """Whether two JSON values are equal with their types: a boolean equals only a boolean."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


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

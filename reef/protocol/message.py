"""JSON contracts and field validation for requests, receipts and results.

A validation failure names the offending key when one field is responsible.
Callers can catch MessageError without parsing the human-readable explanation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Self

from reef.protocol.base import JsonValue, ReefError


class MessageError(ReefError, ValueError):
    """A stored JSON object is not a valid message: a key is missing, or its value has the wrong type or range.

    Values: ``key`` is the JSON key that the error names, or None for an error that names no one key, such as a
    value that is not a JSON object. The text of the error explains the fault to a person. The text may change
    without notice: code and tests depend on the class and on ``key`` (RFC #2188).
    """

    def __init__(self, message: str, *, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key


class Message(ABC):
    """A typed JSON object whose public fields round-trip through to_json and from_json.

    A reader may supply context such as the request identifier separately.
    The service reference uses the JSON keys documented on each concrete type.
    """

    @abstractmethod
    def to_json(self) -> dict[str, JsonValue]:
        """Encode the fields of this value."""

    @classmethod
    @abstractmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        """Read a value from a JSON object.

        Raises:
            MessageError: ``value`` is not the JSON of a message of this type.
        """


def stored_object(value: object, name: str) -> Mapping[str, JsonValue]:
    """``value`` when it is a JSON object; else ``MessageError`` naming ``name``."""
    if not isinstance(value, Mapping):
        raise MessageError(f"{name} must be a JSON object")
    return value


def read_text(value: Mapping[str, JsonValue], key: str) -> str:
    """The non-empty string at ``key``."""
    text = value.get(key)
    if not isinstance(text, str) or not text:
        raise MessageError(f"{key} must be a non-empty string", key=key)
    return text


def read_optional_text(value: Mapping[str, JsonValue], key: str) -> str | None:
    """The non-empty string at ``key``, or None when the key is missing or null."""
    if value.get(key) is None:
        return None
    return read_text(value, key)


def read_string(value: Mapping[str, JsonValue], key: str, default: str | None = None) -> str:
    """The string at ``key``, which can be empty; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    text = value.get(key)
    if not isinstance(text, str):
        raise MessageError(f"{key} must be a string", key=key)
    return text


def read_optional_string(value: Mapping[str, JsonValue], key: str) -> str | None:
    """The string at ``key``, which can be empty, or None when the key is missing or null."""
    if value.get(key) is None:
        return None
    return read_string(value, key)


def read_object(
    value: Mapping[str, JsonValue], key: str, default: Mapping[str, JsonValue] | None = None
) -> dict[str, JsonValue]:
    """A copy of the JSON object at ``key``; ``default`` when the key is missing or null and ``default`` is given."""
    stored = value.get(key)
    if stored is None and default is not None:
        return dict(default)
    if not isinstance(stored, Mapping):
        raise MessageError(f"{key} must be a JSON object", key=key)
    return dict(stored)


def read_optional_object(value: Mapping[str, JsonValue], key: str) -> dict[str, JsonValue] | None:
    """A copy of the JSON object at ``key``, or None when the key is missing or null."""
    if value.get(key) is None:
        return None
    return read_object(value, key)


def read_bool(value: Mapping[str, JsonValue], key: str, default: bool | None = None) -> bool:
    """The boolean at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    flag = value.get(key)
    if not isinstance(flag, bool):
        raise MessageError(f"{key} must be true or false", key=key)
    return flag


def read_int(value: Mapping[str, JsonValue], key: str, *, minimum: int = 0, default: int | None = None) -> int:
    """The integer from ``minimum`` at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    number = value.get(key)
    if isinstance(number, bool) or not isinstance(number, int) or number < minimum:
        raise MessageError(f"{key} must be an integer from {minimum}", key=key)
    return number


def read_optional_int(value: Mapping[str, JsonValue], key: str, *, minimum: int = 0) -> int | None:
    """The integer from ``minimum`` at ``key``, or None when the key is missing or null."""
    if value.get(key) is None:
        return None
    return read_int(value, key, minimum=minimum)


def read_number(value: Mapping[str, JsonValue], key: str, default: float | None = None) -> float:
    """The finite number at ``key``, as a float; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    number = value.get(key)
    if isinstance(number, bool) or not isinstance(number, int | float) or not math.isfinite(number):
        raise MessageError(f"{key} must be a finite number", key=key)
    return float(number)


def read_optional_number(value: Mapping[str, JsonValue], key: str) -> float | None:
    """The finite number at ``key``, or None when the key is missing or null."""
    if value.get(key) is None:
        return None
    return read_number(value, key)


def read_texts(value: Mapping[str, JsonValue], key: str, default: Sequence[str] | None = None) -> tuple[str, ...]:
    """The non-empty strings of the list at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return tuple(default)
    items = value.get(key)
    if not isinstance(items, list):
        raise MessageError(f"{key} must be a list of non-empty strings", key=key)
    texts = tuple(item for item in items if isinstance(item, str) and item)
    if len(texts) != len(items):
        raise MessageError(f"{key} must be a list of non-empty strings", key=key)
    return texts


def read_text_map(value: Mapping[str, JsonValue], key: str) -> dict[str, str]:
    """The JSON object at ``key`` whose values are all strings."""
    mapping = read_object(value, key)
    if not all(isinstance(item, str) for item in mapping.values()):
        raise MessageError(f"the values of {key} must be strings", key=key)
    return {name: str(item) for name, item in mapping.items()}


__all__ = [
    "Message",
    "MessageError",
    "read_bool",
    "read_int",
    "read_number",
    "read_object",
    "read_optional_int",
    "read_optional_number",
    "read_optional_object",
    "read_optional_string",
    "read_optional_text",
    "read_string",
    "read_text",
    "read_text_map",
    "read_texts",
    "stored_object",
]

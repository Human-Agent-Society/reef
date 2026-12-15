"""Messages: the typed values that services send each other through the work queues of the shared store.

A producer adds a work item to a queue directly or through Data's REST API. The service that takes
that queue's items runs the work and stores a result (``reef.storage.coordination.work_queue``). The item's payload,
its result and its progress entries are JSON objects in the store. A ``Message`` is the typed value of one of them:
the producer builds the message and stores ``to_json()``, and every reader parses the stored object with
``from_json``. No module reads the keys of a stored payload, result or progress entry by hand.

``reef.storage.coordination.contracts.QueueContract`` names the message types of each queue, and
``reef.data.contracts`` lists every queue and every service.

The readers below check one key of a stored object and raise ``MessageError``, a ``ValueError``, naming the key.
A queue worker that keeps ``ValueError`` among its permanent errors, as ``QueueWorker`` does by default, fails an
item whose payload is not a valid message for good, since a retry reads the same payload.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from reef.core.errors import ReefError
from reef.core.values import JsonValue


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
    """A value that one service stores in a work queue for another service to read.

    Values: a subclass is a frozen dataclass. Its fields are the keys of one stored JSON object, typed, and its
    ``__post_init__`` checks their ranges. Purpose: the producer of a work item builds the message and stores
    ``to_json()``; each reader of the stored object calls ``from_json``.

    The two methods are inverse: ``from_json(m.to_json()) == m`` for every message ``m``, and ``to_json`` gives the
    JSON that the store keeps, key for key, so that items stored before a message type existed still parse. A field
    that the work item holds outside the stored object, such as a training request's ID (the item's ID), is not in
    the JSON; the contract's reader sets it from the item, and ``from_json`` alone leaves it at its default.

    The docstring of a subclass lists each key of the stored JSON object under ``JSON keys:`` as
    ``- ``key`` (type): text``. The services reference is generated from these lists.
    """

    @abstractmethod
    def to_json(self) -> dict[str, JsonValue]:
        """The JSON object that the store keeps for this message."""

    @classmethod
    @abstractmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        """The message of a stored JSON object.

        Raises:
            MessageError: ``value`` is not the JSON of a message of this type.
        """


@dataclass(frozen=True)
class EmptyMessage(Message):
    """The message of a payload or result that holds nothing: the JSON object ``{}``.

    Purpose: queues whose item says everything by its scenario, kind and ID, such as a scenario delete. ``from_json``
    accepts any object and ignores its keys, so that an item that once held keys still parses.
    """

    def to_json(self) -> dict[str, JsonValue]:
        return {}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls()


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
    "EmptyMessage",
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

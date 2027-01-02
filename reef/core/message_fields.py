"""The codecs of message fields: the JSON form, the checks and the reference name of each type of field.

A ``FieldCodec`` is the one place that knows how a type of value is stored. ``message_field`` takes one for each
field of a ``DeclarativeMessage``, and the readers of ``reef.core.messages`` read a single key with the same codecs.
Codecs combine: ``nullable(listed(TEXT))`` is a list of non-empty strings or null.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Generic, TypeVar

from reef.protocol.base import JsonValue, MessageError, require_text

ValueT = TypeVar("ValueT")


class FieldCodec(ABC, Generic[ValueT]):
    """How a message stores one type of value.

    Values: ``json_type`` names the JSON type in the service reference, such as ``string or null``. For each value
    that ``check`` accepts, ``read(write(value), key)`` equals the value.

    Purpose: ``message_field`` gives one to each field of a ``DeclarativeMessage``.
    """

    json_type: str

    @abstractmethod
    def read(self, value: object, key: str) -> ValueT:
        """The value of the JSON that a message holds at ``key``; ``MessageError`` naming ``key`` for other JSON."""

    @abstractmethod
    def write(self, value: ValueT) -> JsonValue:
        """The JSON of a value that ``check`` accepted."""

    def unknown_keys(self, value: object) -> tuple[str, ...]:
        """The paths of the keys in the JSON ``value`` that ``read`` would drop, such as ``job.priority``. The default
        names none: the value is no object, or its codec does not know which keys it drops."""
        return ()

    def check(self, value: object, key: str) -> None:
        """Raise ``MessageError`` naming ``key`` unless ``value`` is a Python value of the field.

        The default suits a value that is its own JSON.
        """
        self.read(value, key)

    def settle(self, value: ValueT) -> ValueT:
        """The value that a message holds for a ``value`` that ``check`` accepted: the same one, unless the type has
        several forms of a value and stores one."""
        return value


class TextCodec(FieldCodec[str]):
    """A string, not empty unless ``can_be_empty``."""

    json_type = "string"

    def __init__(self, *, can_be_empty: bool = False) -> None:
        self.can_be_empty = can_be_empty

    def read(self, value: object, key: str) -> str:
        if not isinstance(value, str):
            raise MessageError(f"{key} must be a {'' if self.can_be_empty else 'non-empty '}string", key=key)
        if not value and not self.can_be_empty:
            raise MessageError(f"{key} must be a non-empty string", key=key)
        return value

    def write(self, value: str) -> JsonValue:
        return value


class NameCodec(TextCodec):
    """A non-empty string without surrounding spaces."""

    def read(self, value: object, key: str) -> str:
        try:
            return require_text(value, key)
        except ValueError as error:
            raise MessageError(str(error), key=key) from error


class PatternCodec(TextCodec):
    """A string that ``pattern`` matches in full. ``meaning`` says what such a string is, for the error."""

    def __init__(self, pattern: re.Pattern[str], meaning: str) -> None:
        super().__init__()
        self.pattern = pattern
        self.meaning = meaning

    def read(self, value: object, key: str) -> str:
        text = super().read(value, key)
        if self.pattern.fullmatch(text) is None:
            raise MessageError(f"{key} must be {self.meaning}", key=key)
        return text


class BooleanCodec(FieldCodec[bool]):
    """True or false; 0 and 1 are refused."""

    json_type = "boolean"

    def read(self, value: object, key: str) -> bool:
        if not isinstance(value, bool):
            raise MessageError(f"{key} must be true or false", key=key)
        return value

    def write(self, value: bool) -> JsonValue:
        return value


class IntegerCodec(FieldCodec[int]):
    """An integer from ``minimum``; true and false are refused."""

    json_type = "integer"

    def __init__(self, minimum: int = 0) -> None:
        self.minimum = minimum

    def read(self, value: object, key: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < self.minimum:
            raise MessageError(f"{key} must be an integer from {self.minimum}", key=key)
        return value

    def write(self, value: int) -> JsonValue:
        return value


class NumberCodec(FieldCodec[float]):
    """A finite number. It reads an integer as a float and writes the number as it is."""

    json_type = "number"

    def read(self, value: object, key: str) -> float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise MessageError(f"{key} must be a finite number", key=key)
        try:
            number = float(value)
        except OverflowError as error:
            raise MessageError(f"{key} must be a finite number", key=key) from error
        if not math.isfinite(number):
            raise MessageError(f"{key} must be a finite number", key=key)
        return number

    def write(self, value: float) -> JsonValue:
        return value


class ObjectCodec(FieldCodec[dict[str, JsonValue]]):
    """A JSON object of any keys. Each read and write copies its top level."""

    json_type = "object"

    def read(self, value: object, key: str) -> dict[str, JsonValue]:
        if not isinstance(value, Mapping):
            raise MessageError(f"{key} must be a JSON object", key=key)
        return dict(value)

    def write(self, value: dict[str, JsonValue]) -> JsonValue:
        return dict(value)


class TextMapCodec(FieldCodec[dict[str, str]]):
    """A JSON object whose values are strings."""

    json_type = "object"

    def read(self, value: object, key: str) -> dict[str, str]:
        if not isinstance(value, Mapping):
            raise MessageError(f"{key} must be a JSON object", key=key)
        if not all(isinstance(name, str) and isinstance(text, str) for name, text in value.items()):
            raise MessageError(f"the values of {key} must be strings", key=key)
        return dict(value)

    def write(self, value: dict[str, str]) -> JsonValue:
        return dict(value)


class ChoiceCodec(FieldCodec[ValueT]):
    """One of ``choices``, which are distinct strings."""

    json_type = "string"

    def __init__(self, choices: Sequence[ValueT]) -> None:
        self.choices = {str(choice): choice for choice in choices}

    def read(self, value: object, key: str) -> ValueT:
        if not isinstance(value, str) or value not in self.choices:
            raise MessageError(f"{key} must be one of {', '.join(self.choices)}", key=key)
        return self.choices[value]

    def write(self, value: ValueT) -> JsonValue:
        return str(value)


class NullableCodec(FieldCodec[ValueT | None]):
    """A value of ``inner``, or None for null."""

    def __init__(self, inner: FieldCodec[ValueT]) -> None:
        self.inner = inner
        # "object, a ``JobPayload``, or null" reads better than "object, a ``JobPayload`` or null".
        self.json_type = f"{inner.json_type}{',' if ', ' in inner.json_type else ''} or null"

    def read(self, value: object, key: str) -> ValueT | None:
        return None if value is None else self.inner.read(value, key)

    def write(self, value: ValueT | None) -> JsonValue:
        return None if value is None else self.inner.write(value)

    def unknown_keys(self, value: object) -> tuple[str, ...]:
        return () if value is None else self.inner.unknown_keys(value)

    def check(self, value: object, key: str) -> None:
        if value is not None:
            self.inner.check(value, key)

    def settle(self, value: ValueT | None) -> ValueT | None:
        return None if value is None else self.inner.settle(value)


class ListCodec(FieldCodec[tuple[ValueT, ...]]):
    """A JSON list of values of ``item``, which Python holds as a tuple."""

    def __init__(self, item: FieldCodec[ValueT]) -> None:
        self.item = item
        self.json_type = f"list of {item.json_type}"

    def read(self, value: object, key: str) -> tuple[ValueT, ...]:
        if not isinstance(value, list):
            raise MessageError(f"{key} must be a list", key=key)
        return tuple(self.item.read(entry, key) for entry in value)

    def write(self, value: tuple[ValueT, ...]) -> JsonValue:
        return [self.item.write(entry) for entry in value]

    def unknown_keys(self, value: object) -> tuple[str, ...]:
        entries = value if isinstance(value, list) else ()
        return tuple(dict.fromkeys(path for entry in entries for path in self.item.unknown_keys(entry)))

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, tuple):
            raise MessageError(f"{key} must be a tuple", key=key)
        for entry in value:
            self.item.check(entry, key)


class TextSetCodec(FieldCodec[frozenset[str]]):
    """A JSON list of non-empty strings, which Python holds as a set and writes sorted."""

    json_type = "list of string"

    def read(self, value: object, key: str) -> frozenset[str]:
        return frozenset(listed(TEXT).read(value, key))

    def write(self, value: frozenset[str]) -> JsonValue:
        return list[JsonValue](sorted(value))

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, frozenset):
            raise MessageError(f"{key} must be a frozenset", key=key)
        for entry in value:
            TEXT.check(entry, key)


class TypeCodec(FieldCodec[ValueT]):
    """A value of ``value_type``, which checks itself when it is made.

    Values: ``decode`` makes the value of its JSON, and raises ``ValueError`` or ``TypeError`` for other JSON.
    """

    def __init__(self, value_type: type[ValueT], json_type: str) -> None:
        self.value_type = value_type
        self.json_type = json_type

    @abstractmethod
    def decode(self, value: object) -> ValueT:
        """The value of the JSON ``value``."""

    def read(self, value: object, key: str) -> ValueT:
        try:
            return self.decode(value)
        except MessageError as error:
            raise MessageError(f"{key}: {error}", key=error.key or key) from error
        except (TypeError, ValueError) as error:
            raise MessageError(f"{key}: {error}", key=key) from error

    def check(self, value: object, key: str) -> None:
        if not isinstance(value, self.value_type):
            raise MessageError(f"{key} must be a {self.value_type.__name__}", key=key)


#: A non-empty string.
TEXT = TextCodec()
#: A string that can be empty.
STRING = TextCodec(can_be_empty=True)
#: A non-empty string without surrounding spaces.
NAME = NameCodec()
BOOLEAN = BooleanCodec()
#: An integer from 0.
INTEGER = IntegerCodec()
#: An integer from 1.
POSITIVE_INTEGER = IntegerCodec(1)
NUMBER = NumberCodec()
OBJECT = ObjectCodec()
TEXT_MAP = TextMapCodec()


def nullable(inner: FieldCodec[ValueT]) -> FieldCodec[ValueT | None]:
    """A value of ``inner``, or None for null."""
    return NullableCodec(inner)


def listed(item: FieldCodec[ValueT]) -> FieldCodec[tuple[ValueT, ...]]:
    """A list of values of ``item``."""
    return ListCodec(item)


def choice(choices: Sequence[ValueT]) -> FieldCodec[ValueT]:
    """One of the strings ``choices``."""
    return ChoiceCodec(choices)


__all__ = [
    "BOOLEAN",
    "INTEGER",
    "NAME",
    "NUMBER",
    "OBJECT",
    "POSITIVE_INTEGER",
    "STRING",
    "TEXT",
    "TEXT_MAP",
    "FieldCodec",
    "ListCodec",
    "PatternCodec",
    "TextSetCodec",
    "TypeCodec",
    "choice",
    "listed",
    "nullable",
]

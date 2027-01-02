"""Typed service messages and field readers for queue payloads, results and progress."""

from __future__ import annotations

import copy
import dataclasses
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cache
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self, TypeVar, dataclass_transform, overload

from reef.core.message_fields import (
    BOOLEAN,
    NUMBER,
    OBJECT,
    STRING,
    TEXT,
    TEXT_MAP,
    FieldCodec,
    IntegerCodec,
    TypeCodec,
    ValueT,
    listed,
    nullable,
)
from reef.protocol.base import JsonValue, MessageError

#: One key of a message in the service reference: its name, its JSON type and what it holds.
ReferenceKey = tuple[str, str, str]


class Message(ABC):
    """A typed JSON object whose public fields round-trip through to_json and from_json.

    A reader may supply context such as the request identifier separately. Declare a new message as a
    ``DeclarativeMessage``. A direct subclass is for JSON that is not a list of known keys, such as a union or a map.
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

    @classmethod
    def unknown_keys(cls, value: Mapping[str, JsonValue]) -> tuple[str, ...]:
        """The paths of the keys of ``value`` that ``from_json`` would drop: a newer Reef wrote them. The default names
        none, for a type that takes any key."""
        return ()

    @classmethod
    def reference_keys(cls) -> tuple[ReferenceKey, ...]:
        """The JSON keys that the service reference lists for this type."""
        return ()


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
    return TEXT.read(value.get(key), key)


def read_optional_text(value: Mapping[str, JsonValue], key: str) -> str | None:
    """The non-empty string at ``key``, or None when the key is missing or null."""
    return nullable(TEXT).read(value.get(key), key)


def read_string(value: Mapping[str, JsonValue], key: str, default: str | None = None) -> str:
    """The string at ``key``, which can be empty; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    return STRING.read(value.get(key), key)


def read_object(
    value: Mapping[str, JsonValue], key: str, default: Mapping[str, JsonValue] | None = None
) -> dict[str, JsonValue]:
    """A copy of the JSON object at ``key``; ``default`` when the key is missing or null and ``default`` is given."""
    stored = value.get(key)
    if stored is None and default is not None:
        return dict(default)
    return OBJECT.read(stored, key)


def read_optional_object(value: Mapping[str, JsonValue], key: str) -> dict[str, JsonValue] | None:
    """A copy of the JSON object at ``key``, or None when the key is missing or null."""
    return nullable(OBJECT).read(value.get(key), key)


def read_bool(value: Mapping[str, JsonValue], key: str, default: bool | None = None) -> bool:
    """The boolean at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    return BOOLEAN.read(value.get(key), key)


def read_int(value: Mapping[str, JsonValue], key: str, *, minimum: int = 0, default: int | None = None) -> int:
    """The integer from ``minimum`` at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    return IntegerCodec(minimum).read(value.get(key), key)


def read_optional_int(value: Mapping[str, JsonValue], key: str, *, minimum: int = 0) -> int | None:
    """The integer from ``minimum`` at ``key``, or None when the key is missing or null."""
    return nullable(IntegerCodec(minimum)).read(value.get(key), key)


def read_number(value: Mapping[str, JsonValue], key: str, default: float | None = None) -> float:
    """The finite number at ``key``, as a float; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return default
    return NUMBER.read(value.get(key), key)


def read_optional_number(value: Mapping[str, JsonValue], key: str) -> float | None:
    """The finite number at ``key``, or None when the key is missing or null."""
    return nullable(NUMBER).read(value.get(key), key)


def read_texts(value: Mapping[str, JsonValue], key: str, default: Sequence[str] | None = None) -> tuple[str, ...]:
    """The non-empty strings of the list at ``key``; ``default`` when the key is missing and ``default`` is given."""
    if key not in value and default is not None:
        return tuple(default)
    return listed(TEXT).read(value.get(key), key)


def read_text_map(value: Mapping[str, JsonValue], key: str) -> dict[str, str]:
    """The JSON object at ``key`` whose values are all strings."""
    return TEXT_MAP.read(value.get(key), key)


class Absent(Enum):
    """The one value ``ABSENT``: a ``message_field`` argument that was not given, where None is a value."""

    ABSENT = "absent"


ABSENT = Absent.ABSENT


@dataclass(frozen=True)
class FieldDeclaration:
    """What ``message_field`` declares of one field.

    Values: ``json_key`` is the non-empty key of the field in the JSON, and ``codec`` reads, writes and checks its
    value. ``description`` is the non-empty text of the service reference. ``missing`` is the value of a JSON object
    without the key, or ``ABSENT`` when such an object is refused. ``codec`` accepts it. ``omit`` leaves the key out
    of the JSON when the field equals ``missing``, so it needs one. ``null_is_missing`` reads null as a missing key;
    it needs ``missing`` too, and a codec that refuses null.

    Purpose: ``DeclarativeMessage`` derives its JSON and its checks from it, and ``check_service_reference.py`` the
    keys of the reference.
    """

    json_key: str
    codec: FieldCodec[Any]
    description: str
    missing: object = ABSENT
    omit: bool = False
    null_is_missing: bool = False

    def __post_init__(self) -> None:
        if not self.json_key or not self.description:
            raise ValueError("a message field has a JSON key and a description")
        if self.missing is ABSENT:
            if self.omit or self.null_is_missing:
                raise ValueError(f"{self.json_key}: omit and null_is_missing need the value of a missing key")
            return
        # An optional field left out of the JSON has None, also when its codec refuses a stored null.
        if self.missing is not None or not self.omit:
            self.codec.check(self.missing, self.json_key)

    def is_omitted(self, value: object) -> bool:
        """Whether the JSON leaves the key out for ``value``."""
        return self.omit and (value is None if self.missing is None else value == self.missing)

    def read(self, stored: Mapping[str, JsonValue]) -> object:
        """The value of the field in the JSON object ``stored``."""
        value = stored.get(self.json_key)
        if self.missing is not ABSENT and (self.json_key not in stored or (value is None and self.null_is_missing)):
            return copy.deepcopy(self.missing)
        decoded = self.codec.read(value, self.json_key)
        if self.json_key not in stored:
            # The codec took null, which says something else than a missing key.
            raise MessageError(f"{self.json_key} must be present: {self.codec.json_type}", key=self.json_key)
        return decoded

    def settle(self, value: object) -> object:
        """The value that a message holds for the constructor argument ``value``; ``MessageError`` for a value that the
        field refuses. None is the value of an optional field left out of the JSON, also when its codec refuses it."""
        if value is None and self.is_omitted(value):
            return None
        self.codec.check(value, self.json_key)
        return self.codec.settle(value)


FIELD_DECLARATION = "reef_message_field"


@overload
def message_field(
    json_key: str,
    codec: FieldCodec[ValueT],
    description: str,
    *,
    missing: ValueT | Absent = ABSENT,
    null_is_missing: bool = False,
) -> ValueT: ...


@overload
def message_field(
    json_key: str,
    codec: FieldCodec[ValueT],
    description: str,
    *,
    default: ValueT,
    omit_default: bool = False,
    null_is_missing: bool = False,
    key_required: bool = False,
) -> ValueT: ...


@overload
def message_field(
    json_key: str, codec: FieldCodec[ValueT], description: str, *, default: None, omit_default: Literal[True]
) -> ValueT | None: ...


def message_field(
    json_key: str,
    codec: FieldCodec[Any],
    description: str,
    *,
    default: object = ABSENT,
    missing: object = ABSENT,
    omit_default: bool = False,
    null_is_missing: bool = False,
    key_required: bool = False,
) -> Any:
    """Declare one field of a ``DeclarativeMessage``: its JSON key, its codec and its text in the service reference.

    ``default`` is the value of the field when the caller of the constructor or the JSON leaves it out. ``missing``
    is for JSON alone: the constructor still requires the field. With neither, both require it. ``omit_default``
    leaves the key out of the JSON when the field equals ``default``. ``null_is_missing`` reads null as a missing key.
    ``key_required`` refuses JSON without the key although the constructor has a default.
    """
    # The caller can change its object later. The declaration keeps the value of now.
    default, missing = copy.deepcopy(default), copy.deepcopy(missing)
    declaration = FieldDeclaration(
        json_key,
        codec,
        description,
        missing=ABSENT if key_required else missing if default is ABSENT else default,
        omit=omit_default,
        null_is_missing=null_is_missing,
    )
    metadata = {FIELD_DECLARATION: declaration}
    if default is ABSENT:
        return dataclasses.field(metadata=metadata)
    # A wrong default fails here, also one that ``missing`` does not hold.
    declaration.settle(default)
    # A copy for each message, so that no two share a mutable default.
    return dataclasses.field(default_factory=lambda: copy.deepcopy(default), metadata=metadata)


@dataclass(frozen=True)
class MessageField:
    """One field of a message type: the Python ``name`` of the attribute, and its ``declaration``."""

    name: str
    declaration: FieldDeclaration


@cache
def declared_fields(message: type[DeclarativeMessage]) -> tuple[MessageField, ...]:
    """The fields of a message type, in the order of the JSON; ``TypeError`` for a field that is no ``message_field``
    and for a JSON key that the type declares twice."""
    if not dataclasses.is_dataclass(message):
        raise TypeError(f"{message.__name__} is not a dataclass")
    fields: list[MessageField] = []
    keys = set(message.constants)
    for item in dataclasses.fields(message):
        declaration = item.metadata.get(FIELD_DECLARATION)
        if not isinstance(declaration, FieldDeclaration):
            raise TypeError(f"{message.__name__}.{item.name} is not a message_field")
        if declaration.json_key in keys:
            raise TypeError(f"{message.__name__} declares the JSON key {declaration.json_key} twice")
        keys.add(declaration.json_key)
        fields.append(MessageField(item.name, declaration))
    return tuple(fields)


@dataclass_transform(frozen_default=True, field_specifiers=(message_field,))
class DeclarativeMessage(Message):
    """A message whose constructor, checks, ``to_json`` and ``from_json`` come from its ``message_field`` declarations.

    Each subclass is a frozen dataclass without a decorator, and each of its fields is a ``message_field``; the class
    statement fails otherwise. ``constants`` are the keys whose value is the same in each message of the type, such as
    ``{"check": "job"}``: the JSON starts with them, and ``from_json`` refuses another value. ``retired`` are keys that
    an earlier Reef wrote and that this one drops on purpose, so ``unknown_keys`` leaves them out. A type with a rule
    about several fields overrides ``check_values``.
    """

    constants: ClassVar[Mapping[str, str | bool]] = MappingProxyType({})
    retired: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(
        cls, constants: Mapping[str, str | bool] | None = None, retired: Iterable[str] = (), **kwargs: object
    ) -> None:
        super().__init_subclass__(**kwargs)
        if "__post_init__" in cls.__dict__:
            raise TypeError(f"{cls.__name__} overrides check_values, not __post_init__, which checks its fields")
        dataclass(frozen=True)(cls)
        if constants is not None:
            cls.constants = MappingProxyType(dict(constants))
        cls.retired = cls.retired | frozenset(retired)
        # Refuse a wrong declaration in the class statement, not at the first message.
        declared_fields(cls)

    def __post_init__(self) -> None:
        for field in declared_fields(type(self)):
            value = getattr(self, field.name)
            settled = field.declaration.settle(value)
            if settled is not value:
                object.__setattr__(self, field.name, settled)
        self.check_values()

    def check_values(self) -> None:
        """Raise ``MessageError`` when the values of the fields do not fit together. Each field is valid by itself."""
        return

    def to_json(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {**self.constants}
        for field in declared_fields(type(self)):
            value = getattr(self, field.name)
            if not field.declaration.is_omitted(value):
                payload[field.declaration.json_key] = field.declaration.codec.write(value)
        return payload

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        stored = stored_object(value, cls.__name__)
        for key, constant in cls.constants.items():
            found = stored.get(key)
            if type(found) is not type(constant) or found != constant:
                raise MessageError(f"{key} must be {json.dumps(constant)}", key=key)
        return cls(**{field.name: field.declaration.read(stored) for field in declared_fields(cls)})

    @classmethod
    def unknown_keys(cls, value: Mapping[str, JsonValue]) -> tuple[str, ...]:
        codecs = {field.declaration.json_key: field.declaration.codec for field in declared_fields(cls)}
        unknown = sorted(value.keys() - codecs.keys() - cls.constants.keys() - cls.retired)
        nested_keys = (
            f"{key}.{path}" for key, codec in codecs.items() if key in value for path in codec.unknown_keys(value[key])
        )
        return (*unknown, *nested_keys)

    @classmethod
    def reference_keys(cls) -> tuple[ReferenceKey, ...]:
        constants = (
            (key, "boolean" if isinstance(value, bool) else "string", f"always ``{json.dumps(value)}``.")
            for key, value in cls.constants.items()
        )
        declared = (field.declaration for field in declared_fields(cls))
        return (*constants, *((field.json_key, field.codec.json_type, field.description) for field in declared))


MessageT = TypeVar("MessageT", bound=Message)


class NestedMessageCodec(TypeCodec[MessageT]):
    """A JSON object that is the JSON of a message of another type."""

    def decode(self, value: object) -> MessageT:
        if not isinstance(value, Mapping):
            raise MessageError("it must be a JSON object")
        return self.value_type.from_json(value)

    def unknown_keys(self, value: object) -> tuple[str, ...]:
        return self.value_type.unknown_keys(value) if isinstance(value, Mapping) else ()

    def write(self, value: MessageT) -> JsonValue:
        return value.to_json()


def nested(message: type[MessageT]) -> FieldCodec[MessageT]:
    """The JSON object of one ``message``."""
    article = "an" if message.__name__[0] in "AEIOU" else "a"
    return NestedMessageCodec(message, f"object, {article} ``{message.__name__}``")


__all__ = [
    "DeclarativeMessage",
    "EmptyMessage",
    "Message",
    "ReferenceKey",
    "declared_fields",
    "message_field",
    "nested",
    "read_bool",
    "read_int",
    "read_number",
    "read_object",
    "read_optional_int",
    "read_optional_number",
    "read_optional_object",
    "read_optional_text",
    "read_string",
    "read_text",
    "read_text_map",
    "read_texts",
    "stored_object",
]

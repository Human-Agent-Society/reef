"""Typed service messages and field readers for queue payloads, results and progress."""

from __future__ import annotations

import copy
import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from reef.protocol.base import JsonValue, MessageError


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


MESSAGE_FIELD_METADATA = "reef_message_field"
MESSAGE_FIELD_KINDS = frozenset(
    {
        "text",
        "optional_text",
        "string",
        "optional_string",
        "bool",
        "int",
        "optional_int",
        "number",
        "optional_number",
        "object",
        "optional_object",
        "texts",
        "text_map",
    }
)


@dataclass(frozen=True)
class MessageFieldSpec:
    """Wire specification stored on a ``DeclarativeMessage`` dataclass field.

    Values: ``attr`` is the Python field name; ``json_key`` is the non-empty JSON member name; ``kind`` is one of
    ``MESSAGE_FIELD_KINDS``; ``minimum`` bounds ``int`` and ``optional_int``; ``has_default`` says whether a missing
    key falls back to ``default`` or ``default_factory()``; ``omit_none`` and ``omit_default`` control ``to_json()``;
    ``doc_type`` and ``description`` feed the service reference generator when both are non-empty.
    """

    attr: str
    json_key: str
    kind: str
    minimum: int = 0
    has_default: bool = False
    default: Any = None
    omit_none: bool = False
    omit_default: bool = False
    doc_type: str = ""
    description: str = ""

    def default_value(self) -> Any:
        """Return a fresh copy of the default value for this field."""
        return copy.deepcopy(self.default)


def message_field(
    json_key: str,
    *,
    kind: str,
    minimum: int = 0,
    default: Any = dataclasses.MISSING,
    default_factory: Any = dataclasses.MISSING,
    omit_none: bool = False,
    omit_default: bool = False,
    doc_type: str = "",
    description: str = "",
) -> Any:
    """Declare a ``DeclarativeMessage`` field's JSON key, reader kind, default, and reference docs once."""
    if not isinstance(json_key, str) or not json_key:
        raise ValueError(f"json_key must be a non-empty string, got {json_key!r}")
    if kind not in MESSAGE_FIELD_KINDS:
        raise ValueError(f"kind must be one of {sorted(MESSAGE_FIELD_KINDS)}, got {kind!r}")
    if isinstance(minimum, bool) or not isinstance(minimum, int):
        raise ValueError(f"minimum must be an integer, got {minimum!r}")
    if not isinstance(omit_none, bool) or not isinstance(omit_default, bool):
        raise TypeError("omit_none and omit_default must be booleans")
    if default is not dataclasses.MISSING and default_factory is not dataclasses.MISSING:
        raise ValueError("cannot specify both default and default_factory")
    has_default = default is not dataclasses.MISSING or default_factory is not dataclasses.MISSING
    default_snapshot = (
        None
        if not has_default
        else (default_factory() if default_factory is not dataclasses.MISSING else copy.deepcopy(default))
    )
    spec = MessageFieldSpec(
        attr="",
        json_key=json_key,
        kind=kind,
        minimum=minimum,
        has_default=has_default,
        default=default_snapshot,
        omit_none=omit_none,
        omit_default=omit_default,
        doc_type=doc_type,
        description=description,
    )
    return dataclasses.field(
        default=default,
        default_factory=default_factory,
        metadata={MESSAGE_FIELD_METADATA: spec},
    )


def message_field_specs(cls: type[Message]) -> tuple[MessageFieldSpec, ...]:
    """Return the declared ``MessageFieldSpec`` entries for dataclass message ``cls``."""
    if not dataclasses.is_dataclass(cls):
        return ()
    specs: list[MessageFieldSpec] = []
    for item in dataclasses.fields(cls):
        raw = item.metadata.get(MESSAGE_FIELD_METADATA)
        if isinstance(raw, MessageFieldSpec):
            specs.append(dataclasses.replace(raw, attr=item.name))
    return tuple(specs)


def _read_declared_field(value: Mapping[str, JsonValue], spec: MessageFieldSpec) -> Any:
    key = spec.json_key
    default = spec.default_value() if spec.has_default else None
    kind = spec.kind
    if kind == "text":
        return read_text(value, key)
    if kind == "optional_text":
        return read_optional_text(value, key)
    if kind == "string":
        return read_string(value, key, default if spec.has_default else None)
    if kind == "optional_string":
        return read_optional_string(value, key)
    if kind == "bool":
        return read_bool(value, key, default if spec.has_default else None)
    if kind == "int":
        return read_int(value, key, minimum=spec.minimum, default=default if spec.has_default else None)
    if kind == "optional_int":
        return read_optional_int(value, key, minimum=spec.minimum)
    if kind == "number":
        return read_number(value, key, default if spec.has_default else None)
    if kind == "optional_number":
        return read_optional_number(value, key)
    if kind == "object":
        return read_object(value, key, default if spec.has_default else None)
    if kind == "optional_object":
        return read_optional_object(value, key)
    if kind == "texts":
        return read_texts(value, key, default if spec.has_default else None)
    if kind == "text_map":
        return read_text_map(value, key)
    raise ValueError(f"unsupported message field kind {kind!r}")


def _encode_declared_value(raw: Any, spec: MessageFieldSpec) -> JsonValue:
    if raw is None:
        return None
    if spec.kind == "texts":
        if not isinstance(raw, tuple):
            raise MessageError(f"{spec.json_key} must be a list of non-empty strings", key=spec.json_key)
        return list(raw)
    if spec.kind in ("object", "optional_object", "text_map"):
        if not isinstance(raw, Mapping):
            raise MessageError(f"{spec.json_key} must be a JSON object", key=spec.json_key)
        return dict(raw)
    return raw


class DeclarativeMessage(Message):
    """A ``Message`` dataclass whose validation, ``to_json``, and ``from_json`` come from ``message_field`` specs."""

    def __post_init__(self) -> None:
        for spec in message_field_specs(type(self)):
            encoded = _encode_declared_value(getattr(self, spec.attr), spec)
            _read_declared_field({spec.json_key: encoded}, spec)

    def to_json(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {}
        for spec in message_field_specs(type(self)):
            raw = getattr(self, spec.attr)
            if spec.omit_none and raw is None:
                continue
            if spec.omit_default and spec.has_default and raw == spec.default_value():
                continue
            payload[spec.json_key] = _encode_declared_value(raw, spec)
        return payload

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        stored = stored_object(value, cls.__name__)
        kwargs = {spec.attr: _read_declared_field(stored, spec) for spec in message_field_specs(cls)}
        return cls(**kwargs)


__all__ = [
    "MESSAGE_FIELD_KINDS",
    "MESSAGE_FIELD_METADATA",
    "DeclarativeMessage",
    "EmptyMessage",
    "Message",
    "MessageError",
    "MessageFieldSpec",
    "message_field",
    "message_field_specs",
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

"""Typed service messages and field readers for queue payloads, results and progress."""

from __future__ import annotations

import copy
import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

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


MESSAGE_FIELD_DEFAULT_MODES = frozenset({"none", "value", "factory"})


@dataclass(frozen=True)
class MessageFieldSpec:
    """Wire specification stored on a ``DeclarativeMessage`` dataclass field.

    Membership invariants (checked at construction):

    - ``attr`` is a string (empty only before ``message_field_specs`` binds it to the dataclass field name).
    - ``json_key`` is a non-empty string.
    - ``kind`` is one of ``MESSAGE_FIELD_KINDS``.
    - ``minimum`` is an integer (not ``bool``); it must be ``0`` unless ``kind`` is ``int`` or ``optional_int``.
    - ``omit_none`` and ``omit_default`` are booleans.
    - ``omit_none`` may be true only for optional kinds (``optional_*``) when ``default_mode`` is ``"none"`` or
      ``default_mode`` is ``"value"`` with ``default is None``.
    - ``default_mode`` is ``"none"``, ``"value"``, or ``"factory"``.
    - ``omit_default`` may be true only when ``default_mode`` is ``"value"``.
    - When ``default_mode`` is ``"none"`` or ``"factory"``, ``default`` must be ``None`` (a factory lives on the
      dataclass field's ``default_factory`` and runs only when a missing key is constructed or decoded).
    - When ``default_mode`` is ``"value"``, ``default`` must satisfy ``kind`` and ``minimum`` (using the same encoding
      and validation as ``DeclarativeMessage``).
    - ``doc_type`` and ``description`` are strings; both must be non-empty to feed the service reference generator.

    Purpose: ``message_field`` attaches it to a dataclass field; ``DeclarativeMessage`` and
    ``check_service_reference.py`` read it via ``message_field_specs``.
    """

    attr: str
    json_key: str
    kind: str
    minimum: int = 0
    default_mode: Literal["none", "value", "factory"] = "none"
    default: Any = None
    omit_none: bool = False
    omit_default: bool = False
    doc_type: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.attr, str):
            raise TypeError(f"attr must be a string, got {self.attr!r}")
        if not isinstance(self.json_key, str) or not self.json_key:
            raise ValueError(f"json_key must be a non-empty string, got {self.json_key!r}")
        if self.kind not in MESSAGE_FIELD_KINDS:
            raise ValueError(f"kind must be one of {sorted(MESSAGE_FIELD_KINDS)}, got {self.kind!r}")
        if isinstance(self.minimum, bool) or not isinstance(self.minimum, int):
            raise ValueError(f"minimum must be an integer, got {self.minimum!r}")
        if self.kind not in ("int", "optional_int") and self.minimum != 0:
            raise ValueError(f"minimum applies only to int and optional_int fields, got {self.minimum!r}")
        if self.default_mode not in MESSAGE_FIELD_DEFAULT_MODES:
            raise ValueError(
                f"default_mode must be one of {sorted(MESSAGE_FIELD_DEFAULT_MODES)}, got {self.default_mode!r}"
            )
        if not isinstance(self.omit_none, bool) or not isinstance(self.omit_default, bool):
            raise TypeError("omit_none and omit_default must be booleans")
        if not isinstance(self.doc_type, str) or not isinstance(self.description, str):
            raise TypeError("doc_type and description must be strings")
        if self.omit_none and not self.kind.startswith("optional_"):
            raise ValueError(f"omit_none applies only to optional kinds, got {self.kind!r}")
        if self.omit_none and (
            self.default_mode == "factory" or (self.default_mode == "value" and self.default is not None)
        ):
            raise ValueError("omit_none cannot be combined with a non-None default or default_factory")
        if self.omit_default and self.default_mode != "value":
            raise ValueError("omit_default requires a static default value (default_mode='value')")
        if self.default_mode != "value":
            if self.default is not None:
                raise ValueError("default must be None unless default_mode is 'value'")
        else:
            try:
                encoded = encode_declared_value(self.default, self.json_key, self.kind)
                read_declared_value({self.json_key: encoded}, self.json_key, self.kind, self.minimum)
            except MessageError as exc:
                raise ValueError(f"invalid default for {self.json_key!r}: {exc}") from exc

    @property
    def has_default(self) -> bool:
        """Whether a missing JSON key falls back to a declared default value or factory."""
        return self.default_mode != "none"

    def default_value(self) -> Any:
        """Return a deep copy of the static default value.

        Raises ``ValueError`` when ``default_mode`` is not ``"value"``.
        """
        if self.default_mode != "value":
            raise ValueError(f"field {self.json_key!r} has no static default value")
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
    if default is not dataclasses.MISSING and default_factory is not dataclasses.MISSING:
        raise ValueError("cannot specify both default and default_factory")
    if default_factory is not dataclasses.MISSING and not callable(default_factory):
        raise TypeError("default_factory must be callable")
    default_mode: Literal["none", "value", "factory"] = "none"
    default_snapshot: Any = None
    if default_factory is not dataclasses.MISSING:
        default_mode = "factory"
    elif default is not dataclasses.MISSING:
        default_mode = "value"
        default_snapshot = copy.deepcopy(default)
    spec = MessageFieldSpec(
        attr="",
        json_key=json_key,
        kind=kind,
        minimum=minimum,
        default_mode=default_mode,
        default=default_snapshot,
        omit_none=omit_none,
        omit_default=omit_default,
        doc_type=doc_type,
        description=description,
    )
    if default_mode == "value":
        return dataclasses.field(
            default_factory=spec.default_value,
            metadata={MESSAGE_FIELD_METADATA: spec},
        )
    return dataclasses.field(
        default=default,
        default_factory=default_factory,
        metadata={MESSAGE_FIELD_METADATA: spec},
    )


def declared_message_fields(cls: type[Message]) -> tuple[tuple[dataclasses.Field[Any], MessageFieldSpec], ...]:
    """Return ``(dataclass_field, spec)`` pairs for dataclass message ``cls``."""
    if not dataclasses.is_dataclass(cls):
        return ()
    pairs: list[tuple[dataclasses.Field[Any], MessageFieldSpec]] = []
    seen_keys: dict[str, str] = {}
    for item in dataclasses.fields(cls):
        raw = item.metadata.get(MESSAGE_FIELD_METADATA)
        if isinstance(raw, MessageFieldSpec):
            if raw.json_key in seen_keys:
                raise ValueError(
                    f"duplicate json_key {raw.json_key!r} on fields {seen_keys[raw.json_key]!r} and {item.name!r}"
                )
            seen_keys[raw.json_key] = item.name
            if raw.default_mode == "factory" and item.default_factory is dataclasses.MISSING:
                raise ValueError(f"field {item.name!r} declares default_mode='factory' without a dataclass factory")
            pairs.append((item, dataclasses.replace(raw, attr=item.name)))
    return tuple(pairs)


def message_field_specs(cls: type[Message]) -> tuple[MessageFieldSpec, ...]:
    """Return the declared ``MessageFieldSpec`` entries for dataclass message ``cls``."""
    return tuple(spec for _, spec in declared_message_fields(cls))


def read_declared_value(value: Mapping[str, JsonValue], key: str, kind: str, minimum: int) -> Any:
    """Read and validate the value at ``key`` according to ``kind`` and ``minimum`` without applying defaults."""
    if kind == "text":
        return read_text(value, key)
    if kind == "optional_text":
        return read_optional_text(value, key)
    if kind == "string":
        return read_string(value, key)
    if kind == "optional_string":
        return read_optional_string(value, key)
    if kind == "bool":
        return read_bool(value, key)
    if kind == "int":
        return read_int(value, key, minimum=minimum)
    if kind == "optional_int":
        return read_optional_int(value, key, minimum=minimum)
    if kind == "number":
        return read_number(value, key)
    if kind == "optional_number":
        return read_optional_number(value, key)
    if kind == "object":
        return read_object(value, key)
    if kind == "optional_object":
        return read_optional_object(value, key)
    if kind == "texts":
        return read_texts(value, key)
    if kind == "text_map":
        return read_text_map(value, key)
    raise ValueError(f"unsupported message field kind {kind!r}")


def resolve_field_default(item: dataclasses.Field[Any], spec: MessageFieldSpec) -> Any:
    """Return a fresh default value for a declared dataclass field."""
    if spec.default_mode == "factory":
        if item.default_factory is dataclasses.MISSING:
            raise ValueError(f"field {spec.json_key!r} declares default_mode='factory' without a dataclass factory")
        return item.default_factory()
    if spec.default_mode == "value":
        return spec.default_value()
    raise ValueError(f"field {spec.json_key!r} has no default value")


def encode_declared_value(raw: Any, json_key: str, kind: str) -> JsonValue:
    """Encode a Python field value to its JSON representation for ``kind``."""
    if raw is None:
        return None
    if kind == "texts":
        if not isinstance(raw, tuple):
            raise MessageError(f"{json_key} must be a list of non-empty strings", key=json_key)
        return list(raw)
    if kind in ("object", "optional_object", "text_map"):
        if not isinstance(raw, Mapping):
            raise MessageError(f"{json_key} must be a JSON object", key=json_key)
        return dict(raw)
    return raw


class DeclarativeMessage(Message):
    """A ``Message`` dataclass whose validation, ``to_json``, and ``from_json`` come from ``message_field`` specs."""

    def __post_init__(self) -> None:
        for spec in message_field_specs(type(self)):
            encoded = encode_declared_value(getattr(self, spec.attr), spec.json_key, spec.kind)
            read_declared_value({spec.json_key: encoded}, spec.json_key, spec.kind, spec.minimum)

    def to_json(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {}
        for _, spec in declared_message_fields(type(self)):
            raw = getattr(self, spec.attr)
            if spec.omit_none and raw is None:
                continue
            if spec.omit_default and raw == spec.default_value():
                continue
            payload[spec.json_key] = encode_declared_value(raw, spec.json_key, spec.kind)
        return payload

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        stored = stored_object(value, cls.__name__)
        kwargs: dict[str, Any] = {}
        for item, spec in declared_message_fields(cls):
            if spec.json_key not in stored and spec.has_default:
                kwargs[spec.attr] = resolve_field_default(item, spec)
            else:
                kwargs[spec.attr] = read_declared_value(stored, spec.json_key, spec.kind, spec.minimum)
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

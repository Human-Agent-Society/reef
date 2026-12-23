"""SGLang option values converted to the types their ``ServerArgs`` or ``RouterArgs`` fields declare."""

from __future__ import annotations

import types
import typing
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

_NONE = type(None)
_PRIMITIVES = {"bool": bool, "float": float, "int": int, "str": str}


def option_field_types(args_class: type) -> dict[str, Any]:
    """The declared type of every argument ``args_class`` accepts, by its underscore name."""
    try:
        hints: Mapping[str, Any] = typing.get_type_hints(args_class)
    except Exception:
        # SGLang resolves its own annotations lazily; an unresolvable one must not stop a start.
        hints = {}
    if is_dataclass(args_class):
        return {item.name: _resolve(hints.get(item.name, item.type)) for item in fields(args_class)}
    # SGLang 0.5.21 represents its arguments as a msgspec Struct, which names its own fields.
    # A field whose annotation does not resolve stays untyped (`Any`) rather than being
    # dropped: a caller that already filtered by name must keep the configured value.
    names = getattr(args_class, "__struct_fields__", ())
    return {name: _resolve(hints.get(name, Any)) for name in names}


def coerce_option_values(options: Mapping[str, Any], field_types: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    """``options`` with each value converted to its field's declared type.

    A configuration quotes a number when its schema asks for a string, so ``"18944"`` reaches an
    ``int`` field as text and the engine fails after it starts. A value the field cannot accept
    raises ``ValueError`` naming the option and ``source`` instead.
    """
    return {key: _coerce(key, value, field_types[key], source) for key, value in options.items() if key in field_types}


def _resolve(annotation: Any) -> Any:
    """``annotation`` with a string naming a primitive resolved to that type."""
    return _PRIMITIVES.get(annotation.strip(), annotation) if isinstance(annotation, str) else annotation


def _allows_none(annotation: Any) -> bool:
    """True when ``annotation`` explicitly admits ``None`` (``X | None`` / ``Optional[X]``)."""
    annotation = _resolve(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        return any(item is _NONE for item in typing.get_args(annotation))
    return False


def _declared(annotation: Any) -> Any:
    """``X`` for ``X | None`` and ``Optional[X]``, otherwise ``annotation``."""
    annotation = _resolve(annotation)
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        members = [item for item in typing.get_args(annotation) if item is not _NONE]
        if len(members) == 1:
            return _resolve(members[0])
    return annotation


def _coerce(key: str, value: Any, annotation: Any, source: str) -> Any:
    if value is None and _allows_none(annotation):
        return None
    declared = _declared(annotation)
    if declared is bool:
        return _coerce_bool(key, value, source)
    if declared is int:
        return _coerce_int(key, value, source)
    if declared is float:
        return _coerce_float(key, value, source)
    return value


def _coerce_bool(key: str, value: Any, source: str) -> Any:
    if isinstance(value, bool) or not isinstance(value, str):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "on", "true", "yes"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{source} reads option {key!r} as a boolean, and its value {value!r} is not one")


def _coerce_int(key: str, value: Any, source: str) -> Any:
    if isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        try:
            return int(value, 10)
        except ValueError:
            pass
    elif isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{source} reads option {key!r} as an integer, and its value {value!r} is not one")


def _coerce_float(key: str, value: Any, source: str) -> Any:
    if isinstance(value, (bool, float)):
        return value
    if isinstance(value, (int, str)):
        try:
            return float(value)
        except (ValueError, OverflowError):
            pass
    raise ValueError(f"{source} reads option {key!r} as a number, and its value {value!r} is not one")



def validate_option_types(options: Mapping[str, Any], args_class_getter, *, source: str) -> None:
    """Raise ``ValueError`` when any configured value cannot be its declared type.

    Called while configuration loads, before allocation or startup, so an
    invalid ``context-length: "18944MB"`` is reported without starting an engine
    or router. The argument class (SGLang's ``ServerArgs`` / RouterArgs) is
    imported lazily by ``args_class_getter``: a machine that only loads and
    validates configuration does not need the GPU runtime installed, and a
    missing module leaves validation to startup.
    """
    try:
        args_class = args_class_getter()
    except ImportError:
        return
    field_types = option_field_types(args_class)
    coerce_option_values(
        {key: value for key, value in options.items() if key in field_types},
        field_types,
        source=source,
    )


def _server_args():
    from sglang.srt.server_args import ServerArgs

    return ServerArgs


def _router_args():
    from sglang_router.launch_router import RouterArgs

    return RouterArgs


def validate_server_options(options: Mapping[str, Any]) -> None:
    """Validate ``options`` against SGLang's ``ServerArgs`` types, if loadable."""
    validate_option_types(options, _server_args, source="SGLang engine options")


def validate_router_options(options: Mapping[str, Any]) -> None:
    """Validate ``router_options`` against SGLang router's ``RouterArgs`` types, if loadable."""
    validate_option_types(options, _router_args, source="SGLang router options")


__all__ = ["coerce_option_values", "option_field_types", "validate_option_types", "validate_server_options", "validate_router_options"]

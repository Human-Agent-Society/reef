"""Checks of plain values that several modules read from stored or sent data."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any


def finite_json_number(text: str) -> float:
    """Decode a JSON number, refusing values that are not finite."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON number is not finite")
    return value


def reject_json_constant(name: str) -> float:
    """Refuse a JSON constant such as NaN or Infinity."""
    raise ValueError(f"JSON constant {name} is not allowed")


def finite_json(text: str | bytes) -> object:
    """Decode one JSON value as ``json.loads`` does, refusing NaN and infinite numbers with ``ValueError``.

    JSON has no such numbers: ``json.loads`` takes them, and another reader refuses the whole document that they are
    written back to.
    """
    return json.loads(text, parse_float=finite_json_number, parse_constant=reject_json_constant)


def strict_json_object(data: bytes | str) -> dict[str, object]:
    """Decode one JSON object, refusing repeated keys and non-finite numbers.

    Raises:
        ValueError: The data is not such an object, is not valid text, or nests too deeply to decode.
    """

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON object repeats a key")
        return result

    try:
        value = json.loads(
            data,
            object_pairs_hook=unique_object,
            parse_float=finite_json_number,
            parse_constant=reject_json_constant,
        )
    except RecursionError as exc:
        raise ValueError("JSON nests too deeply") from exc
    if not isinstance(value, dict):
        raise ValueError("JSON value is not an object")
    return value


def check_finite_numbers(value: object, name: str) -> None:
    """Raise ``ValueError`` naming ``name`` when a number anywhere in ``value`` is NaN or infinite."""
    pending = [value]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"{name} must contain only finite numbers, got {item!r}")
        elif isinstance(item, Mapping):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(item)


def check_no_nul(value: object, name: str) -> None:
    """Raise ``ValueError`` naming ``name`` when a string or object key anywhere in ``value`` holds a NUL."""
    pending = [value]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if "\0" in item:
                raise ValueError(f"{name} must not contain a NUL character")
        elif isinstance(item, Mapping):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(item)


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` with ``overlay`` merged in: nested objects merge key by key, every other value of ``overlay`` wins."""
    merged = dict(base)
    for key, value in overlay.items():
        below = merged.get(key)
        merged[key] = deep_merge(below, value) if isinstance(below, Mapping) and isinstance(value, Mapping) else value
    return merged


__all__ = [
    "check_finite_numbers",
    "check_no_nul",
    "deep_merge",
    "finite_json",
    "finite_json_number",
    "reject_json_constant",
    "strict_json_object",
]

"""JSON values shared by recipe inputs, operation replies and final run results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from reef.protocol.base import JsonValue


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


@dataclass(frozen=True)
class RunResult:
    """The JSON value returned by a completed recipe, including a return of None."""

    value: JsonValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", json_copy(self.value))

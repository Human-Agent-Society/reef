"""The committed state of one trainer and its public view during a Control handoff."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.protocol.base import JsonValue
from reef.protocol.message import MessageError, read_bool, read_int, read_object, read_text
from reef.protocol.recipe.result import object_copy


def check_digest(value: str, key: str) -> None:
    """Check the identity of a mounted recipe in a snapshot or command."""
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise MessageError(f"{key} must be a lowercase SHA-256 digest", key=key)


@dataclass(frozen=True)
class RecipeRevision:
    """The committed public state of a trainer, independent of its current lease.

    The version is a nonnegative integer. The timestamp is the finite Unix time
    of the last change in seconds. The digest identifies the mounted recipe.
    Control writes these fields alongside its private epoch. Data reads only
    these fields when preparing a public snapshot.
    """

    version: int
    updated_at: float
    state: dict[str, JsonValue]
    recipe_sha256: str

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version < 0:
            raise MessageError("version must be a nonnegative integer", key="version")
        if type(self.updated_at) is not int and not (
            isinstance(self.updated_at, float) and math.isfinite(self.updated_at)
        ):
            raise MessageError("updated_at must be finite Unix seconds", key="updated_at")
        check_digest(self.recipe_sha256, "recipe_sha256")
        object.__setattr__(self, "state", object_copy(self.state))

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "version": self.version,
            "updated_at": self.updated_at,
            "state": object_copy(self.state),
            "recipe_sha256": self.recipe_sha256,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        updated_at = value.get("updated_at")
        if not isinstance(updated_at, (int, float)):
            raise MessageError("updated_at must be finite Unix seconds", key="updated_at")
        return cls(
            read_int(value, "version"),
            updated_at,
            read_object(value, "state"),
            read_text(value, "recipe_sha256"),
        )


@dataclass(frozen=True)
class RecipeSnapshot:
    """A revision and whether its publishing lease is absent, expired or replaced at read time.

    Data answers the snapshot route with these fields. Clients can still read a stale revision.
    """

    revision: RecipeRevision
    stale: bool

    def __post_init__(self) -> None:
        if not isinstance(self.revision, RecipeRevision) or not isinstance(self.stale, bool):
            raise MessageError("a recipe snapshot requires a revision and a boolean stale flag")

    def to_json(self) -> dict[str, JsonValue]:
        return {**self.revision.to_json(), "stale": self.stale}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(RecipeRevision.from_json(value), read_bool(value, "stale"))

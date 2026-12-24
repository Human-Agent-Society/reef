"""Which trainer of a scenario of several components keeps its stores without a component name."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self


@dataclass(frozen=True)
class TrainerStores:
    """The key of each component's trainer in the stores of a scenario of several components.

    A trainer's key names its train counts, its consumed records and its task stores, and its training commits name
    it as their component. A scenario that one trainer trained before it had several keeps that trainer under the key
    ``""``, and the commits of that trainer name no component.

    Values: ``owner`` is the non-empty name of the component that owns each training commit and each training start that
    names no component, or None while that is unknown: an older Reef left data without a component, and nothing tells
    whose it is. Then no trainer reads that data, and each trainer has its name as the key. ``key`` is the key of the
    owner's trainer: ``""``, or ``owner`` for a scenario whose trainers all had names. The key of any other component is
    its name (``key_of``).

    Purpose: control decides the value once for each scenario
    (``reef.control.scenario.factory_recovery.decided_trainer_stores``) and stores it
    (``ScenarioStorage.keep_trainer_stores``). It stores no value with an unknown owner. Every later load reads it, so
    the mount of a recipe, or a training backend that goes and comes back, gives no trainer the stores of another one.
    """

    owner: str | None
    key: str = ""

    def __post_init__(self) -> None:
        if self.owner is not None and (not isinstance(self.owner, str) or not self.owner):
            raise ValueError("owner must be a non-empty component name or None")
        if self.key != "" and self.key != self.owner:
            raise ValueError("key must be empty or the owner's name")

    def key_of(self, component: str) -> str:
        """The key of the trainer of ``component``."""
        return self.key if component == self.owner else component

    def to_json(self) -> dict[str, str | None]:
        return {"owner": self.owner, "key": self.key}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Self:
        """The value that ``to_json`` wrote; ``KeyError`` or ``ValueError`` for another one."""
        return cls(value["owner"], value["key"])


__all__ = ["TrainerStores"]

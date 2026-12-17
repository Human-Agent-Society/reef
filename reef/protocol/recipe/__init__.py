"""The recipe protocol. A recipe exports async run(inputs) and awaits call(operation, **request).

A run starts with a JSON object. Each suspension yields one Step, RunRecipe or command wait.
Control saves the request before dispatch, then resumes the program with a JSON
reply. A normal return finishes the run with a JSON value. No scheduler, service
client or backend is needed to construct or inspect a call.

``call`` encodes suspended actions and completed history entries.
``commands`` defines direct and queued commands, submissions and status replies.
``snapshot`` defines the revision Control commits and the snapshot Data serves.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from reef.protocol.base import JsonValue, require_text
from reef.protocol.recipe.call import (
    Action,
    Await,
    HistoryEntry,
    RunRecipe,
    Step,
    StepKind,
    action_from_json,
    action_json,
    call,
)
from reef.protocol.recipe.commands import (
    CommandReply,
    CommandStatus,
    CommandSubmission,
    DirectCommand,
    RecipeCommand,
    RecipeCommandResult,
)
from reef.protocol.recipe.result import RunResult, json_copy, object_copy
from reef.protocol.recipe.snapshot import RecipeRevision, RecipeSnapshot

VERSION = "reef.recipe/v1"


@dataclass(frozen=True)
class Entry:
    """A trusted module:run function or a configured module:Class.run method.

    A catalog stores the protocol version and entrypoint. Only a bound method
    can have constructor config. The caller supplies data separately at start.
    """

    entrypoint: str
    config: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        module, _, target = require_text(self.entrypoint, "entrypoint").partition(":")
        if not all(part.isidentifier() for part in module.split(".")) or not (
            target == "run" or (target.endswith(".run") and target[:-4].isidentifier())
        ):
            raise ValueError("entrypoint must be module:run or module:Class.run")
        if target == "run" and self.config:
            raise ValueError("supply function inputs at run time")
        object.__setattr__(self, "config", object_copy(self.config))

    @classmethod
    def from_json(cls, value: object) -> Self:
        if not isinstance(value, Mapping) or value.get("protocol") != VERSION:
            raise ValueError(f"a recipe requires protocol {VERSION} and an entrypoint")
        if value.keys() - {"protocol", "entrypoint", "config"}:
            raise ValueError("a recipe takes protocol, entrypoint and optional config")
        return cls(require_text(value.get("entrypoint"), "entrypoint"), value.get("config", {}))

    def to_json(self) -> dict[str, JsonValue]:
        """Encode the versioned catalog entry, omitting an empty constructor config."""
        entry: dict[str, JsonValue] = {"protocol": VERSION, "entrypoint": self.entrypoint}
        if self.config:
            entry["config"] = object_copy(self.config)
        return entry

    @property
    def binding(self) -> str | None:
        """The class to configure, or None for a module function."""
        if self.entrypoint.endswith(".run"):
            return self.entrypoint.removesuffix(".run")
        return None


__all__ = [
    "VERSION",
    "Action",
    "Await",
    "CommandReply",
    "CommandStatus",
    "CommandSubmission",
    "DirectCommand",
    "Entry",
    "HistoryEntry",
    "JsonValue",
    "RecipeCommand",
    "RecipeCommandResult",
    "RecipeRevision",
    "RecipeSnapshot",
    "RunRecipe",
    "RunResult",
    "Step",
    "StepKind",
    "action_from_json",
    "action_json",
    "call",
    "json_copy",
    "object_copy",
]

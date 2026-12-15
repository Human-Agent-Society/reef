"""Commands that Data accepts for the active Control instance to apply, in order within a scenario."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_int,
    read_object,
    read_optional_object,
    read_optional_text,
    read_text,
)
from reef.core.values import JsonValue
from reef.storage.coordination.contracts import QueueContract, WorkKind

RECIPE_COMMANDS = "recipe_commands"


@dataclass(frozen=True)
class RecipeCommand(Message):
    """A request to change the recipe state of one trainer at a specific revision.

    Data validates the request shape. Control checks both preconditions when it executes the command.
    The item ID identifies the request across retries.

    JSON keys:

    - ``command`` (string): the nonempty name of the command, without surrounding spaces.
    - ``arguments`` (object): the arguments for this command.
    - ``expected_version`` (integer): the nonnegative version of the snapshot that the client read.
    - ``expected_recipe_sha256`` (string): the mounted recipe's SHA-256 digest in lowercase hexadecimal.
    - ``component`` (string): the nonempty trainer name, without surrounding spaces. Omit for the only trainer.
    """

    command: str
    arguments: dict[str, JsonValue]
    expected_version: int
    expected_recipe_sha256: str
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command or self.command != self.command.strip():
            raise MessageError("command must be a nonempty name without surrounding spaces", key="command")
        if not isinstance(self.arguments, dict):
            raise MessageError("arguments must be an object", key="arguments")
        if type(self.expected_version) is not int or self.expected_version < 0:
            raise MessageError("expected_version must be a nonnegative integer", key="expected_version")
        if not isinstance(self.expected_recipe_sha256, str) or not re.fullmatch(
            "[0-9a-f]{64}", self.expected_recipe_sha256
        ):
            raise MessageError(
                "expected_recipe_sha256 must be a lowercase SHA-256 digest", key="expected_recipe_sha256"
            )
        if self.component is not None and (
            not isinstance(self.component, str) or not self.component or self.component != self.component.strip()
        ):
            raise MessageError("component must be a nonempty name without surrounding spaces", key="component")

    def to_json(self) -> dict[str, JsonValue]:
        value: dict[str, JsonValue] = {
            "command": self.command,
            "arguments": self.arguments,
            "expected_version": self.expected_version,
            "expected_recipe_sha256": self.expected_recipe_sha256,
        }
        if self.component is not None:
            value["component"] = self.component
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        unknown = set(value) - {"command", "arguments", "expected_version", "expected_recipe_sha256", "component"}
        if unknown:
            raise MessageError(f"unknown recipe command fields: {sorted(unknown)}")
        return cls(
            read_text(value, "command"),
            read_object(value, "arguments"),
            read_int(value, "expected_version"),
            read_text(value, "expected_recipe_sha256"),
            read_text(value, "component") if "component" in value else None,
        )


@dataclass(frozen=True)
class RecipeCommandResult(Message):
    """Control's decision on a queued command, for Data to return on a status read.

    Exactly one of ``result`` and ``error`` is present. A rejected command completes the work item.
    The queue records worker failures separately.

    JSON keys:

    - ``version`` (integer): the nonnegative snapshot version after the decision.
    - ``result`` (object): for an applied command, the nonempty scenario name and the recipe status object.
    - ``error`` (string): for a rejected command, the nonempty reason.
    """

    version: int
    result: dict[str, JsonValue] | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version < 0:
            raise MessageError("version must be a nonnegative integer", key="version")
        if (self.result is None) == (self.error is None):
            raise MessageError("a command decision needs exactly one of result and error")
        if self.result is not None:
            if not isinstance(self.result, dict) or set(self.result) != {"scenario", "status"}:
                raise MessageError("result must contain scenario and status", key="result")
            read_text(self.result, "scenario")
            read_object(self.result, "status")
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise MessageError("error must be nonempty text", key="error")

    def to_json(self) -> dict[str, JsonValue]:
        if self.result is None:
            return {"version": self.version, "error": self.error}
        return {"version": self.version, "result": self.result}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_int(value, "version"), read_optional_object(value, "result"), read_optional_text(value, "error")
        )


RECIPE_COMMAND = WorkKind(
    "recipe_command",
    "Apply one command to the selected trainer's recipe if the snapshot version and mounted recipe still match.",
    RecipeCommand,
    RecipeCommandResult,
    EmptyMessage,
)
RECIPE_COMMAND_CONTRACT = QueueContract(
    RECIPE_COMMANDS,
    "Commands accepted by Data and executed by Control in submission order within each scenario.",
    ("data",),
    ("control",),
    (RECIPE_COMMAND,),
)

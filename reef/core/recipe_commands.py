"""Commands, versioned snapshots and receipts for callers of the Reef recipe API."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Self, cast, get_args

from reef.protocol.base import JsonValue, object_copy, require_text
from reef.protocol.message import (
    Message,
    MessageError,
    read_bool,
    read_int,
    read_object,
    read_optional_object,
    read_optional_text,
    read_text,
)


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


UndecidedStatus = Literal["queued", "processing", "failed"]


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
        check_digest(self.expected_recipe_sha256, "expected_recipe_sha256")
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
            CommandReply.from_json(self.result)
        if self.error is not None and (not isinstance(self.error, str) or not self.error):
            raise MessageError("error must be nonempty text", key="error")

    def matches_scenario(self, scenario: str) -> bool:
        """A rejection names no scenario. An applied result must name the scenario of its command."""
        return self.result is None or self.result["scenario"] == scenario

    @classmethod
    def applied(cls, version: int, scenario: str, state: dict[str, JsonValue]) -> Self:
        """Build the same reply for the journal receipt and the queue acknowledgement."""
        return cls(version, result=CommandReply(scenario, {"procedure": state}).to_json())

    def to_json(self) -> dict[str, JsonValue]:
        if self.result is None:
            return {"version": self.version, "error": self.error}
        return {"version": self.version, "result": self.result}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_int(value, "version"), read_optional_object(value, "result"), read_optional_text(value, "error")
        )


@dataclass(frozen=True)
class DirectCommand:
    """A synchronous request to Control, without a revision or a retry key.

    The command and optional trainer name are nonempty strings. The existing
    route accepts an omitted arguments object and a null trainer name.
    """

    command: str
    arguments: dict[str, JsonValue] = field(default_factory=dict)
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command:
            raise ValueError("command must be a non-empty string")
        if not isinstance(self.arguments, dict):
            raise ValueError("arguments must be an object")
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("component must be a non-empty string")

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        unknown = sorted(set(value) - {"command", "arguments", "component"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}: expected command, arguments, component")
        return cls(
            read_text(value, "command"),
            read_object(value, "arguments") if "arguments" in value else {},
            read_optional_text(value, "component"),
        )

    def to_json(self) -> dict[str, JsonValue]:
        body: dict[str, JsonValue] = {"command": self.command, "arguments": self.arguments}
        if self.component is not None:
            body["component"] = self.component
        return body


@dataclass(frozen=True)
class CommandReply:
    """The synchronous reply and the result of an applied queued command.

    The scenario name is nonempty. The recipe defines the fields of its status object.
    """

    scenario: str
    status: dict[str, JsonValue]

    def __post_init__(self) -> None:
        if not isinstance(self.scenario, str) or not self.scenario:
            raise MessageError("scenario must be a non-empty string", key="scenario")
        if not isinstance(self.status, dict):
            raise MessageError("status must be a JSON object", key="status")

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        if not isinstance(value, dict) or set(value) != {"scenario", "status"}:
            raise MessageError("result must contain scenario and status", key="result")
        return cls(read_text(value, "scenario"), read_object(value, "status"))

    def to_json(self) -> dict[str, JsonValue]:
        return {"scenario": self.scenario, "status": self.status}


@dataclass(frozen=True)
class CommandSubmission:
    """The public request to queue a command or recover its receipt.

    A key has 1 to 256 characters without surrounding spaces. Only the payload
    enters the queue and its fingerprint. A true replay_only forbids new work.
    """

    payload: RecipeCommand
    idempotency_key: str
    replay_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.payload, RecipeCommand):
            raise ValueError("a submission requires a recipe command")
        if len(require_text(self.idempotency_key, "idempotency_key")) > 256:
            raise ValueError("idempotency_key must be at most 256 characters")
        if not isinstance(self.replay_only, bool):
            raise ValueError("replay_only must be a boolean")

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        fields = dict(value)
        key = read_text(fields, "idempotency_key")
        replay_only = read_bool(fields, "replay_only", False)
        fields.pop("idempotency_key")
        fields.pop("replay_only", None)
        return cls(RecipeCommand.from_json(fields), key, replay_only)

    def to_json(self) -> dict[str, JsonValue]:
        body = self.payload.to_json()
        body["idempotency_key"] = self.idempotency_key
        if self.replay_only:
            body["replay_only"] = True
        return body


@dataclass(frozen=True)
class CommandStatus:
    """A public admission receipt or status for one nonempty command ID.

    A command is queued, processing, failed without a decision, or decided by
    Control. A decision supplies the version and either an applied result or
    a rejection. A worker failure always has the same public explanation.
    """

    command_id: str
    outcome: UndecidedStatus | RecipeCommandResult

    def __post_init__(self) -> None:
        require_text(self.command_id, "command_id")
        if not isinstance(self.outcome, RecipeCommandResult) and self.outcome not in get_args(UndecidedStatus):
            raise ValueError("invalid recipe command outcome")

    @property
    def status(self) -> str:
        if isinstance(self.outcome, RecipeCommandResult):
            return "applied" if self.outcome.result is not None else "rejected"
        return self.outcome

    def to_json(self) -> dict[str, JsonValue]:
        reply: dict[str, JsonValue] = {"command_id": self.command_id, "status": self.status}
        if isinstance(self.outcome, RecipeCommandResult):
            reply.update(self.outcome.to_json())
        elif self.outcome == "failed":
            # A worker exception can contain SQL parameters or private inputs.
            reply["error"] = "Control could not complete the recipe command"
        return reply

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        command_id = read_text(value, "command_id")
        status = read_text(value, "status")
        if status in ("applied", "rejected"):
            response = cls(command_id, RecipeCommandResult.from_json(value))
        elif status in get_args(UndecidedStatus):
            response = cls(command_id, cast(UndecidedStatus, status))
        else:
            raise ValueError("unknown recipe command status")
        if response.to_json() != value:
            raise ValueError("recipe command fields do not match the status")
        return response

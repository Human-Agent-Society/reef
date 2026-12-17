"""The recipe protocol. A recipe exports async run(inputs) and awaits call(operation, **request).

A run starts with a JSON object. Each suspension yields one Step, RunRecipe or command wait.
Control saves the request before dispatch, then resumes the program with a JSON
reply. A normal return finishes the run with a JSON value. No scheduler, service
client or backend is needed to construct or inspect a call.
"""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self, cast, get_args, overload

from reef.core.training_request import command_sets
from reef.core.values import JsonValue, require_text

VERSION = "reef.recipe/v1"
StepKind = Literal["evaluate", "process", "train"]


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

    @property
    def binding(self) -> str | None:
        """The class to configure, or None for a module function."""
        if self.entrypoint.endswith(".run"):
            return self.entrypoint.removesuffix(".run")
        return None


@dataclass(frozen=True)
class Step:
    """One step of a procedure.

    Values: ``kind`` is ``evaluate``, ``process`` or ``train``. ``request`` is the JSON request of the step:

    - ``evaluate``: the body of an evaluation request of the scenario (``StartEvaluation``). Its result is
      ``{"evaluation_id", "mean_score", "evaluation"}``.
    - ``process``: the request of the deployment's trajectory processor (``ProcessTrajectories``). Its result is the
      processor's result.
    - ``train``: the body of a training request of the scenario (``RequestTraining``). Its result is
      ``{"request_id", "job_id", "artifact_id", "metrics"}``: the request, its job, the artifact of the job's last
      checkpoint and the job's metrics. A procedure that accepts unpublished training can get a null
      artifact with an ``outcome`` of ``rejected`` or ``skipped`` and the ``reason``.

    Purpose: a ``Recipe`` returns it, and ``StepRunner`` asks control for its work.
    """

    kind: StepKind
    request: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in get_args(StepKind):
            raise ValueError(f"a step's kind is one of {get_args(StepKind)}, not {self.kind!r}")
        if not isinstance(self.request, Mapping):
            raise ValueError("a step's request is a JSON object")
        if self.kind == "train":
            command_sets(self.request)
        object.__setattr__(self, "request", object_copy(self.request))

    def __await__(self) -> Generator[Self, JsonValue, dict[str, JsonValue]]:
        result = yield type(self)(self.kind, self.request)
        if not isinstance(result, dict):
            raise ValueError(f"the history result of a {self.kind} step must be a JSON object")
        return result

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "request": dict(self.request)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Step:
        return cls(value["kind"], dict(value["request"]))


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
class RunRecipe:
    """Request a child recipe by its nonempty name without surrounding spaces and a JSON object of inputs."""

    name: str
    inputs: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        require_text(self.name, "recipe name")
        object.__setattr__(self, "inputs", object_copy(self.inputs))

    def __await__(self) -> Generator[Self, JsonValue, JsonValue]:
        return (yield type(self)(self.name, self.inputs))


@dataclass(frozen=True)
class RunResult:
    """The JSON value returned by a completed recipe, including a return of None."""

    value: JsonValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", json_copy(self.value))


@dataclass(frozen=True)
class Await:
    """No next step until a client gives one with a command of the procedure, for the non-empty ``reason``. A
    ``Recipe`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure waits with a non-empty reason")

    def __await__(self) -> Generator[Self, JsonValue, dict[str, JsonValue]]:
        result = yield self
        if not isinstance(result, dict):
            raise ValueError("a command must be a JSON object")
        return result


Action = Step | RunRecipe | Await


def action_json(action: Action) -> dict[str, JsonValue]:
    """The action's kind and complete request, copied for the history of this run."""
    if isinstance(action, Await):
        return {"kind": "command.wait", "request": {"reason": action.reason}}
    if isinstance(action, RunRecipe):
        return {"kind": "recipe", "request": {"name": action.name, "inputs": object_copy(action.inputs)}}
    return object_copy(action.to_json())


@overload
def call(operation: Literal["command.wait"], /, *, reason: str) -> Await: ...


@overload
def call(operation: Literal["recipe.run"], /, **request: JsonValue) -> RunRecipe: ...


@overload
def call(operation: StepKind | Literal["rollout"], /, **request: JsonValue) -> Step: ...


@overload
def call(operation: str, /, **request: JsonValue) -> Action: ...


def call(operation: str, /, **request: JsonValue) -> Action:
    """Build one awaitable request. Rollouts use the same limits and response as evaluation.

    A child receives only its inputs. It can return any JSON value. Other calls
    return objects. Control checks permissions again before dispatch.
    """
    if operation == "command.wait":
        if request.keys() != {"reason"}:
            raise ValueError("command.wait takes a reason")
        return Await(require_text(request["reason"], "reason"))
    if operation == "recipe.run":
        if request.keys() - {"name", "inputs"}:
            raise ValueError("recipe.run takes name and optional inputs")
        inputs = request.get("inputs", {})
        if not isinstance(inputs, dict):
            raise ValueError("recipe inputs must be a JSON object")
        return RunRecipe(require_text(request.get("name"), "recipe name"), inputs)
    if operation == "rollout":
        operation = "evaluate"
    if operation not in ("train", "process", "evaluate"):
        raise ValueError(f"unknown recipe operation {operation!r}")
    return Step(cast(StepKind, operation), request)


__all__ = ["VERSION", "Entry", "JsonValue", "RunRecipe", "RunResult", "Step", "call"]

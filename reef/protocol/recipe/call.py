"""Awaitable recipe operations and their JSON representation in the run history."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self, cast, get_args, overload

from reef.protocol.base import JsonValue, require_text
from reef.protocol.recipe.result import json_copy, object_copy
from reef.protocol.training import command_sets

StepKind = Literal["evaluate", "process", "train"]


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

    def to_json(self) -> dict[str, JsonValue]:
        return {"kind": self.kind, "request": object_copy(self.request)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Step:
        if "kind" not in value or "request" not in value:
            raise ValueError("a step requires kind and request")
        return cls(value["kind"], value["request"])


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
    return action.to_json()


def action_from_json(value: object) -> Action:
    """Read the canonical stored action. Source aliases such as rollout are only valid in call()."""
    if not isinstance(value, dict) or value.keys() != {"kind", "request"}:
        raise ValueError("a history action requires kind and request")
    kind, request = value["kind"], value["request"]
    if not isinstance(request, dict):
        raise ValueError("a history request must be a JSON object")
    if kind == "recipe" and request.keys() == {"name", "inputs"}:
        return RunRecipe(request["name"], request["inputs"])
    if kind == "command.wait" and request.keys() == {"reason"}:
        return Await(request["reason"])
    if kind in get_args(StepKind):
        return Step(kind, request)
    raise ValueError("invalid recipe history action")


@dataclass(frozen=True)
class HistoryEntry:
    """A completed action and its JSON reply, in suspension order within one invocation.

    Control records each pair once. Replay matches the action before its awaitable
    checks the reply. A child can return any JSON value. Other calls expect objects.
    """

    action: Action
    result: JsonValue

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise ValueError("history requires a recipe action")
        object.__setattr__(self, "result", json_copy(self.result))

    def to_json(self) -> dict[str, JsonValue]:
        return {"action": action_json(self.action), "result": json_copy(self.result)}

    @classmethod
    def from_json(cls, value: object) -> Self:
        if not isinstance(value, dict) or value.keys() != {"action", "result"}:
            raise ValueError("a history entry must have an action and a result")
        return cls(action_from_json(value["action"]), value["result"])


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

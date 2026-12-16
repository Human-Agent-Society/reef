"""Values shared by recipes and the runtime. All suspension points carry only JSON data."""

from __future__ import annotations

import math
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self, get_args

from reef.core.errors import ReefError
from reef.core.job_data import SampleKind
from reef.core.training_request import command_sets
from reef.core.values import JsonValue, require_text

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

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "request": dict(self.request)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Step:
        return cls(value["kind"], dict(value["request"]))


@dataclass(frozen=True)
class Finish:
    """The end of a procedure, for the non-empty ``reason``. A ``Recipe`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure finishes with a non-empty reason")


@dataclass(frozen=True)
class Await:
    """No next step until a client gives one with a command of the procedure, for the non-empty ``reason``. A
    ``Recipe`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure waits with a non-empty reason")


class StepRejectedError(ReefError):
    """A procedure cannot go on from the result of the step that just ended, for the reason in its message, such as
    an evaluation with rollouts that have no score. ``Recipe.next_step`` raises it, and the runner pauses the
    procedure with that reason: a retry runs the step again."""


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


@dataclass(frozen=True)
class RunResult:
    """The JSON value returned by a completed recipe, including a return of None."""

    value: JsonValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", json_copy(self.value))


Action = Step | RunRecipe


def action_json(action: Action) -> dict[str, JsonValue]:
    """The action's kind and complete request, copied for the history of this run."""
    if isinstance(action, RunRecipe):
        return {"kind": "recipe", "request": {"name": action.name, "inputs": object_copy(action.inputs)}}
    return object_copy(action.to_json())


@dataclass(frozen=True)
class ActionRequest:
    """One context operation. Awaiting it suspends the recipe until replay supplies the action's JSON result."""

    action: Action

    def __await__(self) -> Generator[Self, JsonValue, JsonValue]:
        return (yield self)


@dataclass(frozen=True)
class RunContext:
    """A recipe's private copy of its JSON inputs and the actions it can request, one at a time."""

    inputs: Mapping[str, JsonValue]

    algorithm_backend: str | None = None
    sample_kind: SampleKind | None = None
    state: JsonValue = None
    completed: Step | None = None
    result: Mapping[str, JsonValue] | None = None
    command: str | None = None
    arguments: Mapping[str, JsonValue] = field(default_factory=dict)
    run_id: str | None = None
    child_result: JsonValue = None
    step_number: int | None = None
    resources: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "resources", object_copy(self.resources))
        if self.step_number is not None and (type(self.step_number) is not int or self.step_number < 0):
            raise ValueError("step_number is a non-negative integer")
        object.__setattr__(self, "inputs", object_copy(self.inputs))

    async def run_recipe(self, name: str, inputs: Mapping[str, JsonValue] | None = None) -> JsonValue:
        """Run the named child with the given inputs (default empty) and return its value."""
        return await ActionRequest(RunRecipe(name, {} if inputs is None else inputs))

    async def step(self, kind: StepKind, request: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        """Request one step and return the object that describes its completed work."""
        if kind == "train":
            command_sets(request)
        result = await ActionRequest(Step(kind, object_copy(request)))
        if not isinstance(result, dict):
            raise ValueError(f"the history result of a {kind} step must be a JSON object")
        return result

    async def train(self, request: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        """Return the job's artifact and metrics when the training ends."""
        return await self.step("train", request)

    async def evaluate(self, request: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        """Return the scores of the requested evaluation."""
        return await self.step("evaluate", request)

    async def process(self, request: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        """Return the trajectory processor's result."""
        return await self.step("process", request)


@dataclass(frozen=True)
class Checkpoint:
    """A recipe can return its next action and compact JSON state instead of replaying prior steps.

    The runtime resumes the same recipe with this state and a step result, child result or client command.
    A Finish returns the state to the caller. No external work occurs before the runtime saves the state.
    """

    action: Step | RunRecipe | Await | Finish
    state: JsonValue

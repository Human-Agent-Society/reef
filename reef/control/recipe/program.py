"""Write a recipe as a sequence of awaits. Control runs each action outside the program.

``advance`` starts the program from the beginning, supplies the recorded results and returns its first new
action or the program's return value. Only JSON crosses a suspension. No coroutine survives the call.

Programs must be deterministic and free of side effects, including in cleanup code. Use local variables for
state and await only the run context's operations. Replay checks the actions that the program requests. It
cannot prevent arbitrary Python code from doing I/O or consulting a clock.
"""

from __future__ import annotations

import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from typing import Any, Self

from reef.control.recipe.procedure import Step, StepKind
from reef.core.plugins import Plugin, PluginConfigError
from reef.core.values import JsonValue, canonical_json, require_text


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
        raise ValueError("a recipe program received cyclic or too deeply nested JSON") from exc
    raise ValueError("a recipe program takes JSON values with string keys and finite numbers")


def object_copy(value: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Copy the fields of one JSON object passed to a program or a step."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError("a recipe program takes a JSON object with string keys")
    # A store can reorder object keys. Give the program the same iteration order on every replay.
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
    """The JSON value returned by a completed program, including a return of None."""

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
    """One context operation. Awaiting it suspends the program until replay supplies the action's JSON result."""

    action: Action

    def __await__(self) -> Generator[Self, JsonValue, JsonValue]:
        return (yield self)


@dataclass(frozen=True)
class RunContext:
    """A program's private copy of its JSON inputs and the actions it can request, one at a time."""

    inputs: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", object_copy(self.inputs))

    async def run_recipe(self, name: str, inputs: Mapping[str, JsonValue] | None = None) -> JsonValue:
        """Run the named child with the given inputs (default empty) and return its value."""
        return await ActionRequest(RunRecipe(name, {} if inputs is None else inputs))

    async def step(self, kind: StepKind, request: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        """Request one procedure step and return the object that describes its completed work."""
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


class RecipeProgram(Plugin, ABC):
    """A recipe plugin whose configuration, inputs and prior action results determine its next action or value."""

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Build the stateless program from its configuration."""

    @abstractmethod
    async def run(self, ctx: RunContext) -> JsonValue:
        """Await actions through ctx, then return the program's JSON value."""


class Sequence(RecipeProgram):
    """Run a nonempty list of fixed steps in order and return the result of the last one.

    Each step names a child recipe that receives the program inputs, or an evaluate, process or train action
    with a literal JSON request. No step substitutes earlier results into the request. Control limits the run.
    """

    def __init__(self, steps: list[Mapping[str, Any]]) -> None:
        if not isinstance(steps, list) or not steps:
            raise PluginConfigError("Sequence needs a non-empty list of steps")
        actions: list[str | Step] = []
        for index, step in enumerate(steps):
            if not isinstance(step, Mapping):
                raise PluginConfigError(f"Sequence step {index} must be an object")
            kind = step.get("kind")
            try:
                if kind == "recipe" and step.keys() == {"kind", "name"}:
                    actions.append(require_text(step["name"], "recipe name"))
                elif kind in ("evaluate", "process", "train") and step.keys() == {"kind", "request"}:
                    actions.append(Step(kind, object_copy(step["request"])))
                else:
                    raise ValueError("expected recipe with name or evaluate, process or train with request")
            except ValueError as exc:
                raise PluginConfigError(f"Sequence step {index}: {exc}") from exc
        self.steps = tuple(actions)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        if not isinstance(config, Mapping) or config.keys() != {"steps"}:
            raise PluginConfigError("Sequence takes only steps")
        return cls(config["steps"])

    async def run(self, ctx: RunContext) -> JsonValue:
        result: JsonValue = None
        for step in self.steps:
            if isinstance(step, str):
                result = await ctx.run_recipe(step, ctx.inputs)
            else:
                result = dict(await ctx.step(step.kind, step.request))
        return result


def advance(
    program: RecipeProgram, inputs: Mapping[str, JsonValue], history: list[dict[str, JsonValue]]
) -> Action | RunResult:
    """Replay each ``{action, result}`` in order and return the next action or the final result.

    Raise ValueError for invalid history, a different requested action or an unsupported suspension.
    Compare canonical JSON so that object order is immaterial but booleans and numbers stay distinct.
    """
    if not isinstance(history, list):
        raise ValueError("program history must be a list")
    coroutine = program.run(RunContext(inputs))
    if not inspect.iscoroutine(coroutine):
        raise ValueError("a recipe program must implement async def run")
    result: JsonValue = None
    index = 0
    try:
        while True:
            try:
                request = coroutine.send(result)
            except StopIteration as done:
                if index != len(history):
                    raise ValueError("the program ended before its history") from done
                return RunResult(done.value)
            if not isinstance(request, ActionRequest):
                raise ValueError("a recipe program can only suspend at a RunContext operation")
            if index == len(history):
                return request.action
            entry = history[index]
            if not isinstance(entry, dict) or entry.keys() != {"action", "result"}:
                raise ValueError(f"history entry {index} must have an action and a result")
            if canonical_json(json_copy(entry["action"])) != canonical_json(action_json(request.action)):
                raise ValueError(f"the requested action differs from history at index {index}")
            result = json_copy(entry["result"])
            index += 1
    finally:
        coroutine.close()


__all__ = ["Action", "RecipeProgram", "RunContext", "RunRecipe", "RunResult", "Sequence", "action_json", "advance"]

"""Write a recipe as a sequence of awaits. Control runs each action outside the program.

``advance`` starts the program from the beginning, supplies the recorded results and returns its first new
action or the program's return value. Only JSON crosses a suspension. No coroutine survives the call.

Programs must be deterministic and free of side effects, including in cleanup code. Use local variables for
state and await only protocol calls. Replay checks the actions that the program requests. It
cannot prevent arbitrary Python code from doing I/O or consulting a clock.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any, ClassVar, Self

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Checkpoint, Invocation
from reef.control.recipe.history import HistoryEntry, action_json
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue, canonical_json, require_text
from reef.protocol.base import json_copy
from reef.protocol.recipe import Action, Step, call


@dataclass(frozen=True)
class RunResult:
    """The JSON value returned by a completed recipe, including a return of None."""

    value: JsonValue

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", json_copy(self.value))


@dataclass(frozen=True)
class Program(Recipe):
    """An installed module with one async run(inputs) function, selected only by the catalog.

    Control resolves the module at mount time. Each invocation gets a private
    JSON input and can wait for step or finish commands from an external client.
    """

    module: ModuleType
    commands: ClassVar[frozenset[str]] = frozenset({"step", "finish"})

    def __post_init__(self) -> None:
        entry = vars(self.module).get("run")
        if not inspect.iscoroutinefunction(entry):
            raise ValueError("a protocol entrypoint must define async def run(inputs)")
        parameters = list(inspect.signature(entry).parameters.values())
        if len(parameters) != 1 or parameters[0].kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise ValueError("a protocol entrypoint takes one positional input object")

    @classmethod
    def load(cls, reference: str) -> Self:
        module = reference.removesuffix(":run")
        try:
            return cls(importlib.import_module(module))
        except (ImportError, ValueError) as exc:
            raise PluginConfigError(f"cannot load {reference!r}: {exc}") from exc

    async def run(self, ctx: Invocation) -> JsonValue:
        return json_copy(await self.module.run(ctx.inputs))


@dataclass(frozen=True)
class Sequence(Recipe):
    """Run a nonempty list of fixed steps in order and return the result of the last one.

    Each step names a child recipe that receives the program inputs, or an evaluate, process or train action
    with a literal JSON request. No step substitutes earlier results into the request. Control limits the run.
    """

    steps: tuple[str | Step, ...]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        if not isinstance(config, Mapping) or config.keys() != {"steps"}:
            raise PluginConfigError("Sequence takes only steps")
        steps = config["steps"]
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
                    actions.append(Step(kind, step["request"]))
                else:
                    raise ValueError("expected recipe with name or evaluate, process or train with request")
            except ValueError as exc:
                raise PluginConfigError(f"Sequence step {index}: {exc}") from exc
        return cls(tuple(actions))

    async def run(self, ctx: Invocation) -> JsonValue:
        result: JsonValue = None
        for step in self.steps:
            if isinstance(step, str):
                result = await call("recipe.run", name=step, inputs=dict(ctx.inputs))
            else:
                result = await step
        return result


def advance(
    recipe: Recipe,
    inputs: Invocation | Mapping[str, JsonValue],
    history: list[dict[str, JsonValue]],
) -> Action | RunResult | Checkpoint:
    """Replay each ``{action, result}`` in order and return the next action or the final result.

    Raise ValueError for invalid history, a different requested action or an unsupported suspension.
    Compare canonical JSON so that object order is immaterial but booleans and numbers stay distinct.
    """
    if not isinstance(history, list):
        raise ValueError("program history must be a list")
    coroutine = recipe.run(inputs if isinstance(inputs, Invocation) else Invocation(inputs))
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
                if isinstance(done.value, Checkpoint):
                    if history:
                        raise ValueError("a recipe cannot mix replay and checkpoints") from done
                    return done.value
                return RunResult(done.value)
            if not isinstance(request, Action):
                raise ValueError("a recipe program can only suspend at a protocol call")
            if index == len(history):
                return request
            entry = HistoryEntry.from_json(history[index])
            if canonical_json(action_json(entry.action)) != canonical_json(action_json(request)):
                raise ValueError(f"the requested action differs from history at index {index}")
            result = entry.result
            index += 1
    finally:
        coroutine.close()


__all__ = ["Program", "Sequence", "advance"]

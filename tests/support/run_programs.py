"""A parent that runs two named weight recipes with the HTTP service and a CPU trainer."""

from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Await, Checkpoint, Finish, RunContext, Step
from reef.control.recipe.directed import Directed
from reef.core.values import JsonValue


class Study(Recipe):
    """Train twice, giving the second child the first child's new artifact as its training start."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    async def run(self, ctx: RunContext) -> JsonValue:
        first = await ctx.run_recipe("fit", {"start": ctx.inputs["start"], "sets": [{"name": "first"}]})
        assert isinstance(first, dict)
        return await ctx.run_recipe("fit", {"start": first["artifact_id"], "sets": [{"name": "second"}]})


class Experiment(Directed):
    """A Directed recipe that lets the client end a trial early."""

    def can_stop_early(self, state: JsonValue, step: Step) -> bool:
        return True


class Concurrent(Recipe):
    """Record independent evaluation results by step number."""

    commands = frozenset({"step", "finish"})

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    def allows_parallel_steps(self, state: JsonValue) -> bool:
        return True

    def can_stop_early(self, state: JsonValue, step: Step) -> bool:
        return True

    async def run(self, ctx: RunContext) -> Checkpoint:
        state = dict(ctx.state or {})
        if ctx.command == "step":
            state[str(ctx.step_number)] = None
            return Checkpoint(Step(ctx.arguments["kind"], ctx.arguments["request"]), state)
        if ctx.completed:
            state[str(ctx.step_number)] = ctx.result
        if ctx.command == "finish":
            return Checkpoint(Finish("done"), state)
        return Checkpoint(Await("ready"), state)

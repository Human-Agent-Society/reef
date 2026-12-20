"""A parent that runs two named weight recipes with the HTTP service and a CPU trainer."""

from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Checkpoint, Finish, Invocation
from reef.control.recipe.directed import Directed
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Await, Step, call


async def run(inputs):
    """Use the output of the first named training job as the second job's parent."""
    first = await call("recipe.run", name="fit", inputs={"start": inputs["start"], "sets": [{"name": "first"}]})
    return await call("recipe.run", name="fit", inputs={"start": first["artifact_id"], "sets": [{"name": "second"}]})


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

    async def run(self, ctx: Invocation) -> Checkpoint:
        state = dict(ctx.state or {})
        if ctx.command == "step":
            state[str(ctx.step_number)] = None
            return Checkpoint(Step(ctx.arguments["kind"], ctx.arguments["request"]), state)
        if ctx.completed:
            state[str(ctx.step_number)] = ctx.result
        if ctx.command == "finish":
            return Checkpoint(Finish("done"), state)
        return Checkpoint(Await("ready"), state)

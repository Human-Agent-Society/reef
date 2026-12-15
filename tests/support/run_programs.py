"""A parent that runs two named weight recipes with the HTTP service and a CPU trainer."""

from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import RunContext, Step
from reef.control.recipe.directed import Directed
from reef.core.values import JsonValue


class Study(Recipe):
    """Train twice, giving the second child the first child's new artifact as its training start."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    async def run(self, ctx: RunContext) -> JsonValue:
        first = await ctx.run_recipe("fit", {"start": ctx.inputs["start"], "samples": ["first"]})
        assert isinstance(first, dict)
        return await ctx.run_recipe("fit", {"start": first["artifact_id"], "samples": ["second"]})


class Experiment(Directed):
    """A Directed recipe that lets the client end a trial early."""

    def can_stop_early(self, state: JsonValue, step: Step) -> bool:
        return True

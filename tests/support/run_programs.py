"""Two installed programs for exercising child runs with the HTTP service and a CPU trainer."""

from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.program import RecipeProgram, RunContext
from reef.core.values import JsonValue


class Study(RecipeProgram):
    """Train twice, giving the second child the first child's new artifact as its training start."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    async def run(self, ctx: RunContext) -> JsonValue:
        first = await ctx.run_recipe("fit", {"start": ctx.inputs["start"], "sample": "first"})
        return await ctx.run_recipe("fit", {"start": first, "sample": "second"})


class Fit(RecipeProgram):
    """Train on one named sample and return the ID of the artifact that the job saved."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    async def run(self, ctx: RunContext) -> JsonValue:
        result = await ctx.train(
            {
                "text": "Train one example",
                "session": "",
                "artifact_id": "",
                "samples": [ctx.inputs["sample"]],
                "train_from": ctx.inputs["start"],
            }
        )
        return result["artifact_id"]

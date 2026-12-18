"""A recipe with commands, for the tests of the commands that a client gives a recipe."""

from collections.abc import Mapping
from dataclasses import replace

from reef.control.recipe.interface import (
    CommandGiven,
    ControlQueries,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecipeFacts,
    RecipeProgress,
)
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.job_data import TrajectorySample
from reef.core.values import JsonValue


class PausedRecipe(RecipeAlgorithm):
    """The recipe ``inner`` with the commands ``retry`` and ``stop``: it stores the last command and its arguments
    as its state ``command``, and reports that state as its status."""

    def __init__(self, inner: RecipeAlgorithm) -> None:
        self.inner = inner
        self.given: JsonValue = None

    def describe(self) -> RecipeFacts:
        return replace(self.inner.describe(), commands=frozenset({"retry", "stop"}))

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        if isinstance(event, CommandGiven):
            self.given = {"command": event.command, "arguments": dict(event.arguments)}
            return (PutState("command", self.given),)
        return self.inner.handle(event, control)

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return self.inner.automatic_job_samples(control)

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return self.inner.trains_upload(sample_id, sample)

    def progress(self) -> RecipeProgress:
        return self.inner.progress()

    def close(self) -> None:
        self.inner.close()

    def status(self) -> Mapping[str, JsonValue]:
        return {"command": self.given}


def use_recipe(pipeline: TrainingPipeline, recipe: RecipeAlgorithm) -> None:
    """Have ``pipeline`` run ``recipe``, as a pipeline that was built with it does."""
    pipeline.recipe = recipe
    pipeline.facts = recipe.describe()

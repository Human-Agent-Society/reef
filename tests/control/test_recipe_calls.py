"""A trainer's pipeline keeps the calls that its recipe asks control for, and gives the recipe each end."""

from collections.abc import Mapping

import pytest
from tests.support.threshold_pipeline import threshold_pipeline

from reef.control.recipe.interface import (
    CallFinished,
    ControlQueries,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecipeFacts,
    RecipeProgress,
    RequestTraining,
    StartEvaluation,
)
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.job_data import TrajectorySample
from reef.core.values import JsonValue
from reef.samples.context import PipelineContext

REQUEST = {"artifact_id": "artifact-1", "harness": {"name": "terminus-2"}}


class EvaluatingRecipe(RecipeAlgorithm):
    """The recipe ``inner`` that also asks for the evaluation ``REQUEST`` once, as the call ``round-1``, and keeps
    each finished call that control gives it in ``finished``."""

    def __init__(self, inner: RecipeAlgorithm) -> None:
        self.inner = inner
        self.asked = False
        self.finished: list[CallFinished] = []

    def describe(self) -> RecipeFacts:
        return self.inner.describe()

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        decisions = self.inner.handle(event, control)
        if isinstance(event, CallFinished):
            self.finished.append(event)
        if self.asked:
            return decisions
        self.asked = True
        return (*decisions, StartEvaluation("round-1", REQUEST))

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return self.inner.automatic_job_samples(control)

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return self.inner.trains_upload(sample_id, sample)

    def progress(self) -> RecipeProgress:
        return self.inner.progress()

    def close(self) -> None:
        self.inner.close()

    def status(self) -> Mapping[str, JsonValue]:
        return self.inner.status()


@pytest.mark.unit
def test_a_pipeline_keeps_the_evaluation_that_its_recipe_asks_for_and_gives_the_recipe_its_end() -> None:
    pipeline = threshold_pipeline(PipelineContext("s"))
    recipe = EvaluatingRecipe(pipeline.recipe)
    pipeline.recipe = recipe
    calls = RecipeCalls()
    pipeline.use_recipe_calls(calls)

    pipeline.produce()
    call = calls.submitted.get_nowait()
    assert call == RecipeCall("s", "", StartEvaluation("round-1", REQUEST))
    assert call.key == "recipe:0::round-1"
    assert calls.submitted.empty() and recipe.finished == []

    ended = CallFinished("round-1", result={"evaluation_id": "e1", "mean_score": 0.5, "evaluation": {}})
    calls.deliver(call, ended)
    other = RecipeCall("s", "harness", RequestTraining("round-1", {"text": "round 1"}))
    calls.deliver(other, CallFinished("round-1", error="another trainer"))
    pipeline.produce()
    assert recipe.finished == [ended], "a trainer takes only the ends of its own calls"
    pipeline.produce()
    assert recipe.finished == [ended], "an end is given once"


@pytest.mark.unit
def test_a_pipeline_of_a_process_that_starts_no_evaluation_refuses_the_decision() -> None:
    pipeline = threshold_pipeline(PipelineContext("s"))
    pipeline.recipe = EvaluatingRecipe(pipeline.recipe)
    with pytest.raises(ValueError, match="this process makes none"):
        pipeline.produce()


@pytest.mark.unit
def test_the_keys_of_two_calls_differ_when_their_trainers_or_call_ids_differ() -> None:
    keys = {
        RecipeCall("s", trainer, StartEvaluation(call_id, REQUEST)).key
        for trainer, call_id in (("", "a:b"), ("a", "b"), ("a:b", "c"), ("", "a"), ("a", "a"))
    }
    assert len(keys) == 5
    with pytest.raises(ValueError, match="scenario"):
        RecipeCall("", "", StartEvaluation("a", REQUEST))


@pytest.mark.unit
def test_training_requests_have_distinct_keys_across_scenarios() -> None:
    decision = RequestTraining("step-0-0", {"text": "train", "session": "", "artifact_id": ""})
    keys = {
        RecipeCall(scenario, trainer, decision).key
        for scenario, trainer in (("first", ""), ("second", ""), ("a:b", "c"), ("a", "b:c"))
    }
    assert len(keys) == 4

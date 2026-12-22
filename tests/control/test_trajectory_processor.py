"""Control runs the deployment's trajectory processor for a recipe, and gives the recipe each run's end."""

from collections.abc import Mapping
from pathlib import Path

import pytest
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.trajectory_processor import TrajectoryProcessor
from reef.control.recipe.base import Recipe
from reef.control.recipe.interface.decisions import ProcessTrajectories
from reef.control.recipe.interface.events import CallFinished
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.protocol.base import JsonValue, ReefError

REQUEST = {"evaluation_id": "e1", "steps": [{"operator": "score"}]}


class MemoryProcessor(TrajectoryProcessor):
    """A processor that keeps each run it started, and ends a run when a test sets its result or its error."""

    def __init__(self) -> None:
        self.started: dict[tuple[str, str, str], Mapping[str, JsonValue]] = {}
        self.results: dict[str, Mapping[str, JsonValue]] = {}
        self.errors: dict[str, str] = {}

    def start(self, scenario: str, owner: str, run_id: str, request: Mapping[str, JsonValue]) -> None:
        if "steps" not in request:
            raise ValueError("a run names its steps")
        self.started.setdefault((scenario, owner, run_id), request)

    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        if run_id in self.errors:
            raise ReefError(self.errors[run_id])
        return self.results.get(run_id)


@pytest.fixture
def runner(tmp_path: Path):
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.lifecycle.registry.get_or_create("s")
    try:
        yield RecipeCallRunner(dispatcher, RecipeCalls(), ArtifactEvaluations(dispatcher))
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_run_of_the_processor_starts_once_and_its_end_goes_back_to_the_recipe(runner: RecipeCallRunner) -> None:
    processor = MemoryProcessor()
    runner.use_processor(processor)
    first = RecipeCall("s", "", ProcessTrajectories("round-1", REQUEST))
    failing = RecipeCall("s", "", ProcessTrajectories("round-2", REQUEST))
    for call in (first, first, failing):
        runner.make(call)
    assert processor.started == {("s", "s", first.key): REQUEST, ("s", "s", failing.key): REQUEST}

    runner.end_runs()
    assert runner.calls.take("s", "") == [], "a run that has not ended gives no end"
    processor.results[first.key] = {"set": "round-1", "read": 8, "kept": 5}
    processor.errors[failing.key] = "the judge model answered 503"
    runner.end_runs()
    assert runner.calls.take("s", "") == [
        CallFinished("round-1", result={"set": "round-1", "read": 8, "kept": 5}),
        CallFinished("round-2", error="the judge model answered 503"),
    ]
    assert runner.open_runs == {}
    runner.end_runs()
    assert runner.calls.take("s", "") == [], "an end is given once"


@pytest.mark.integration
def test_a_refused_run_and_a_deployment_without_a_processor_give_the_call_an_error(runner: RecipeCallRunner) -> None:
    call = RecipeCall("s", "", ProcessTrajectories("round-1", REQUEST))
    runner.make(call)
    assert runner.calls.take("s", "") == [CallFinished("round-1", error="this deployment has no trajectory processor")]

    runner.use_processor(MemoryProcessor())
    runner.make(RecipeCall("s", "", ProcessTrajectories("round-2", {"evaluation_id": "e1"})))
    runner.make(RecipeCall("none", "", ProcessTrajectories("round-3", REQUEST)))
    assert runner.calls.take("s", "") == [CallFinished("round-2", error="a run names its steps")]
    [unknown] = runner.calls.take("none", "")
    assert unknown.error is not None and "unknown scenario" in unknown.error
    assert runner.open_runs == {}

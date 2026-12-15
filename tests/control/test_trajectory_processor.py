"""Control runs the deployment's trajectory processor for a recipe, and gives the recipe each run's end."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from tests.support.polling import wait_until
from tests.support.runtime_stubs import live_objects
from tests.support.trajectory_uploads import UploadRecipe, dispatcher_for

from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.recipe_calls import RecipeCallRunner, TrajectoryProcessor
from reef.control.operations.sample_processing import list_processing
from reef.control.recipe import Recipe
from reef.control.recipe.interface import CallFinished, ProcessTrajectories
from reef.control.scenario.live_objects import LiveObjects
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.errors import ReefError
from reef.core.values import JsonValue

REQUEST = {"evaluation_id": "e1", "steps": [{"operator": "score"}]}


class MemoryProcessor(TrajectoryProcessor):
    """A processor that keeps each run it started, and ends a run when a test sets its result or its error."""

    def __init__(self) -> None:
        self.pending = Event()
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
        result = self.results.get(run_id)
        if result is None:
            self.pending.set()
        return result


@pytest.fixture
def runner(tmp_path: Path):
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.get_or_create_scenario("s")
    try:
        yield RecipeCallRunner(dispatcher, RecipeCalls(), ArtifactEvaluations(dispatcher))
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize("with_jobs", [True, False], ids=["weights", "no-jobs"])
@pytest.mark.parametrize("error", [None, "processing failed"], ids=["success", "failure"])
def test_processing_wakes_an_idle_named_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_jobs: bool, error: str | None
) -> None:
    monkeypatch.setattr("reef.control.operations.recipe_calls.POLL_SECONDS", 0.02)
    monkeypatch.setattr("reef.samples.service.worker.BACKGROUND_POLL_SECONDS", 60.0)
    directed = {"module": "reef.control.recipe.directed:Directed", "config": {"kinds": ["process"], "max_steps": 2}}
    runs = {"recipes": {"study": directed}, "kinds": ["process"]}
    base = UploadRecipe() if with_jobs else Recipe()
    recipe = replace(base, training_mode="manual", pipeline_stages=replace(base.stages(), runs=runs))
    live = live_objects() if with_jobs else LiveObjects()
    calls = RecipeCalls()
    with closing(dispatcher_for(tmp_path, recipe, live=replace(live, recipe_calls=calls))) as dispatcher:
        scenario = dispatcher.get_or_create_scenario("s")
        assert scenario.trainer.trains is with_jobs
        dispatcher.give_recipe_command("s", "run", {"name": "study", "request_id": "first"})

        def idle() -> bool:
            tasks = list_processing(dispatcher, "s")["tasks"]
            return bool(tasks) and all(task["state"] == "finished" for task in tasks) and not tasks[0]["background"]

        def fallback_queued() -> bool:
            page = list_processing(dispatcher, "s", state="queued")
            return any(task["available_at"] > page["read_at"] + 10 for task in page["tasks"])

        # Let the last selection end before the command. No record or commit will wake the recipe.
        wait_until(idle)
        processor = MemoryProcessor()
        runner = RecipeCallRunner(dispatcher, calls, ArtifactEvaluations(dispatcher))
        runner.use_processor(processor)
        with patch.object(calls, "deliver", wraps=calls.deliver) as deliver, closing(runner):
            runner.open()
            dispatcher.give_recipe_command("s", "step", {"kind": "process", "request": REQUEST})
            assert processor.pending.wait(timeout=5)
            # The command started the fallback. Completion must bring its next check forward.
            wait_until(fallback_queued, message="the command did not start background polling")
            assert not dispatcher.unload_if_idle("s")
            [(_, _, run_id)] = processor.started
            if error:
                processor.errors[run_id] = error
            else:
                processor.results[run_id] = {"set": "selected", "read": 8, "kept": 5}
            wait_until(
                lambda: scenario.trainer.pipeline_status()["procedure"]["status"] != "running",
                message="the recipe did not receive the processor's result",
            )
        deliver.assert_called_once()
        state = scenario.trainer.pipeline_status()["procedure"]
        [step] = state["procedure"]["steps"]
        if error:
            assert (state["status"], state["reason"], step["result"]) == ("paused", error, None)
        else:
            assert (state["status"], step["result"]) == ("waiting", {"set": "selected", "kept": 5})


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
    assert not list_processing(runner.dispatcher, "s")["tasks"], "a record-only scenario has no selections"


@pytest.mark.integration
def test_an_unavailable_queue_retries_only_the_wake_of_a_refused_call(
    runner: RecipeCallRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.operations.recipe_calls.POLL_SECONDS", 0.02)
    call = RecipeCall("s", "", ProcessTrajectories("round-1", REQUEST))
    with patch.object(runner.dispatcher, "request_samples", side_effect=[OSError("offline"), None]) as request:
        with closing(runner):
            runner.open()
            runner.calls.submit(call)
            wait_until(lambda: request.call_count >= 2)
        assert request.call_count == 2
    assert runner.calls.take("s", "") == [CallFinished("round-1", error="this deployment has no trajectory processor")]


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

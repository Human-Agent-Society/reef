"""A recipe asks for a training request with a call. These tests end with the recipe classes."""

from __future__ import annotations

from contextlib import closing

import pytest
from tests.support.harness_jobs import harness_jobs
from tests.support.harness_service import harness_dispatcher
from tests.support.polling import became_true
from tests.support.runtime_stubs import StubTrainingComponent, live_objects
from tests.support.trajectory_uploads import atif

from reef.control.api.app import assemble_evaluations
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.recipe.interface.decisions import RequestTraining
from reef.control.recipe.interface.events import CallFinished
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.storage.data.items import NewItem
from reef.train.service.job_queue import scenario_jobs


def train_body(receipt, samples=()):
    """An internal queue payload with already resolved members."""
    body = {"text": receipt, "session": "session-1", "artifact_id": "artifact-1"}
    return {**body, "samples": list(samples)} if samples else body


def upload(dispatcher, *ids):
    """Store a trajectory for each of ``ids`` in scenario "s"; ``source_record_id`` gives the ID back."""
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    metadata = {"kind": "trajectory", "scenarios": {"s": "train"}}
    store.data.create(store.owner, [NewItem(item, atif(item), metadata) for item in ids])


def select_set(dispatcher, name, *ids):
    """Put the uploaded trajectories ``ids`` in the set ``name``; the field of a request that names the set."""
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    store.data.update(store.owner, list(ids), {"trajectory_sets": [name]})
    return {"sets": [{"name": name}]}


@pytest.fixture
def open_dispatcher(tmp_path):
    """Open ``harness_dispatcher`` over the test's directory; each dispatcher closes at teardown."""
    opened = []

    def open_one(live):
        dispatcher = harness_dispatcher(tmp_path, live)
        opened.append(dispatcher)
        return dispatcher

    yield open_one
    for dispatcher in reversed(opened):
        dispatcher.close()


def test_a_training_request_that_a_recipe_asks_for_is_filed_once_and_trains(tmp_path, open_dispatcher):
    component = StubTrainingComponent(tmp_path / "checkpoints")
    dispatcher = open_dispatcher(live_objects(component))
    scenario = dispatcher.lifecycle.registry.get_or_create("s")
    upload(dispatcher, "a")
    calls = RecipeCalls()
    runner = RecipeCallRunner(dispatcher, calls, assemble_evaluations(dispatcher))
    trainer = scenario.trainer.pipeline.store.trainer
    select_set(dispatcher, "round-data", "a")
    body = {"text": "round 1", "session": "", "artifact_id": "", "sets": [{"name": "round-data", "scenario": "s"}]}
    with pytest.raises(ValueError, match="select training data with sets"):
        RequestTraining("bad", {**body, "samples": ["t1"]})
    call = RecipeCall("s", trainer, RequestTraining("round-1", body))
    ends: list[tuple[str | None, str | None]] = []
    pipeline = scenario.trainer.pipeline
    give_end = pipeline.job_ended

    def keep_end(outcome, request_id=None, artifact_id=None):
        ends.append((request_id, artifact_id))
        give_end(outcome, request_id, artifact_id)

    pipeline.job_ended = keep_end

    runner.make(call)
    runner.make(call)
    accepted = CallFinished("round-1", result={"request_id": call.key, "samples": 1})
    assert calls.take("s", trainer) == [accepted, accepted], "the same call again gets the answer of the first"
    assert became_true(lambda: [job.request_id for job in component.submitted] == [call.key])

    # The recipe gets the job's end with the request that the job answered and the artifact that it made.
    assert became_true(lambda: bool(ends))
    assert ends == [(call.key, dispatcher.artifacts.list_artifacts("s")[0]["artifact_id"])]
    [job] = scenario_jobs(dispatcher.coordination.work_queue, "s")
    assert job["request"]["id"] == call.key
    assert job["sources"] == [{"kind": "set", "name": "round-data", "scenario": "s", "count": 1}]

    runner.make(RecipeCall("s", trainer, RequestTraining("round-2", {**body, "train_from": "no-such-artifact"})))
    [refused] = calls.take("s", trainer)
    assert refused.call_id == "round-2" and "train_from names no artifact of the scenario" in refused.error
    runner.make(RecipeCall("none", trainer, RequestTraining("round-3", body)))
    [unknown] = calls.take("none", trainer)
    assert "unknown scenario" in unknown.error


def test_replaying_a_training_call_reuses_an_old_request_only_in_its_scenario(tmp_path):
    _, live = harness_jobs(tmp_path, lambda workspace, services: None)
    with closing(harness_dispatcher(tmp_path, live, hold_local_cycles=True)) as dispatcher:
        first = dispatcher.lifecycle.registry.get_or_create("first")
        second = dispatcher.lifecycle.registry.get_or_create("second")
        calls = RecipeCalls()
        runner = RecipeCallRunner(dispatcher, calls, assemble_evaluations(dispatcher))
        decision = RequestTraining("step-0-0", train_body("train"))
        old_id = "recipe:0::step-0-0"
        dispatcher.records.accept_request(first.name, decision.request, request_id=old_id)

        for scenario in (first, second):
            call = RecipeCall(scenario.name, "", decision)
            runner.make(call)
            runner.make(call)
            request_id = old_id if scenario is first else call.key
            accepted = CallFinished(decision.call_id, result={"request_id": request_id, "samples": 0})
            assert calls.take(scenario.name, "") == [accepted, accepted]
            assert [queued.id for queued in scenario.training_requests.queued()] == [request_id]
            expired = RecipeCall(scenario.name, "", RequestTraining(decision.call_id, decision.request, deadline=0))
            runner.make(expired)
            runner.make(expired)
            assert scenario.training_requests.failures() == {request_id: "cancelled by request"}
            assert not calls.take(scenario.name, "")

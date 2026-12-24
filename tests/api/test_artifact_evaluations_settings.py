"""Artifact evaluation settings, limits, automatic triggers, and queue error tests."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
    settings_of,
    taken,
    until,
)
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.dispatcher import Dispatcher
from reef.control.evaluation_progress import (
    CANCELLED_ERROR,
    ROLLOUTS_LOST_ERROR,
    STOPPED_ERROR,
    evaluation_stop_reason,
)
from reef.control.evaluations.activations import ACTIVATION_ATTEMPTS
from reef.control.evaluations.automatic import NewArtifact, NewArtifacts
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.scored_rollouts import ScoredRolloutProcessor
from reef.control.recipe.base import Recipe
from reef.control.recipe.interface.decisions import StartEvaluation
from reef.control.recipe.interface.events import CallFinished
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.control.workers import work_retention
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import CommitPendingError, InternalError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND, rollout_of
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate, activation_reference
from reef.harness.adapters import get_adapter
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.train.harness_backend.facts import HarnessFacts


@pytest.mark.integration
def test_a_runtime_that_serves_only_its_current_artifact_or_a_scenario_with_a_harness_is_refused(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    async def run(dispatcher: Dispatcher, root: Path, message: str, *, harness: bool) -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, root, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "component": "weights"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and message in await response.text(), await response.text()
            if harness:
                # The harness side is evaluated with a model, not with a harness.
                refused = await client.post(
                    "/reef/scenarios/s/evaluations", headers=AUTH, json={**body, "component": "harness"}
                )
                assert refused.status == 400 and "name its model" in await refused.text()

    current = ArtifactRuntime(any_artifact=False)
    asyncio.run(
        run(
            dispatcher_stack.enter_context(
                dispatcher_for(
                    tmp_path / "current",
                    live=served_weights_live(current),
                )
            ),
            tmp_path / "current",
            "serves only its current",
            harness=False,
        )
    )
    # A deployment that declares weights and a harness: the scenario's recipe trains neither.
    asyncio.run(
        run(
            dispatcher_stack.enter_context(
                dispatcher_for(
                    tmp_path / "harness",
                    live=served_weights_live(ArtifactRuntime(), harness=HarnessFacts(get_adapter("pi"))),
                )
            ),
            tmp_path / "harness",
            "artifacts hold no harness",
            harness=True,
        )
    )


@pytest.mark.integration
def test_a_started_evaluation_service_fails_the_evaluations_whose_rollouts_the_queue_lost(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            request = ArtifactEvaluationRequest(artifact_id, "weights", harness={"name": "terminus-2"})
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id="stale", owner="a-stopped-service", request=request, created_at=time.time()
                )
            # A read changes nothing.
            answer = await (await client.get("/reef/scenarios/s/evaluations/stale", headers=AUTH)).json()
            assert answer["state"] == "running"
            restarted = assemble_evaluations(dispatcher)
            restarted.open()
            try:
                for _ in range(100):
                    answer = await (await client.get("/reef/scenarios/s/evaluations/stale", headers=AUTH)).json()
                    if answer["state"] == "failed":
                        break
                    await asyncio.sleep(0.05)
            finally:
                restarted.close()
            assert (answer["state"], answer["error"]) == ("failed", STOPPED_ERROR)

    asyncio.run(run())


@pytest.mark.integration
def test_reef_evaluates_each_new_artifact_with_the_scenarios_settings_through_the_queue(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    new_artifacts = NewArtifacts()

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}), new_artifacts=new_artifacts)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            settings = {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            response = await client.post(
                "/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": settings}
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["artifact_evaluation"]["rollouts_per_task"] == 2
            refused = await client.post(
                "/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": {"model": "served"}}
            )
            assert refused.status == 400 and "configure the harness" in await refused.text()

            # A commit that publishes a checkpoint is a new artifact: Reef adds its rollouts to the evaluations
            # queue, and the evaluation workers run them.
            with dispatcher.lifecycle.access.locked("s") as scenario:
                snapshot = next(
                    row["snapshot"]
                    for row in scenario.artifact_catalog.artifact_rows()
                    if row["artifact_id"] == artifact_id
                )
            commit = CommitRecord(
                scenario="s",
                commit_number=1,
                snapshot=snapshot,
                selection=ArtifactSelection({"weights": artifact_id}),
                checkpoint=True,
                algorithm_state={},
                high_water_sequence=0,
                high_water_offset=0,
            )
            new_artifacts.record_committed(commit)
            new_artifacts.record_committed(replace(commit, checkpoint=False))
            queued = await until(client, lambda listing: len(listing) == 1)
            assert queued[0]["request"]["artifact_id"] == artifact_id
            rollouts = evaluations.reads.rollouts(queued[0]["evaluation_id"], "s")
            assert [rollout_of(item).repeat for item in rollouts] == [0, 1]
            answer = await finished(client, queued[0]["evaluation_id"])
            assert answer["state"] == "finished" and answer["mean_score"] == 1.0
            assert len(await until(client, lambda listing: True)) == 1, "a step that published nothing is no artifact"

            # Without settings, a new artifact is not evaluated.
            off = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": None})
            assert (await off.json())["artifact_evaluation"] is None
            assert evaluations.automatic.evaluate_new(NewArtifact("s", artifact_id, None, "r")) is None

    asyncio.run(run())


def test_an_activation_that_waits_for_a_commit_is_tried_again_until_the_commit_is_done(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    monkeypatch.setattr("reef.control.evaluations.activations.ACTIVATION_RETRY_SECONDS", 0.05)

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            if len(tries) < 3:
                raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            assert (await finished(client, accepted["evaluation_id"]))["state"] == "finished"
            for _ in range(200):
                if len(tries) == 3:
                    break
                await asyncio.sleep(0.05)
            assert tries == [artifact_id] * 3
            # The activation was done at the third try: no later try follows.
            await asyncio.sleep(0.3)
            assert len(tries) == 3

    asyncio.run(run())


def test_an_activation_that_waits_for_a_commit_does_not_hold_up_the_end_of_another_evaluation(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    # The next try is far away: a reader of the results that waited for it would end no evaluation meanwhile.
    monkeypatch.setattr("reef.control.evaluations.activations.ACTIVATION_RETRY_SECONDS", 60.0)

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            # The first evaluation passes and its activation waits. The second one, below the threshold, still ends.
            ended = []
            for score in (1.0, 0.0):
                accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()})
                ended.append(await finished(client, accepted["evaluation_id"]))
            assert [(answer["state"], answer["mean_score"]) for answer in ended] == [
                ("finished", 1.0),
                ("finished", 0.0),
            ]
            assert ended[0]["evaluation_id"] != ended[1]["evaluation_id"]
            assert tries == [artifact_id]

    asyncio.run(run())


def test_a_waiting_activation_does_not_replace_a_later_activation_of_its_component(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results
    calls: list[str] = []
    waiting = {"a1"}

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        calls.append(artifact_id)
        if artifact_id in waiting:
            waiting.remove(artifact_id)
            raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    older = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    later = ArtifactEvaluationRequest("a2", "weights", harness={"name": "terminus-2"})
    results.activations.activate("s", older)
    assert list(results.activations.due_activations) == [("s", "weights", "a1")]
    results.activations.activate("s", later)
    # The later activation supersedes the waiting one: its entry is gone, and a retry of the older
    # request (as the reader would make from a copy taken before) activates nothing.
    assert results.activations.due_activations == {}
    results.activations.activate("s", older, tries=1, order=1)
    assert calls == ["a1", "a2"]


def test_waiting_activations_of_two_components_of_one_artifact_do_not_replace_each_other(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"}))
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "harness", model="served"))
    assert set(results.activations.due_activations) == {("s", "weights", "a1"), ("s", "harness", "a1")}


def test_a_waiting_activation_is_tried_at_most_the_attempt_limit(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results
    calls: list[str] = []

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        calls.append(artifact_id)
        raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    results.activations.activate("s", request)
    while results.activations.due_activations:
        (key, waiting) = next(iter(results.activations.due_activations.items()))
        results.activations.due_activations.pop(key)
        results.activations.activate(key[0], waiting[0], tries=waiting[1], order=waiting[3])
    assert len(calls) == ACTIVATION_ATTEMPTS


def test_a_failed_waiting_activation_does_not_stop_the_results_reader(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    results = assemble_evaluations(dispatcher).results

    called: list[tuple[str, str, str | None]] = []

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        called.append((scenario, artifact_id, component))
        raise InternalError("the serving store failed")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    monkeypatch.setattr("reef.control.evaluations.activations.ACTIVATION_RETRY_SECONDS", 0.01)
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    with results.due_settles_lock:
        results.activations.due_activations[("s", "weights", "a1")] = (request, 1, 0.0, 1, None)
    results.open()
    try:
        for _ in range(200):
            if called and not results.activations.due_activations:
                break
            time.sleep(0.01)
        # The reader took the waiting activation, logged its failure, and goes on reading.
        assert called == [("s", "a1", "weights")]
        assert results.activations.due_activations == {}
        assert results.thread is not None and results.thread.is_alive()
    finally:
        results.close()


@pytest.mark.integration
def test_a_scenario_activation_overrides_the_deployment_rule_and_applies_again_after_a_restart(
    tmp_path: Path,
) -> None:
    recipe = Recipe(activation=activation_reference({"module": "never"}))
    live = served_weights_live(ArtifactRuntime())
    (tmp_path / "initial").mkdir()
    # The in-memory repository keeps its registrations in its factory: a restart reuses it.
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, recipe, factory, live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            active = await created(client, tmp_path, "add")
            assert await settings_of(client) == {
                "scenario": "s",
                # A scenario that runs no recipe of its own trains on training requests alone.
                "training_mode": "manual",
                "artifact_evaluation": None,
                "activation": None,
                "effective_activation": {"module": "never", "config": {}},
                "serving_config": {},
                "effective_serving_config": {"weights": {}},
                "served": {"weights": {active: 100}},
                "samples_config": {},
                "recipe": None,
                "model": None,
                "job_parameters": {"trajectory": {}, "task": {}},
            }
            rule = {"module": "always", "config": {"review_kinds": ["skill"]}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": rule})
            assert response.status == 200, await response.text()
            assert await response.json() == {"scenario": "s", "activation": rule}
            settings = await settings_of(client)
            assert settings["activation"] == rule and settings["effective_activation"] == rule
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)

    asyncio.run(run())
    dispatcher.close()

    restarted = dispatcher_for(tmp_path, recipe, factory, live=live)

    async def after_restart() -> None:
        async with TestClient(TestServer(create_app(restarted, tokens=TOKEN))) as client:
            assert (await settings_of(client))["effective_activation"]["module"] == "always"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)
            # null follows the deployment's rule again.
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": None})
            assert (await response.json())["activation"] is None
            settings = await settings_of(client)
            assert settings["activation"] is None and settings["effective_activation"]["module"] == "never"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            missing = await client.get("/reef/scenarios/other/settings", headers=AUTH)
            assert missing.status == 404

    asyncio.run(after_restart())
    restarted.close()


@pytest.mark.integration
def test_the_evaluated_activation_needs_artifact_evaluation_in_either_order_and_a_plugin_rule_is_refused(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluated = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
    evaluation = {"harness": {"name": "terminus-2"}}

    async def update(client: TestClient, body: dict[str, Any]) -> tuple[int, str]:
        response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
        return response.status, await response.text()

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add")
            status, text = await update(client, {"activation": evaluated})
            assert status == 400 and "set artifact_evaluation" in text
            # The request is refused as a whole: a bad artifact_evaluation stores no activation either.
            status, _ = await update(client, {"activation": {"module": "never"}, "artifact_evaluation": {"x": 1}})
            assert status == 400
            assert (await settings_of(client))["activation"] is None

            # Both in one request, or artifact_evaluation first.
            assert (await update(client, {"activation": evaluated, "artifact_evaluation": evaluation}))[0] == 200
            assert (await update(client, {"activation": None, "artifact_evaluation": None}))[0] == 200
            assert (await update(client, {"artifact_evaluation": evaluation}))[0] == 200
            assert (await update(client, {"activation": evaluated}))[0] == 200
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, EvaluatedActivation)

            status, text = await update(client, {"artifact_evaluation": None})
            assert status == 400 and "set artifact_evaluation" in text
            settings = await settings_of(client)
            assert settings["artifact_evaluation"]["harness"]["name"] == "terminus-2"
            assert settings["activation"] == settings["effective_activation"] == evaluated

            # A scenario names built-in rules only: the client does not choose which code the service imports.
            plugin = {"module": "tests.support.activation_rule_plugin:ComponentRule", "config": {"component": "w"}}
            for refused in (plugin, "never", {"module": "evaluated", "config": {}}):
                status, _ = await update(client, {"activation": refused})
                assert status == 400, refused
            assert (await settings_of(client))["activation"] == evaluated

    asyncio.run(run())


@pytest.mark.unit
def test_a_scenario_under_a_deployment_evaluated_rule_without_artifact_evaluation_loads_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    evaluated = activation_reference({"module": "evaluated", "config": {"min_mean_score": 0.5}})
    dispatcher = dispatcher_for(
        tmp_path,
        Recipe(activation=evaluated),
        live=served_weights_live(ArtifactRuntime()),
    )
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        dispatcher.lifecycle.registry.get_or_create("s", allow_implicit_creation=True)
    assert "activates no new artifact" in caplog.text
    with pytest.raises(ValueError, match="set artifact_evaluation"):
        dispatcher.settings.set_evaluation_and_activation("s", artifact_evaluation=None, activation=None)
    dispatcher.close()


@pytest.mark.integration
def test_an_evaluation_that_a_recipe_asks_for_starts_once_and_gives_its_end_back(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.operations.recipe_calls.POLL_SECONDS", 0.05)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    calls = RecipeCalls()

    async def ended(trainer: str = "") -> CallFinished:
        for _ in range(600):
            taken = calls.take("s", trainer)
            if taken:
                (finished_call,) = taken
                return finished_call
            await asyncio.sleep(0.05)
        raise AssertionError("the call did not end")

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0, "sort": 0.0}))
        runner = RecipeCallRunner(dispatcher, calls, evaluations)
        async with TestClient(server) as client:
            runner.open()
            artifact_id = await created(client, tmp_path, "add", "sort")
            request = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            call = RecipeCall("s", "", StartEvaluation("round-1", request))
            calls.submit(call)
            first = await ended()
            assert first.call_id == "round-1" and first.error is None and first.result is not None
            assert first.result["mean_score"] == 0.5
            assert [task["task"] for task in first.result["evaluation"]["scores"]] == ["add", "sort"]
            stored = await finished(client, first.result["evaluation_id"])
            assert stored["state"] == "finished" and stored["mean_score"] == 0.5

            # The same call again, as after a restart of control, reads the first evaluation and starts no other.
            calls.submit(call)
            assert await ended() == first
            listed = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert [row["evaluation_id"] for row in listed["evaluations"]] == [first.result["evaluation_id"]]
            # Each read says which call of which trainer's recipe started it.
            summaries = await (await client.get("/reef/scenarios/s/evaluations?summary=true", headers=AUTH)).json()
            assert [row["recipe_call"] for row in summaries["evaluations"]] == [{"trainer": "", "call_id": "round-1"}]
            assert stored["recipe_call"] == {"trainer": "", "call_id": "round-1"}

            # Control gives a request that it refuses back as the call's error, to the trainer that asked.
            calls.submit(RecipeCall("s", "weights", StartEvaluation("round-2", {"harness": {"name": "terminus-2"}})))
            refused = await ended("weights")
            assert refused.call_id == "round-2" and refused.error is not None and "artifact_id" in refused.error
            assert runner.open_evaluations == {}
            await asyncio.to_thread(runner.close)

    asyncio.run(run())


@pytest.mark.integration
def test_reefs_processor_writes_the_rollouts_with_the_score_into_a_trajectory_set(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0, "sort": 0.0}))
        reads = evaluations.reads
        processor = ScoredRolloutProcessor(dispatcher.data.store, reads)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            request = {"evaluation_id": evaluation_id, "name": "rounds round 1", "min_score": 0.5}
            with pytest.raises(ValueError, match="is running"):
                await asyncio.to_thread(processor.start, "s", "s", "run-1", request)
            assert (await finished(client, evaluation_id))["state"] == "finished"

            # A subagent's conversation is a second trajectory of the same scored rollout.
            summary = EvaluationCallSummary(0, 0, 1, 1, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
            question = {"messages": [{"role": "user", "content": "check the sum"}]}
            reply = {"choices": [{"message": {"role": "assistant", "content": "correct"}}]}
            call = EvaluationCall(summary, question, reply)
            dispatcher.lifecycle.candidates.add_evaluation_call("s", evaluation_id, artifact_id, call)
            await asyncio.to_thread(processor.start, "s", "s", "run-1", request)
            result = processor.end("s", "s", "run-1")
            with pytest.raises(ReefError, match="ran in this process"):
                processor.end("s", "other", "run-1")
            restarted = ScoredRolloutProcessor(dispatcher.data.store, reads)
            await asyncio.to_thread(restarted.start, "s", "s", "run-1", request)
            assert restarted.end("s", "s", "run-1") == result
            assert result == {"set": result["set"], "read": 2, "kept": 1, "trajectory_count": 2}
            store = dispatcher.data.store
            (written,) = store.stored_sets.read("s", "trajectory_set", source_key="recipe-run:s:run-1")
            assert (written.name, written.attributes["title"]) == (result["set"], "rounds round 1")
            items = store.query("s", ItemFilter(kind="trajectory", trajectory_set=result["set"]))
            assert [item.content["extra"]["reef"]["evaluation"]["task"] for item in items] == ["add", "add"]
            assert len(items) == result["trajectory_count"], "a second start of the run writes no duplicate items"

            # Without min_score, every scored rollout stays; another run writes another set.
            await asyncio.to_thread(
                processor.start, "s", "s", "run-2", {"evaluation_id": evaluation_id, "name": "all"}
            )
            everything = processor.end("s", "s", "run-2")
            assert (everything["read"], everything["kept"]) == (2, 2) and everything["set"] != result["set"]
            assert everything["trajectory_count"] == 3

            for refused, message in (
                ({"evaluation_id": "none", "name": "x"}, "has no evaluation 'none'"),
                ({"evaluation_id": evaluation_id}, "name is the non-empty title"),
                ({"evaluation_id": evaluation_id, "name": "x", "min_score": "high"}, "min_score is a number"),
                ({"evaluation_id": evaluation_id, "name": "x", "steps": []}, "is {evaluation_id, name, min_score"),
            ):
                with pytest.raises(ValueError, match=message):
                    processor.start("s", "s", "run-3", refused)
            with pytest.raises(ReefError, match="ran in this process"):
                processor.end("s", "s", "run-3")

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (CANCELLED_ERROR, "cancelled"),
        ("too many rollouts failed: 7 of 10 ended (70%), over the limit of 50%", "failure_stop"),
        ("too many rollouts failed: 2 unstarted rollouts wait for a resume", "failure_stop"),
        (STOPPED_ERROR, "service_stopped"),
        (ROLLOUTS_LOST_ERROR, "rollouts_lost"),
        ("the candidate did not load", None),
    ],
)
def test_the_stored_reason_says_why_an_evaluation_stopped_and_an_older_one_reads_it_from_its_error(error, reason):
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    # An evaluation that an older Reef failed has no stored reason: the reason comes from its error text.
    older = StoredEvaluation("e1", "service-a", request, "failed", 10.0, 12.0, error=error)
    assert evaluation_stop_reason(older) == reason
    # The stored reason decides, whatever the text says: an edited message does not change what a retry does.
    for stored_reason in ("cancelled", "failure_stop", "service_stopped", "rollouts_lost"):
        assert evaluation_stop_reason(replace(older, stop_reason=stored_reason)) == stored_reason
        reworded = replace(older, error="a new wording", stop_reason=stored_reason)
        assert evaluation_stop_reason(reworded) == stored_reason
    assert evaluation_stop_reason(replace(older, error="a new wording")) is None
    # An evaluation that has not failed has no reason.
    assert evaluation_stop_reason(StoredEvaluation("e1", "service-a", request, "running", 10.0)) is None


@pytest.mark.integration
@pytest.mark.parametrize("override", [None, {"replicas": 4}])
def test_evaluation_candidate_config_survives_withdrawal_without_changing_live_settings(
    dispatcher_stack, tmp_path, monkeypatch, override
):
    runtime = ArtifactRuntime()

    def check(fields):
        if set(fields) - {"replicas"}:
            raise ValueError("unknown engine field")
        return dict(fields)

    monkeypatch.setattr(runtime, "serving_config", check)

    def evaluation_model(artifact, *, serving_config):
        return PolicyModel(f"candidate-{serving_config['replicas']}")

    received = []

    def request_payload(payload, *, serving_config):
        received.append(dict(serving_config))
        return dict(payload)

    monkeypatch.setattr(runtime, "evaluation_model", evaluation_model)
    monkeypatch.setattr(runtime.handler, "request_payload", request_payload)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            dispatcher.settings.set_serving_config("s", {"weights": {"replicas": 2}})
            dispatcher.serving.set_served("s", {})
            routes = dispatcher.coordination.served_models
            assert routes.read_serving_config("s") == {}
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
                "start_id": "snapshot",
            }
            if override is not None:
                body["serving_config"] = override
            path = "/reef/scenarios/s/evaluations"
            response = await client.post(path, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            dispatcher.settings.set_serving_config("s", {"weights": {"replicas": 3}})
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            expected = override or {"replicas": 2}
            assert runtime.serve_configs == [expected] * 2
            assert received == [expected] * 2
            assert answer["policy_evaluation"]["model"]["name"] == f"candidate-{expected['replicas']}"
            assert runtime.evaluations == [("s", accepted["evaluation_id"])] * 2
            assert routes.read_scenario("s") == {}
            assert routes.read_serving_config("s") == {}
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.served_serving_config() == {"replicas": 3}
            changed = {**body, "serving_config": {"replicas": 5}}
            assert (await client.post(path, headers=AUTH, json=changed)).status == 409
            for invalid in [None, [], {"unknown": 3}]:
                bad = {**body, "start_id": "refused", "serving_config": invalid}
                assert (await client.post(path, headers=AUTH, json=bad)).status == 400

    asyncio.run(run())


@pytest.mark.integration
def test_recipe_cancels_only_its_existing_evaluation(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    calls = RecipeCalls()
    evaluations = assemble_evaluations(dispatcher)
    runner = RecipeCallRunner(dispatcher, calls, evaluations)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact = await created(client, tmp_path, "add", "sort")
            request = {"artifact_id": artifact, "harness": {"name": "terminus-2"}}
            runner.make(RecipeCall("s", "", StartEvaluation("trial", request)))
            [(scenario, evaluation_id)] = runner.open_evaluations
            runner.make(RecipeCall("s", "other", StartEvaluation("trial", request, cancel=True)))
            assert calls.take("s", "other")[0].error == "no evaluation matches this recipe call"
            assert [(scenario, evaluation_id)] == list(runner.open_evaluations)
            for _ in range(2):
                runner.make(RecipeCall("s", "", StartEvaluation("trial", request, cancel=True)))
                runner.end_evaluations()
                [end] = calls.take("s", "")
                assert end.cancelled_id == evaluation_id and end.error == CANCELLED_ERROR
            listed = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert [row["evaluation_id"] for row in listed["evaluations"]] == [evaluation_id]

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("keyed", [False, True])
def test_dedicated_evaluation_admits_no_rollouts_until_its_one_server_is_ready(
    dispatcher_stack, tmp_path, monkeypatch, keyed
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    entered, ready = threading.Event(), threading.Event()
    serve = runtime.serve_artifact

    def start(*args, **kwargs):
        entered.set()
        assert ready.wait(15)
        return serve(*args, **kwargs)

    monkeypatch.setattr(runtime, "serve_artifact", start)

    async def run():
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "serving_config": {"dedicated_evaluation": True},
                "rollouts_per_task": 4,
                "max_concurrent_rollouts": 2,
            }
            route = "/reef/scenarios/s/evaluations"
            if keyed:
                body["start_id"] = "dedicated"
            try:
                response = await client.post(route, headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                evaluation_id = (await response.json())["evaluation_id"]
                assert await asyncio.to_thread(entered.wait, 8)
                if keyed:
                    replay = await client.post(route, headers=AUTH, json=body)
                    assert (await replay.json())["evaluation_id"] == evaluation_id
                assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)
                pending = await (await client.get(f"{route}/{evaluation_id}", headers=AUTH)).json()
                assert pending["progress"]["running"] == 0
            finally:
                ready.set()
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["mean_score"] == 1.0
            assert runtime.served == [artifact_id]
            assert runtime.handler.artifact_ids == [artifact_id] * 4

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("sandbox", ["docker", "e2b"])
def test_a_dedicated_start_survives_control_restart_and_cannot_admit_after_cancellation(
    dispatcher_stack, tmp_path, monkeypatch, sandbox
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    entered = [threading.Event() for _ in range(3)]
    ready = [threading.Event() for _ in entered]
    serve = runtime.serve_artifact
    attempts = iter(range(len(entered)))

    def start(*args, **kwargs):
        index = next(attempts)
        entered[index].set()
        assert ready[index].wait(15)
        return serve(*args, **kwargs)

    monkeypatch.setattr(runtime, "serve_artifact", start)

    async def run():
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": sandbox,
                "serving_config": {"dedicated_evaluation": True},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
                "start_id": "preparation",
            }
            try:
                evaluation_id = evaluations.start("s", body).evaluation_id
                assert await asyncio.to_thread(entered[0].wait, 8)
                evaluations.cancel("s", evaluation_id)
                assert evaluations.reads.preparation(evaluation_id).cancelled
                # Replay a cancellation interrupted between its terminal write and its progress write.
                evaluations.results.close()
                with dispatcher.lifecycle.access.locked("s") as current:
                    store = current.store.evaluations
                    previous = store.read(evaluation_id)
                    store.reopen(evaluation_id)
                    store.fail(evaluation_id, error=previous.error, finished_at=time.time(), stop_reason="cancelled")
                    assert store.ended_progress([evaluation_id]) == {}
                evaluations.results.settle("s", evaluation_id)
                with dispatcher.lifecycle.access.locked("s") as current:
                    progress = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
                    assert (progress["total"], progress["ended"]) == (2, 0)
                evaluations.results.open()
                evaluations.run_again("s", evaluation_id, "resume")
                # The old attempt returns after resume. Its answer cannot release the new attempt.
                ready[0].set()
                assert await asyncio.to_thread(entered[1].wait, 8)
                evaluations.results.close()
                evaluations.results.due_settles.clear()
                evaluations.results.open()
                evaluations.results.settle("s", evaluation_id)
                assert not queue.items(EVALUATIONS_QUEUE)
                ready[1].set()
                if sandbox == "e2b":
                    template = await taken(queue, kind=TASK_TEMPLATE_KIND)
                    assert not queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)
                    queue.finish(EVALUATIONS_QUEUE, template.id, "w", {})
                first = await taken(queue)
                assert len(queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)) == 1
                # The endpoint is still needed even after its own queue retention window.
                with monkeypatch.context() as patched:
                    patched.setattr(work_retention, "time", SimpleNamespace(time=lambda: time.time() + 1000000))
                    # Only the sweep sees the later time: the serving worker would find its lease expired.
                    sweeping = threading.get_ident()
                    patched.setattr(
                        queue.database,
                        "current_time",
                        lambda: time.time() + (1000000 if threading.get_ident() == sweeping else 0),
                    )
                    dispatcher.lifecycle.sweeper.sweep()
                assert evaluations.reads.preparation(evaluation_id).state == "finished"
                evaluations.cancel("s", evaluation_id)
                evaluations.run_again("s", evaluation_id, "resume")
                assert await asyncio.to_thread(entered[2].wait, 8)
                assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]) is None
                ready[2].set()
                resumed = await taken(queue)
                assert resumed.id == first.id and resumed.attempt_count == first.attempt_count + 1
            finally:
                for event in ready:
                    event.set()

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("queue_ahead_seconds", [-3600.0, 0.0, 3600.0])
def test_dedicated_start_failure_ends_the_evaluation_without_failing_any_rollout(
    dispatcher_stack, tmp_path, monkeypatch, queue_ahead_seconds
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    runtime.serve_error = "server refused the weights"
    # The queue's clock can differ from the clock of this process, which gives an evaluation its start and end. It is set
    # before the workers start, so that no lease sees it change.
    monkeypatch.setattr(SQLiteCoordinationDatabase, "current_time", lambda self: time.time() + queue_ahead_seconds)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))

    async def run():
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "serving_config": {"dedicated_evaluation": True},
            }
            evaluation_id = evaluations.start("s", body).evaluation_id
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "failed" and "server refused the weights" in answer["error"]
            assert answer["progress"]["failed"] == 0
            assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE)
            # Restart with a terminal server failure and no progress row for this end.
            evaluations.results.close()
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.reopen(evaluation_id)
                failed = store.fail(evaluation_id, error=answer["error"], finished_at=time.time())
                assert store.ended_progress([evaluation_id]) == {}
            evaluations.results.open()
            async with asyncio.timeout(5):
                while True:
                    with dispatcher.lifecycle.access.locked("s") as current:
                        recovered = current.store.evaluations.ended_progress([evaluation_id])
                    if evaluation_id in recovered:
                        break
                    await asyncio.sleep(0.05)
            assert recovered[evaluation_id][0] == failed.finished_at
            assert recovered[evaluation_id][1]["failed"] == 0
            runtime.serve_error = None
            evaluations.run_again("s", evaluation_id, "resume")
            assert (await finished(client, evaluation_id))["state"] == "finished"

    asyncio.run(run())


@pytest.mark.integration
def test_partial_append_many_failure_cancels_already_queued_rollouts(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    real_append_many = queue.append_many

    def fail_after_first(works, *, now=None):
        real_append_many(works[:1], now=now)
        raise RuntimeError("second append failed")

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            monkeypatch.setattr(queue, "append_many", fail_after_first)
            response = await client.post(
                "/reef/scenarios/s/evaluations",
                headers=AUTH,
                json={"artifact_id": artifact_id, "harness": {"name": "terminus-2"}},
            )
            assert response.status == 500
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 1
            assert items[0].state == "failed" and items[0].cancelled

    asyncio.run(run())

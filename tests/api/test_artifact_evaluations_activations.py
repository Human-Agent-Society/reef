"""Activation rules of artifact evaluations, and activations that wait for a commit."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.activation.activations import ACTIVATION_ATTEMPTS
from reef.core.errors import CommitPendingError, InternalError
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate
from reef.protocol.evaluation.scores import RolloutScore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    created,
    finished,
    settings_of,
)
from tests.support.polling import async_wait_until, wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def test_an_activation_that_waits_for_a_commit_is_tried_again_until_the_commit_is_done(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 0.05)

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
            await async_wait_until(lambda: len(tries) >= 3)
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
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 60.0)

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
        key, waiting = next(iter(results.activations.due_activations.items()))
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
    monkeypatch.setattr("reef.control.evaluations.activation.activations.ACTIVATION_RETRY_SECONDS", 0.01)
    request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
    results.activations.retry_later("s", request, tries=1, order=1, commit_number=None)
    results.open()
    try:
        wait_until(lambda: bool(called) and not results.activations.due_activations)
        # The reader took the waiting activation, logged its failure, and goes on reading.
        assert called == [("s", "a1", "weights")]
        assert results.activations.due_activations == {}
        assert results.reader.thread is not None and results.reader.thread.is_alive()
    finally:
        results.close()


@pytest.mark.integration
def test_a_scenario_activation_overrides_the_default_rule_and_applies_again_after_a_restart(
    tmp_path: Path,
) -> None:
    live = served_weights_live(ArtifactRuntime())
    (tmp_path / "initial").mkdir()
    # The in-memory repository keeps its registrations in its factory: a restart reuses it.
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, factory=factory, live=live)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            active = await created(client, tmp_path, "add")
            assert await settings_of(client) == {
                "scenario": "s",
                "artifact_evaluation": None,
                "activation": None,
                "effective_activation": {"module": "always", "config": {}},
                "serving_config": {},
                "effective_serving_config": {"weights": {}},
                "serves": True,
                "served": {"weights": {active: 100}},
                "model": None,
                "start": {"kind": "default", "inputs": {}},
                "job_parameters": {"trajectory": {}, "task": {}},
            }
            rule = {"module": "never", "config": {}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": rule})
            assert response.status == 200, await response.text()
            assert await response.json() == {"scenario": "s", "activation": rule}
            settings = await settings_of(client)
            assert settings["activation"] == rule and settings["effective_activation"] == rule
            assert isinstance(dispatcher.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            # A client that still sends the setting of an earlier Reef gets a refusal, and the rule stays.
            body = {"activation": {"module": "always", "config": {"review_kinds": ["skill"]}}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
            assert response.status == 400
            assert "takes no config, got review_kinds" in await response.text()
            assert (await settings_of(client))["activation"] == rule

    asyncio.run(run())
    dispatcher.close()

    restarted = dispatcher_for(tmp_path, factory=factory, live=live)

    async def after_restart() -> None:
        async with TestClient(TestServer(create_app(restarted, tokens=TOKEN))) as client:
            assert (await settings_of(client))["effective_activation"]["module"] == "never"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, NeverActivate)
            # null follows the default rule again.
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": None})
            assert (await response.json())["activation"] is None
            settings = await settings_of(client)
            assert settings["activation"] is None and settings["effective_activation"]["module"] == "always"
            assert isinstance(restarted.lifecycle.registry.get_loaded("s").activation_rule, AlwaysActivate)
            missing = await client.get("/reef/scenarios/other/settings", headers=AUTH)
            assert missing.status == 404

    asyncio.run(after_restart())
    restarted.close()


@pytest.mark.integration
def test_repairing_a_stored_evaluated_rule_stops_the_warning_without_replacing_the_active_artifact(
    dispatcher_stack, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluated = {"module": "evaluated", "config": {"min_mean_score": 0.5}}
    original = dispatcher.lifecycle.create_scenario("s")[0].serving_artifact_id()
    settings = dispatcher.storage.read_settings("s")
    dispatcher.storage.write_settings("s", replace(settings, activation=evaluated))
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        broken = dispatcher.lifecycle.registry.reload("s")
    assert "activates no new artifact" in caplog.text
    assert broken.serving_artifact_id() == original
    assert dispatcher.storage.read_settings("s").activation == evaluated
    dispatcher.storage.write_settings("s", settings)
    caplog.clear()
    with caplog.at_level("WARNING", logger="reef.control.scenario.registry"):
        repaired = dispatcher.lifecycle.registry.reload("s")
    assert "activates no new artifact" not in caplog.text
    assert repaired.serving_artifact_id() == original
    assert dispatcher.storage.read_settings("s").activation == settings.activation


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

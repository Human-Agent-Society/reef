"""Artifact evaluations on a dedicated candidate server."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.workers import work_retention
from reef.core.evaluation.policy import PolicyModel
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
    taken,
)
from tests.support.polling import async_wait_for_value
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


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
            dispatcher.settings.change_settings("s", {"serving_config": {"weights": {"replicas": 2}}})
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
            dispatcher.settings.change_settings("s", {"serving_config": {"weights": {"replicas": 3}}})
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
        assert ready.wait(60)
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
                assert await asyncio.to_thread(entered.wait, 30)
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
        assert ready[index].wait(60)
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
                assert await asyncio.to_thread(entered[0].wait, 30)
                evaluations.cancel("s", evaluation_id)
                assert evaluations.reads.work.preparation(evaluation_id).cancelled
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
                assert await asyncio.to_thread(entered[1].wait, 30)
                evaluations.results.close()
                evaluations.results.schedule.due.clear()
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
                assert evaluations.reads.work.preparation(evaluation_id).state == "finished"
                evaluations.cancel("s", evaluation_id)
                evaluations.run_again("s", evaluation_id, "resume")
                assert await asyncio.to_thread(entered[2].wait, 30)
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

            async def recovered_progress() -> dict[str, tuple[float, dict[str, Any]]] | None:
                with dispatcher.lifecycle.access.locked("s") as current:
                    return current.store.evaluations.ended_progress([evaluation_id]) or None

            recovered = await async_wait_for_value(recovered_progress)
            assert recovered[evaluation_id][0] == failed.finished_at
            assert recovered[evaluation_id][1]["failed"] == 0
            runtime.serve_error = None
            evaluations.run_again("s", evaluation_id, "resume")
            assert (await finished(client, evaluation_id))["state"] == "finished"

    asyncio.run(run())

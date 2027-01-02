"""Artifact evaluation starts, admission and sampling tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from aiohttp.test_utils import TestClient, TestServer
from yarl import URL

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import STOPPED_ERROR
from reef.core.errors import ServiceUnavailableError
from reef.core.evaluation.requests import ArtifactEvaluationSettings
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.local_tasks import files_digest
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.automatic import NewArtifact
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationStore,
    KeyedEvaluationStore,
)
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    JudgingLab,
    ModelCallingLab,
    created,
    evaluating_server,
    finished,
)
from tests.support.harbor_tasks import task_for
from tests.support.polling import async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_package_capabilities_use_no_model_or_work(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    path = "/reef/scenarios/s/evaluation-capabilities?harbor_packages="

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add")
            assert (await client.get(path + "invalid", headers=AUTH)).status == 400
            monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"docker":"workspace"}')
            details = await client.get(path + "1", headers=AUTH)
            assert details.headers["Cache-Control"] == "no-store"
            assert (await details.json())["harbor_packages"] == {
                "source": "workspace",
                "standalone": True,
                "services": True,
                "task_services": False,
            }
            monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", "{}")
            disabled = await client.get(path + "1", headers=AUTH)
            assert (await disabled.json())["harbor_packages"] == {
                "source": "disabled",
                "standalone": False,
                "services": False,
                "task_services": False,
            }
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()

    asyncio.run(run())


@pytest.mark.integration
def test_evaluation_start_id_replays_one_evaluation_and_rejects_a_different_request(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    route = "/reef/scenarios/s/evaluations"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            capability = await client.get("/reef/scenarios/s/evaluation-capabilities", headers=AUTH)
            assert capability.status == 200 and await capability.json() == {
                "evaluation_start_id": True,
                "evaluation_start_lookup": True,
                "expected_inputs_digest": True,
                "automatic_inputs_digest": True,
            }
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "start_id": "request-1"}
            responses = await asyncio.gather(
                client.post(route, headers=AUTH, json=body),
                client.post(route, headers=AUTH, json=dict(reversed(tuple(body.items())))),
            )
            assert [response.status for response in responses] == [202, 202]
            first, second = [await response.json() for response in responses]
            assert first["recipe_call"] is None
            claimed = await client.post(
                route,
                headers=AUTH,
                json={**body, "start_id": "request-0", "recipe_call": {"trainer": "", "call_id": "x"}},
            )
            assert claimed.status == 400
            evaluation_id = first["evaluation_id"]
            assert second["evaluation_id"] == evaluation_id
            conflict = await client.post(route, headers=AUTH, json={**body, "rollouts_per_task": 1})
            assert conflict.status == 409
            for invalid_id in ("", " \t"):
                invalid = await client.post(route, headers=AUTH, json={**body, "start_id": invalid_id})
                assert invalid.status == 400
            cancelled = await client.post(f"{route}/{evaluation_id}/cancel", headers=AUTH)
            assert cancelled.status == 200
            replay = await client.post(route, headers=AUTH, json=body)
            assert replay.status == 202
            accepted = await replay.json()
            assert accepted["evaluation_id"] == evaluation_id and accepted["state"] == "failed"
            assert len(dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1
            other_artifact = await created(client, tmp_path / "other", "sort", scenario_name="other")
            separate = await client.post(
                "/reef/scenarios/other/evaluations", headers=AUTH, json={**body, "artifact_id": other_artifact}
            )
            assert separate.status == 202
            assert (await separate.json())["evaluation_id"] != evaluation_id

    asyncio.run(run())


@pytest.mark.integration
def test_a_lost_start_response_is_found_by_its_start_id_without_new_work(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:

            def starts(scenario: str, start_id: str) -> URL:
                escaped = quote(start_id, safe="")
                return URL(f"/reef/scenarios/{scenario}/evaluation-starts/{escaped}", encoded=True)

            async def started(scenario: str, body: dict[str, object]) -> str:
                response = await client.post(f"/reef/scenarios/{scenario}/evaluations", headers=AUTH, json=body)
                assert response.status == 202, await response.text()
                return (await response.json())["evaluation_id"]

            body = {"artifact_id": await created(client, tmp_path, "add"), "harness": {"name": "terminus-2"}}
            # Keys that a path can lose: separators, escapes, a query, a fragment and line breaks.
            keys = ("nightly/1", "/a//b/", "a%2Fb", "a?b#c", "a+b c", "a\r\nb\n", "\u00e9\u2028", "x" * 256)
            accepted = {key: await started("s", {**body, "start_id": key}) for key in keys}
            other_artifact = await created(client, tmp_path / "other", "sort", scenario_name="other")
            other = await started("other", {**body, "artifact_id": other_artifact, "start_id": "nightly/1"})
            newest = await client.get("/reef/scenarios/s/evaluations?limit=1&summary=true", headers=AUTH)
            [listed] = (await newest.json())["evaluations"]
            assert listed["start_id"] != "nightly/1"

            work = dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE)
            for key in (*keys, *keys):
                found = await client.get(starts("s", key), headers=AUTH)
                assert found.status == 200, (key, await found.text())
                assert found.headers["Cache-Control"] == "no-store"
                assert await found.json() == {"start_id": key, "evaluation_id": accepted[key], "pending": False}
            elsewhere = await client.get(starts("other", "nightly/1"), headers=AUTH)
            assert (await elsewhere.json())["evaluation_id"] == other
            assert (await client.get(starts("s", "nightly/1"))).status == 401
            for scenario, key, status in (
                ("s", "unknown", 404),
                ("other", "a?b#c", 404),
                ("missing", "nightly/1", 404),
                ("s", "x" * 257, 400),
                ("s", "a\0", 400),
                ("s", " ", 400),
            ):
                assert (await client.get(starts(scenario, key), headers=AUTH)).status == status, (scenario, key)
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE) == work

            conflict = await client.post(
                "/reef/scenarios/s/evaluations",
                headers=AUTH,
                json={**body, "start_id": "nightly/1", "rollouts_per_task": 2},
            )
            assert conflict.status == 409
            assert (await client.delete("/reef/scenarios/other", headers=AUTH)).status < 300
            assert (await client.get(starts("other", "nightly/1"), headers=AUTH)).status == 404

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_answers_the_labels_of_its_start(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    route = "/reef/scenarios/s/evaluations"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:

            async def answered(status: int, method: str, path: str, body: object = None) -> dict[str, Any]:
                response = await client.request(method, path, headers=AUTH, json=body)
                assert response.status == status, await response.text()
                return await response.json()

            base = {"artifact_id": await created(client, tmp_path, "add"), "harness": {"name": "terminus-2"}}
            for invalid in (None, {"Title": "Nightly math"}, {"title": 1}):
                await answered(400, "POST", route, {**base, "labels": invalid})
            assert (await answered(200, "GET", route))["evaluations"] == []
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()

            labels = {"team": "evals", "title": "Nightly math"}
            body = {**base, "start_id": "labelled", "labels": labels}
            first = await answered(202, "POST", route, body)
            assert first["labels"] == labels
            # The start ID identifies the labels too, in any order of their names.
            reordered = dict(reversed(tuple(labels.items())))
            again = await answered(202, "POST", route, {**body, "labels": reordered})
            assert again["evaluation_id"] == first["evaluation_id"]
            for other in ({"title": "Nightly math"}, {**labels, "run": "2"}, {**labels, "team": "math"}):
                await answered(409, "POST", route, {**body, "labels": other})
            await answered(409, "POST", route, {**base, "start_id": "labelled"})
            assert len(dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1

            evaluation = f"{route}/{first['evaluation_id']}"
            assert (await answered(200, "GET", evaluation))["labels"] == labels
            assert (await answered(200, "POST", f"{evaluation}/cancel"))["labels"] == labels
            # The second summary comes from the cache of ended evaluations.
            for query in ("", "?summary=true", "?summary=true"):
                assert (await answered(200, "GET", route + query))["evaluations"][0]["labels"] == labels
            await answered(400, "POST", f"{evaluation}/resume", {"labels": {}})
            assert (await answered(202, "POST", f"{evaluation}/resume"))["labels"] == labels

            # Without labels, the start keeps the fingerprint of a Reef that knows none.
            plain = await answered(202, "POST", route, {**base, "start_id": "plain"})
            assert plain["labels"] == {}
            canonical = json.dumps(base, sort_keys=True, separators=(",", ":"))
            with dispatcher.lifecycle.access.locked("s") as current:
                evaluations = current.store.evaluations
                assert isinstance(evaluations, KeyedEvaluationStore)
                started = evaluations.read_started("plain", hashlib.sha256(canonical.encode()).hexdigest())
            assert started is not None and started[0].evaluation_id == plain["evaluation_id"]
            # A start without an ID keeps its labels too, with a shared server and with its own.
            for serving in ({}, {"serving_config": {"dedicated_evaluation": True}}):
                unkeyed = await answered(202, "POST", route, {**base, **serving, "labels": labels})
                assert (await answered(200, "GET", f"{route}/{unkeyed['evaluation_id']}"))["labels"] == labels
            automatic = {"harness": {"name": "terminus-2"}, "labels": labels}
            update = "/reef/scenarios/s/update"
            for invalid in (None, {"Title": "Nightly math"}, {"title": 1}):
                await answered(400, "POST", update, {"artifact_evaluation": {**automatic, "labels": invalid}})
            stored = await answered(200, "POST", update, {"artifact_evaluation": automatic})
            assert stored["artifact_evaluation"]["labels"] == labels
            # A Reef that knows no labels of settings can still read settings without them.
            plain = await answered(200, "POST", update, {"artifact_evaluation": {**automatic, "labels": {}}})
            assert "labels" not in plain["artifact_evaluation"]

    asyncio.run(run())


@pytest.mark.integration
def test_a_store_without_keyed_starts_keeps_unkeyed_evaluations(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluation_store = SQLiteScenarioDatabase.evaluation_store

    def open_legacy_store(
        database: SQLiteScenarioDatabase, task_files: TaskFileStore | None = None
    ) -> EvaluationStore:
        store = evaluation_store(database, task_files)

        class LegacyStore(EvaluationStore):
            create = staticmethod(store.create)
            begin = staticmethod(store.begin)
            finish = staticmethod(store.finish)
            fail = staticmethod(store.fail)
            reopen = staticmethod(store.reopen)
            limit_rollouts = staticmethod(store.limit_rollouts)
            read = staticmethod(store.read)
            newest = staticmethod(store.newest)

        return LegacyStore()

    monkeypatch.setattr(SQLiteScenarioDatabase, "evaluation_store", open_legacy_store)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            route = "/reef/scenarios/s/evaluations"
            capability = await client.get("/reef/scenarios/s/evaluation-capabilities", headers=AUTH)
            assert capability.status == 200 and await capability.json() == {
                "evaluation_start_id": False,
                "evaluation_start_lookup": False,
                "expected_inputs_digest": True,
                "automatic_inputs_digest": True,
            }
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            unsupported = await client.post(route, headers=AUTH, json={**body, "start_id": "request-1"})
            assert unsupported.status == 501
            lookup = await client.get("/reef/scenarios/s/evaluation-starts/request-1", headers=AUTH)
            assert lookup.status == 501
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()
            unkeyed = await client.post(route, headers=AUTH, json=body)
            assert unkeyed.status == 202
            accepted = await unkeyed.json()
            cancelled = await client.post(f"{route}/{accepted['evaluation_id']}/cancel", headers=AUTH)
            assert cancelled.status == 200
            resumed = await client.post(f"{route}/{accepted['evaluation_id']}/resume", headers=AUTH)
            assert resumed.status == 202

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("interruption", ["before_append", "after_append", "cancelled", "expired"])
def test_a_pending_evaluation_start_recovers_after_an_interrupted_append(
    dispatcher_stack, tmp_path: Path, monkeypatch, interruption: str
) -> None:
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, factory=factory, live=served_weights_live(ArtifactRuntime()))
    )
    if interruption == "expired":
        monkeypatch.setattr(dispatcher, "work_retention_seconds", 0.000001)
    evaluations = assemble_evaluations(dispatcher, pin_task_files=True)
    evaluation_reads = evaluations.reads
    original_append = dispatcher.coordination.work_queue.append
    restored_body: dict[str, object] = {}
    accepted_digest = ""

    async def interrupted() -> str:
        nonlocal accepted_digest
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            original = dispatcher.data.store.read("s", "add")
            assert original is not None
            accepted_digest = original.digest
            restored_body.update(artifact_id=artifact_id, harness={"name": "terminus-2"}, start_id="request-1")

            def interrupt(work: NewWork) -> WorkItem:
                if work.queue != EVALUATIONS_QUEUE:
                    return original_append(work)
                if interruption in ("after_append", "expired"):
                    original_append(work)
                raise RuntimeError("control stopped before it confirmed the append")

            with monkeypatch.context() as patch:
                patch.setattr(dispatcher.coordination.work_queue, "append", interrupt)
                with pytest.raises(RuntimeError, match="control stopped"):
                    evaluations.start("s", restored_body)
            [stored] = evaluation_reads.newest("s")
            queued = dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            for _ in range(2):
                # The lookup reports the unfinished start and leaves its recovery to control.
                assert evaluation_reads.find_start("s", "request-1") == AcceptedStart(
                    "request-1", stored.evaluation_id, pending=True
                )
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == queued
            if interruption == "after_append":
                replay = evaluations.start("s", restored_body)
                assert replay.evaluation_id == stored.evaluation_id
                assert len(dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1
            if interruption == "cancelled":
                cancelled = await client.post(
                    f"/reef/scenarios/s/evaluations/{stored.evaluation_id}/cancel", headers=AUTH
                )
                assert cancelled.status == 200
            if interruption == "expired":
                with dispatcher.lifecycle.access.locked("s"):
                    worker = "first-worker"
                    first = dispatcher.coordination.work_queue.take(
                        EVALUATIONS_QUEUE, worker, [EVALUATION_ROLLOUT_KIND]
                    )
                    assert first is not None
                    dispatcher.coordination.work_queue.start(EVALUATIONS_QUEUE, first.id, worker)
                    dispatcher.coordination.work_queue.finish(
                        EVALUATIONS_QUEUE, first.id, worker, {"score": RolloutScore(1.0).to_json()}
                    )
                    dispatcher.coordination.work_queue.maintenance.delete_final(finished_before=time.time())
                    assert dispatcher.coordination.work_queue.read(EVALUATIONS_QUEUE, first.id) is None
                    replay = evaluations.start("s", restored_body)
                    assert replay.evaluation_id == stored.evaluation_id
                    assert replay.state == "failed" and replay.error == STOPPED_ERROR
                    assert replay.stop_reason == "service_stopped"
                    assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            if interruption == "before_append":
                replacement = write_harbor_task(task_for("add", "record-2", 9000), tmp_path / "changed")
                changed = dispatcher.data.store.replace_task("s", "add", replacement)
                assert changed.digest != accepted_digest
            return stored.evaluation_id

    evaluation_id = asyncio.run(interrupted())
    if interruption in ("after_append", "expired"):
        return

    restarted = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, factory=factory, live=served_weights_live(ArtifactRuntime()))
    )

    async def after_restart() -> None:
        server, restored_evaluations = evaluating_server(restarted, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            if interruption == "cancelled":
                restored_evaluations.results.fail_stopped()
                assert not restarted.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
                resumed = await client.post(f"/reef/scenarios/s/evaluations/{evaluation_id}/resume", headers=AUTH)
                assert resumed.status == 202, await resumed.text()
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            replay = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=restored_body)
            assert replay.status == 202
            assert (await replay.json())["evaluation_id"] == evaluation_id
            [rollout] = restarted.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert restored_evaluations.reads.find_start("s", "request-1") == AcceptedStart(
                "request-1", evaluation_id, pending=False
            )
            path = LocalCandidateEndpoints(restarted.lifecycle.candidates).task_version(rollout_of(rollout))[0]
            assert files_digest(path) == accepted_digest

    asyncio.run(after_restart())


@pytest.mark.integration
def test_a_model_artifact_is_evaluated_with_the_configured_harness_on_the_snapshot_it_names(
    dispatcher_stack, tmp_path: Path
) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    lab = ModelCallingLab({"add": 1.0, "sort": 0.0}, failing=frozenset({"broken"}))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "broken", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            assert accepted["state"] == "running" and accepted["request"]["component"] == "weights"
            assert (dispatcher.lifecycle.candidates.candidate_task("s", "add") / "task.toml").is_file()
            with pytest.raises(ReefError, match="uses no task"):
                dispatcher.lifecycle.candidates.candidate_task("s", "missing")
            # A worker in another Pod finds each task by its name: a path here would mean nothing there.
            queued = dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert queued and all("task_path" not in item.payload for item in queued)

            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"] == {
                "harness": {"base": "terminus-2", "plugin": {}},
                "model": {"name": "base", "adapter": f"sampler:{artifact_id}"},
                "scores": [
                    {"task": "add", "scores": [1.0, 1.0]},
                    {"task": "broken", "scores": ["failed", "failed"]},
                    {"task": "sort", "scores": [0.0, 0.0]},
                ],
            }
            assert answer["mean_score"] == 0.5
            assert runtime.handler.artifact_ids == [artifact_id] * 4, "every call samples the evaluated artifact"
            assert runtime.handler.models == [f"engine:{artifact_id}"] * 4, "every call names the engine's model"
            # Each broken rollout's sandbox does not start: it reaches no model, so all 3 of its attempts run.
            assert runtime.served == [artifact_id] * 10, "inference serves the candidate before each trial"
            newest = dispatcher.coordination.serving_requests.current_request("s").payload.get("serving_config", {})
            assert runtime.serve_scenarios == ["s"] * 10 and runtime.serve_configs == [newest] * 10, (
                "inference serves the candidate with the config of the scenario's newest request"
            )
            routes = dispatcher.coordination.served_models.read_scenario("s")
            assert set(routes) == {
                "active",
                artifact_id,
            }, "the active artifact's two names, and no route of the evaluation"
            rollouts_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/rollouts"
            rollouts = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert [(rollout["task"], rollout["repeat"], rollout["score"]) for rollout in rollouts] == [
                ("add", 0, 1.0),
                ("add", 1, 1.0),
                ("broken", 0, None),
                ("broken", 1, None),
                ("sort", 0, 0.0),
                ("sort", 1, 0.0),
            ]
            assert [rollout["state"] for rollout in rollouts] == ["finished"] * 2 + ["failed"] * 2 + ["finished"] * 2
            assert [rollout["rewards"] for rollout in rollouts] == [{"reward": 1.0}] * 2 + [None] * 2 + [
                {"reward": 0.0}
            ] * 2
            assert [rollout["error"] for rollout in rollouts if rollout["task"] == "broken"] == [
                "ReefError: the rollout reached no model: the sandbox did not start"
            ] * 2
            assert all(rollout["started_at"] <= rollout["ended_at"] for rollout in rollouts)
            one_call = {"count": 1, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}
            assert [rollout["calls"] for rollout in rollouts] == [one_call, one_call, None, None, one_call, one_call]
            calls_route = f"{rollouts_route}/0/1/calls"
            # The polled routes read the calls' metadata only: every query is without content, and nothing is read.
            store = dispatcher.data.store
            reads: list[tuple[str, bool]] = []
            query, read_many = store.query, store.read_many

            def spied_query(*args: Any, **kwargs: Any) -> Any:
                reads.append(("query", kwargs.get("content", True)))
                return query(*args, **kwargs)

            def spied_read_many(*args: Any, **kwargs: Any) -> Any:
                reads.append(("read_many", kwargs.get("content", True)))
                return read_many(*args, **kwargs)

            store.query, store.read_many = spied_query, spied_read_many
            try:
                # Every rollout ended, and the read above added up their calls: a second read reads no call, and
                # answers the same totals.
                again = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
                assert again == rollouts and reads == []
                assert (await client.get(calls_route, headers=AUTH)).status == 200
            finally:
                del store.query, store.read_many
            assert reads and set(reads) == {("query", False)}
            listed = await (await client.get(calls_route, headers=AUTH)).json()
            assert (listed["task_index"], listed["repeat"]) == (0, 1)
            [summary] = listed["calls"]
            assert (summary["attempt"], summary["index"], summary["status"], summary["finish_reason"]) == (
                1,
                0,
                200,
                "stop",
            )
            assert summary["duration_s"] >= 0 and "request" not in summary
            kept = await (await client.get(f"{calls_route}/1/0", headers=AUTH)).json()
            assert kept["request"]["messages"] == [{"role": "user", "content": "solve add"}]
            assert kept["response"]["choices"][0]["finish_reason"] == "stop"
            broken = await (await client.get(f"{rollouts_route}/1/0/calls", headers=AUTH)).json()
            assert broken["calls"] == [], "a rollout that reached no model keeps no call"
            for route in (f"{calls_route}/1/1", "/reef/scenarios/s/evaluations/missing/rollouts/0/0/calls"):
                assert (await client.get(route, headers=AUTH)).status == 404
            assert (await client.get(f"{rollouts_route}/x/0/calls", headers=AUTH)).status == 400
            drawer = await (await client.get(f"{rollouts_route}/0/1/trajectories", headers=AUTH)).json()
            [trajectory] = drawer["trajectories"]
            assert (drawer["task_index"], drawer["repeat"]) == (0, 1)
            assert trajectory["extra"]["reef"]["reward"] == 1.0
            assert trajectory["extra"]["reef"]["evaluation"]["scored"] is True
            broken = await (await client.get(f"{rollouts_route}/1/0/trajectories", headers=AUTH)).json()
            assert broken["trajectories"] == []
            export_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/trajectories"
            for query in ("", "?attempts=all"):
                exported = await client.get(f"{export_route}{query}", headers=AUTH)
                assert exported.headers["Content-Type"] == "application/x-ndjson"
                lines = [json.loads(line) for line in (await exported.text()).splitlines()]
                assert [
                    (line["extra"]["reef"]["evaluation"]["task"], line["extra"]["reef"]["reward"]) for line in lines
                ] == [("add", 1.0), ("add", 1.0), ("sort", 0.0), ("sort", 0.0)]
            assert (await client.get(f"{export_route}?attempts=last", headers=AUTH)).status == 400
            uploaded = await client.post(
                "/reef/namespaces/s/data/trajectories",
                headers={**AUTH, "Content-Type": "application/x-ndjson"},
                data=await (await client.get(export_route, headers=AUTH)).read(),
            )
            assert uploaded.status == 201, await uploaded.text()
            for route in (
                "/reef/scenarios/s/evaluations/missing/trajectories",
                "/reef/scenarios/s/evaluations/missing/rollouts/0/0/trajectories",
            ):
                assert (await client.get(route, headers=AUTH)).status == 404
            missing = await client.get("/reef/scenarios/s/evaluations/missing/rollouts", headers=AUTH)
            assert missing.status == 404
            listing = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert [item["evaluation_id"] for item in listing["evaluations"]] == [accepted["evaluation_id"]]
            # The evaluation keeps no record and changes nothing the scenario serves.
            records = await (await client.get("/reef/scenarios/s/records", headers=AUTH)).json()
            assert records["records"] == []

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_keeps_the_calls_and_trajectories_that_its_verifier_wrote(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    lab = JudgingLab({"add": 1.0}, tmp_path / "trials")

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            assert (await finished(client, accepted["evaluation_id"]))["mean_score"] == 1.0
            rollouts_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/rollouts"
            [rollout] = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert rollout["calls"]["count"] == 1, "the agent's totals leave out the verifier's calls"
            assert rollout["latest_calls"] == rollout["calls"]
            assert rollout["score"] == 1.0, "the score is the primary reward"
            assert rollout["rewards"] == {"reward": 1.0, "rule": 1.0, "judge": 0.5}, "only finite rewards stay"
            assert rollout["verifier_calls"] == {"count": 2, "failed": 1, "prompt_tokens": 0, "completion_tokens": 0}
            without_calls = (await (await client.get(f"{rollouts_route}?calls=false", headers=AUTH)).json())[
                "rollouts"
            ]
            totals = {"calls", "verifier_calls", "latest_calls"}
            attempt_totals = {"calls", "verifier_calls"}
            expected_without_calls = {
                key: (
                    [{k: v for k, v in entry.items() if k not in attempt_totals} for entry in value]
                    if key == "attempts"
                    else value
                )
                for key, value in rollout.items()
                if key not in totals
            }
            assert without_calls == [expected_without_calls], "a read without the call totals keeps every other field"
            assert (await client.get(f"{rollouts_route}?calls=no", headers=AUTH)).status == 400
            calls_route = f"{rollouts_route}/0/0/calls"
            agent_calls = (await (await client.get(calls_route, headers=AUTH)).json())["calls"]
            assert [call["caller"] for call in agent_calls] == ["agent"]
            listed = (await (await client.get(f"{calls_route}?caller=verifier", headers=AUTH)).json())["calls"]
            assert [(call["index"], call["status"], call["label"], call["finish_reason"]) for call in listed] == [
                (0, 200, "judge:quality", "stop"),
                (1, 429, None, None),
            ]
            judged = await (await client.get(f"{calls_route}/1/0?caller=verifier", headers=AUTH)).json()
            assert judged["caller"] == "verifier" and judged["response"]["choices"][0]["message"]["content"] == "4"
            agent_call = await (await client.get(f"{calls_route}/1/0", headers=AUTH)).json()
            assert agent_call["request"]["messages"] == [{"role": "user", "content": "solve add"}]
            assert (await client.get(f"{calls_route}/1/2?caller=verifier", headers=AUTH)).status == 404
            assert (await client.get(f"{calls_route}?caller=judge", headers=AUTH)).status == 400
            trajectories_route = f"{rollouts_route}/0/0/trajectories"
            [agent] = (await (await client.get(trajectories_route, headers=AUTH)).json())["trajectories"]
            assert agent["extra"]["reef"]["reward"] == 1.0
            [numbered] = (await (await client.get(f"{calls_route}?conversations=true", headers=AUTH)).json())["calls"]
            assert numbered == {**agent_calls[0], "conversation": 0}
            judge_calls = await client.get(f"{calls_route}?caller=verifier&conversations=true", headers=AUTH)
            assert [call["conversation"] for call in (await judge_calls.json())["calls"]] == [0, None]
            one = await client.get(f"{trajectories_route}?attempt=1&conversation=0", headers=AUTH)
            assert (await one.json())["trajectories"] == [agent]
            none = await client.get(f"{trajectories_route}?attempt=1&conversation=1", headers=AUTH)
            assert (await none.json())["trajectories"] == []
            for query in ("attempt=1", "conversation=0", "attempt=0&conversation=0", "attempt=1&conversation=-1"):
                assert (await client.get(f"{trajectories_route}?{query}", headers=AUTH)).status == 400
            assert (await client.get(f"{calls_route}?conversations=1", headers=AUTH)).status == 400
            written, stitched = (
                await (await client.get(f"{trajectories_route}?caller=verifier", headers=AUTH)).json()
            )["trajectories"]
            chosen = await client.get(f"{trajectories_route}?caller=verifier&attempt=1&conversation=0", headers=AUTH)
            assert (await chosen.json())["trajectories"] == [stitched], "a file of the verifier has no conversation"
            assert written["agent"] == {"name": "judge"}
            assert written["extra"]["reef"]["evaluation"] == {
                "evaluation_id": accepted["evaluation_id"],
                "task": "add",
                "task_index": 0,
                "repeat": 0,
                "attempt": 1,
                "caller": "verifier",
                "file": "trajectory.json",
                "scored": False,
            }
            assert stitched["extra"]["reef"]["reward"] is None
            assert stitched["extra"]["reef"]["evaluation"]["caller"] == "verifier"
            assert [record["agent_record_id"] for record in stitched["extra"]["reef"]["records"]] == [
                f"{accepted['evaluation_id']}:0:0:1:verifier:0"
            ]
            export_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/trajectories"
            exported = (await (await client.get(export_route, headers=AUTH)).text()).splitlines()
            assert len(exported) == 1, "the export holds the agent's trajectories only"

            dispatcher.coordination.work_queue.maintenance.delete_final(finished_before=time.time())
            item_id = rollout_item_id(accepted["evaluation_id"], 0, 0)
            assert dispatcher.coordination.work_queue.read(EVALUATIONS_QUEUE, item_id) is None
            [unpaged] = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert unpaged["calls"] == rollout["calls"]
            assert unpaged["latest_calls"] is None, "the queue no longer knows the last attempt"
            assert unpaged["verifier_calls"] == rollout["verifier_calls"]
            page = await (await client.get(f"{rollouts_route}?offset=0&limit=1", headers=AUTH)).json()
            assert (page["offset"], page["total"], page["rollouts"]) == (0, 1, [unpaged])

    asyncio.run(run())


def test_a_retry_that_arrives_while_an_evaluation_ends_runs_after_the_end_and_reopens_it(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        store_end = evaluations.results.end
        access = dispatcher.lifecycle.access
        locked = access.locked
        retries: list[threading.Thread] = []
        at_lock = threading.Event()

        def observed_lock(scenario: str, **options):
            if threading.current_thread().name == "retry":
                at_lock.set()
            return locked(scenario, **options)

        monkeypatch.setattr(access, "locked", observed_lock)

        def end_while_a_retry_arrives(current, evaluation_id, request, result):
            if not retries:
                retry = threading.Thread(
                    target=evaluations.run_again, args=("s", evaluation_id, "retry"), name="retry"
                )
                retry.start()
                assert at_lock.wait(timeout=30), "the retry did not reach the scenario lock"
                # The client treats a stopped thread as a completed retry. Publish it only after it starts.
                retries.append(retry)
                # The retry waits for the scenario's lock, which the settle holds from its read of the rollouts:
                # it cannot finish while the end is stored. An end that is stored under no lock lets it finish.
                retry.join(timeout=0.5)
            return store_end(current, evaluation_id, request, result)

        evaluations.results.end = end_while_a_retry_arrives
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            scored = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, scored.id, "w", {"score": RolloutScore(0.0).to_json()})
            failed = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, failed.id, "w", "the sandbox stopped", retryable=False)
            await async_wait_until(lambda: bool(retries) and not retries[0].is_alive())
            # The retry found the ended evaluation and opened it again: no result hides the rollout that runs again.
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            reopened = await (await client.get(route, headers=AUTH)).json()
            assert (reopened["state"], reopened["policy_evaluation"]) == ("running", None)
            again = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert again.id == failed.id
            queue.finish(EVALUATIONS_QUEUE, again.id, "w", {"score": RolloutScore(1.0).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.5)

    asyncio.run(run())


def test_an_evaluation_with_num_samples_runs_that_many_tasks_chosen_by_their_names(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        # No worker runs: the test reads the accepted requests only.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}

            async def _accepted(settings: dict[str, object]) -> dict:
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json={**body, **settings})
                assert response.status == 202, await response.text()
                return await response.json()

            for refused in (0, -1, 1.5, True, "2"):
                response = await client.post(
                    "/reef/scenarios/s/evaluations", headers=AUTH, json={**body, "num_samples": refused}
                )
                assert response.status == 400, await response.text()
            # By the SHA-256 digests of their names, the tasks rank sum, sort, add. The request keeps the split's order.
            two = await _accepted({"num_samples": 2})
            assert two["request"]["task_names"] == ["sort", "sum"]
            rollouts = await (
                await client.get(f"/reef/scenarios/s/evaluations/{two['evaluation_id']}/rollouts", headers=AUTH)
            ).json()
            assert [(view["task"], view["repeat"]) for view in rollouts["rollouts"]] == [
                ("sort", 0),
                ("sort", 1),
                ("sum", 0),
                ("sum", 1),
            ]
            assert (await _accepted({"num_samples": 2}))["request"]["task_names"] == ["sort", "sum"]
            assert (await _accepted({"num_samples": 1}))["request"]["task_names"] == ["sum"]
            assert (await _accepted({"num_samples": 5}))["request"]["task_names"] == ["add", "sort", "sum"]
            named = await _accepted({"num_samples": 1, "task_names": ["add", "sort"]})
            assert named["request"]["task_names"] == ["sort"]

            # A seed changes the choice, and the same seed gives the same choice again.
            response = await client.post(
                "/reef/scenarios/s/evaluations", headers=AUTH, json={**body, "num_samples": 1, "sample_seed": "7"}
            )
            assert response.status == 400, await response.text()
            seeded = [
                (await _accepted({"num_samples": 1, "sample_seed": seed}))["request"]["task_names"]
                for seed in (0, 0, 1, 2, 3, 4, 5, 6, 7)
            ]
            assert seeded[0] == seeded[1]
            assert {name for names in seeded for name in names} == {"add", "sort", "sum"}
            # A seed alone runs every task, in the random order of the seed: the choice with num_samples is its start.
            orders = [
                (await _accepted({"sample_seed": seed}))["request"]["task_names"]
                for seed in (0, 0, 1, 2, 3, 4, 5, 6, 7)
            ]
            assert orders[0] == orders[1]
            assert all(sorted(order) == ["add", "sort", "sum"] for order in orders)
            assert [order[:1] for order in orders] == seeded
            assert len({tuple(order) for order in orders}) > 1

            # A task-average collection can omit a benchmark with no chosen task.
            for item_id, benchmarks in (
                ("add", ["lite", "shared"]),
                ("sort", ["full", "shared"]),
                ("sum", ["full", "shared"]),
            ):
                patch = {"ids": [item_id], "patch": {"benchmarks": benchmarks}}
                assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            stored = "/reef/namespaces/s/collections/coding"
            assert (await client.put(stored, headers=AUTH, json={"benchmarks": ["lite", "full"]})).status == 200
            sampled = await _accepted({"num_samples": 1, "collection": "coding"})
            assert sampled["request"]["task_names"] == ["sum"]
            assert sampled["request"]["collection"]["benchmarks"] == [{"benchmark": "full", "task_names": ["sum"]}]

            assert (
                await client.put(stored, headers=AUTH, json={"benchmarks": ["lite", "full"], "average": "benchmark"})
            ).status == 200
            covered = await _accepted({"num_samples": 2, "collection": "coding"})
            assert covered["request"]["task_names"] == ["add", "sum"]
            assert covered["request"]["collection"]["benchmarks"] == [
                {"benchmark": "lite", "task_names": ["add"]},
                {"benchmark": "full", "task_names": ["sum"]},
            ]
            seeded_coverage = await _accepted({"num_samples": 2, "sample_seed": 1, "collection": "coding"})
            assert seeded_coverage["request"]["task_names"] == ["sort", "add"]
            response = await client.post(
                "/reef/scenarios/s/evaluations",
                headers=AUTH,
                json={**body, "num_samples": 1, "collection": "coding"},
            )
            assert response.status == 400, await response.text()
            assert "num_samples" in await response.text()

            assert (
                await client.put(stored, headers=AUTH, json={"benchmarks": ["lite", "shared"], "average": "benchmark"})
            ).status == 200
            shared = await _accepted({"num_samples": 1, "collection": "coding"})
            assert shared["request"]["task_names"] == ["add"]
            assert shared["request"]["collection"]["benchmarks"] == [
                {"benchmark": "lite", "task_names": ["add"]},
                {"benchmark": "shared", "task_names": ["add"]},
            ]
            filled = await _accepted({"num_samples": 2, "collection": "coding"})
            assert filled["request"]["task_names"] == ["add", "sum"]
            assert filled["request"]["collection"]["benchmarks"] == [
                {"benchmark": "lite", "task_names": ["add"]},
                {"benchmark": "shared", "task_names": ["add", "sum"]},
            ]

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["keyed", "pinned", "automatic", "owner-change", "task-change"])
def test_durable_weights_do_not_hold_the_scenario_lock_during_admission(dispatcher_stack, tmp_path, monkeypatch, mode):
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher, pin_task_files=mode in ("pinned", "owner-change"))

    async def setup():
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            return await created(client, tmp_path, "add")

    body = {"artifact_id": asyncio.run(setup()), "harness": {"name": "terminus-2"}}
    if mode in ("keyed", "task-change"):
        body["start_id"] = "race"
    dispatcher.workers.stop()
    access = dispatcher.lifecycle.access
    with access.locked("s") as current:
        repository = current.repository
        revision = next(
            row["snapshot"].revision
            for row in current.artifact_catalog.artifact_rows()
            if row["artifact_id"] == body["artifact_id"]
        )
    materialize = repository.materialize
    entered, release = threading.Event(), threading.Event()

    def slow(ref):
        assert ref.durable
        if not entered.is_set():
            entered.set()
            assert release.wait(30)
        return materialize(ref)

    monkeypatch.setattr(repository, "materialize", slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if mode == "automatic":
            new = NewArtifact("s", body["artifact_id"], "weights", revision)
            settings = ArtifactEvaluationSettings.from_json({"harness": body["harness"]})
            starting = pool.submit(evaluations.automatic.evaluate_with_settings, new, settings, ("auto", "a" * 64))
        else:
            starting = pool.submit(evaluations.start, "s", body)
        try:
            assert entered.wait(30)
            with access.registry.lock_for("s", blocking=False) as acquired:
                assert acquired
                if mode == "owner-change":
                    original = dispatcher.storage.read_settings("s")
                    dispatcher.storage.write_settings("s", replace(original, owner="other"))
                if mode == "task-change":
                    replacement = write_harbor_task(task_for("add", "record-2", 9000), tmp_path / "changed")
                    dispatcher.data.require_store().replace_task("s", "add", replacement)
            if mode == "keyed":
                winner = evaluations.start("s", body)
        finally:
            release.set()
        if mode in ("owner-change", "task-change"):
            with pytest.raises(ServiceUnavailableError, match="changed during weight retrieval"):
                starting.result()
            with access.locked("s") as current:
                assert not current.store.evaluations.active()
            assert not dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")
            return
        stored = starting.result()
    if mode == "keyed":
        assert stored.evaluation_id == winner.evaluation_id
    elif mode == "automatic":
        assert stored.state == "queued"
    else:
        assert stored.request.task_digest(0) is not None
    assert len(dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1

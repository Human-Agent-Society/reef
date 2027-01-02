"""Artifact evaluation admission, start recovery, and template wait tests."""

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
from reef.control.evaluations.progress import CANCELLED_ERROR, STOPPED_ERROR, rollout_work
from reef.control.evaluations.reads.reads import EvaluationReads
from reef.core.errors import ServiceUnavailableError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest, ArtifactEvaluationSettings
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import files_digest
from reef.storage.data.task_collections import TaskCollectionStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.automatic import NewArtifact
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationStateConflictError,
    EvaluationStore,
    KeyedEvaluationStore,
)
from reef.storage.scenario.record_items import evaluation_call_item
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    EnvironmentCallingLab,
    JudgingLab,
    ModelCallingLab,
    OwnerTemplates,
    PayloadReads,
    RolloutMeanActivation,
    created,
    evaluating_server,
    finished,
    open_items,
    taken,
)
from tests.support.harbor_tasks import task_for
from tests.support.polling import async_wait_for_value, async_wait_until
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


@pytest.mark.integration
def test_a_rollout_page_materializes_only_its_range_of_a_large_waiting_evaluation(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            request = ArtifactEvaluationRequest(
                artifact_id,
                "weights",
                harness={"name": "terminus-2"},
                task_names=tuple(f"task-{index}" for index in range(10_000)),
                rollouts_per_task=16,
                max_concurrent_rollouts=1,
            )
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id="large", owner="test", request=request, created_at=time.time()
                )
            route = "/reef/scenarios/s/evaluations/large/rollouts"
            first = await client.get(f"{route}?limit=96&calls=false", headers=AUTH)
            assert first.status == 200
            page = await first.json()
            assert (page["offset"], page["total"], len(page["rollouts"])) == (0, 160_000, 96)
            assert all(row["state"] == "waiting" and "calls" not in row for row in page["rollouts"])
            last = await client.get(f"{route}?limit=96&offset=159999", headers=AUTH)
            tail = await last.json()
            assert [(row["task"], row["repeat"], row["calls"]) for row in tail["rollouts"]] == [
                ("task-9999", 15, None)
            ]
            assert (await client.get(f"{route}?limit=501", headers=AUTH)).status == 400
            filtered = await (await client.get(f"{route}?limit=1&benchmark=full", headers=AUTH)).json()
            assert (filtered["total"], filtered["rollouts"], filtered["task_means"]) == (0, [], {})

    asyncio.run(run())


@pytest.mark.integration
def test_filtered_rollout_pages_keep_numeric_repeat_order(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            # The queue holds only two rollouts of a running evaluation, which a settle fails as lost rollouts: no
            # settle runs, so the pages read the rollouts as the test leaves them.
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add")
            harness = {"name": "terminus-2"}
            request = ArtifactEvaluationRequest(
                artifact_id,
                "weights",
                harness=harness,
                task_names=("add",),
                rollouts_per_task=100_001,
                max_concurrent_rollouts=2,
            )
            evaluation_id = "large"
            # Keep only the two repeats at the width boundary in the queue.
            for repeat in (100_000, 99_999):
                rollout = EvaluationRollout(
                    "s",
                    evaluation_id,
                    artifact_id,
                    "weights",
                    0,
                    "add",
                    repeat,
                    PolicyModel("m"),
                    harness,
                    "docker",
                    {},
                )
                queue.append(rollout_work(rollout))
            taken = [queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]) for _ in range(2)]
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id=evaluation_id, owner="test", request=request, created_at=time.time()
                )
            calls = dispatcher.data.store
            assert calls is not None
            for repeat in (99_998, 99_999):
                summary = EvaluationCallSummary(
                    0, repeat, 1, 0, "/v1/chat/completions", 200, 10.0, 0.5, 3, 2, "stop", 0
                )
                calls.create(
                    "s", [evaluation_call_item("s", artifact_id, evaluation_id, EvaluationCall(summary, None, None))]
                )
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}/rollouts"
            unfiltered = await client.get(f"{route}?offset=99999&limit=2&calls=false", headers=AUTH)
            assert unfiltered.status == 200, await unfiltered.text()
            assert [row["repeat"] for row in (await unfiltered.json())["rollouts"]] == [99_999, 100_000]
            for state in ("running", "failed"):
                for offset, repeat in enumerate((99_999, 100_000)):
                    response = await client.get(f"{route}?offset={offset}&limit=1&state={state}", headers=AUTH)
                    assert response.status == 200, await response.text()
                    page = await response.json()
                    [row] = page["rollouts"]
                    assert (page["total"], row["repeat"]) == (2, repeat)
                    if repeat == 99_999:
                        assert row["calls"] == {"count": 1, "failed": 0, "prompt_tokens": 3, "completion_tokens": 2}
                    else:
                        assert row["calls"] is None
                    # The change that failed the last attempt of one rollout recorded a cause. The other has the cause of any
                    # other failure. A rollout that still runs has none.
                    failed_cause = "sandbox_lost" if repeat == 99_999 else "harness_error"
                    assert row["cause"] == (failed_cause if state == "failed" else None)
                    assert row["outcome"] == ("unscored" if state == "failed" else None)
                if state == "running":
                    for item in taken:
                        assert item is not None
                        record = {"attempt": 1, "cause": "sandbox_lost"} if item.id.endswith(":99999") else None
                        queue.fail(
                            EVALUATIONS_QUEUE,
                            item.id,
                            "w",
                            "the sandbox stopped",
                            retryable=False,
                            metadata={} if record is None else {FAILURE_CAUSE_METADATA: record},
                        )
            status = await (await client.get(f"/reef/scenarios/s/evaluations/{evaluation_id}", headers=AUTH)).json()
            assert status["progress"]["failed"] == 2
            assert status["progress"]["failed_by_cause"] == {"harness_error": 1, "sandbox_lost": 1}

    asyncio.run(run())


@pytest.mark.integration
def test_a_rollout_view_counts_the_attempts_that_waited_for_sandbox_capacity_or_a_stopped_worker(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            harness = {"name": "terminus-2"}
            request = ArtifactEvaluationRequest(
                artifact_id, "weights", harness=harness, task_names=("add",), rollouts_per_task=2
            )
            for repeat in (0, 1):
                rollout = EvaluationRollout(
                    "s", "e", artifact_id, "weights", 0, "add", repeat, PolicyModel("m"), harness, "docker", {}
                )
                queue.append(rollout_work(rollout))
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id="e", owner="test", request=request, created_at=time.time()
                )
            # Repeat 0 finds no sandbox capacity twice and then loses its worker; repeat 1 runs once.
            for deferred in (True, True, False):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item is not None and item.payload["repeat"] == 0
                error = "waiting for sandbox capacity: no node has 12 vCPUs free" if deferred else "the worker stopped"
                # The last give-back keeps repeat 0 out of the queue, so the next take gets repeat 1.
                later = None if deferred else time.time() + 3600
                queue.give_back(EVALUATIONS_QUEUE, item.id, "w", error=error, deferred=deferred, available_at=later)
            other = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert other is not None and other.payload["repeat"] == 1
            response = await client.get("/reef/scenarios/s/evaluations/e/rollouts?calls=false", headers=AUTH)
            assert response.status == 200, await response.text()
            counts = [
                (row["repeat"], row["attempt_count"], row["stopped_attempt_count"], row["deferred_attempt_count"])
                for row in (await response.json())["rollouts"]
            ]
            # attempt_count minus stopped_attempt_count is the attempts that count: none for repeat 0.
            assert counts == [(0, 3, 3, 2), (1, 1, 0, 0)]

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_keeps_at_most_its_max_concurrent_rollouts_in_the_queue(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    def scored(item: WorkItem, value: float) -> None:
        queue.start(EVALUATIONS_QUEUE, item.id, "w")
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            assert accepted["request"]["task_names"] == ["add", "sort"]
            assert accepted["request"]["max_concurrent_rollouts"] == 2
            rollouts_route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}/rollouts"

            first, second = await open_items(queue, 2)
            listed = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert [(row["task"], row["repeat"], row["state"]) for row in listed] == [
                ("add", 0, "queued"),
                ("add", 1, "queued"),
                ("sort", 0, "waiting"),
                ("sort", 1, "waiting"),
            ]
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == first.id
            states_seen: list[object] = []
            prefixes_seen: list[tuple[object, object]] = []
            read_items = queue.items

            def spy_items(*args: Any, id_prefix: Any = None, states: Any = None, **kwargs: Any) -> Any:
                states_seen.append(states)
                prefixes_seen.append((id_prefix, states))
                return read_items(*args, id_prefix=id_prefix, states=states, **kwargs)

            queue.items = spy_items
            running = await client.get(f"{rollouts_route}?limit=2&state=running&calls=false", headers=AUTH)
            page = await running.json()
            assert (page["total"], [row["state"] for row in page["rollouts"]]) == (1, ["assigned"])
            assert ("assigned", "running") in states_seen
            scored(first, 1.0)
            still_queued, third = await open_items(queue, 2)
            assert still_queued.id == second.id and third.id.endswith(":00001:00000")
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == second.id
            states_seen.clear()
            prefixes_seen.clear()
            running = await client.get(f"{rollouts_route}?limit=2&state=running&calls=false", headers=AUTH)
            page = await running.json()
            assert len(page["rollouts"]) == 1 and page["rollouts"][0]["score"] is None
            assert ("assigned", "running") in states_seen
            assert any(
                isinstance(prefix, str) and prefix.endswith(":00000:") and states == ("finished",)
                for prefix, states in prefixes_seen
            )
            assert page["task_means"] == {"0": 1.0}
            queue.items = read_items
            scored(second, 0.0)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == third.id
            scored(third, 0.0)
            [last] = await open_items(queue, 1)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == last.id
            scored(last, 1.0)

            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 0.0]},
                {"task": "sort", "scores": [0.0, 1.0]},
            ]
            assert "score_levels" not in answer["progress"]
            view = await client.get(f"{rollouts_route.removesuffix('/rollouts')}?score_levels=true", headers=AUTH)
            summary = (await view.json())["progress"]
            assert summary["score_levels"] == {"full": 2, "part": 0, "zero": 2, "failed": 0, "pending": 0}

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_on_e2b_adds_the_rollouts_of_each_task_whose_template_item_is_final(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    def scored(item: WorkItem, value: float) -> None:
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item.id
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = assemble_evaluations(dispatcher)
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"

            # Each task has a template item first, and no rollout runs while the templates build.
            add_template, sort_template = await open_items(queue, 2, TASK_TEMPLATE_KIND)
            assert [item.payload["task_name"] for item in (add_template, sort_template)] == ["add", "sort"]
            assert queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND) == ()
            # A ready template of a later task starts its rollouts while the template of an earlier task builds.
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == sort_template.id
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "w", {})
            first, second = await open_items(queue, 2, EVALUATION_ROLLOUT_KIND)
            assert [(item.payload["task_name"], item.payload["repeat"]) for item in (first, second)] == [
                ("sort", 0),
                ("sort", 1),
            ]
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["task"], row["repeat"], row["state"]) for row in listed] == [
                ("add", 0, "waiting"),
                ("add", 1, "waiting"),
                ("sort", 0, "queued"),
                ("sort", 1, "queued"),
            ]
            # The rollouts of a task are a run of their own: the held rollouts of the later task do not make a
            # rollout of the earlier task, which waits for its template, a lost one.
            with pytest.raises(ValueError) as refusal:
                evaluations.run_again(
                    "s", evaluation_id, "retry", expected_attempts={rollout_item_id(evaluation_id, 0, 0): 1}
                )
            assert not isinstance(refusal.value, EvaluationStateConflictError)
            # The rollouts of the earlier task start once its template is ready and the limit lets them.
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await asyncio.sleep(0.3)
            assert len(await open_items(queue, 2, EVALUATION_ROLLOUT_KIND)) == 2
            for item in (first, second):
                scored(item, 0.0)
            for item in await open_items(queue, 2, EVALUATION_ROLLOUT_KIND):
                scored(item, 1.0)

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 1.0]},
                {"task": "sort", "scores": [0.0, 0.0]},
            ]

    asyncio.run(run())


@pytest.mark.integration
def test_a_failed_template_item_still_adds_its_tasks_rollouts_and_a_cancel_ends_the_others(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            assert add_template.payload["task_name"] == "add"
            # The trial of a task whose build failed builds the template itself, so its failure is the rollout's.
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "w", "aenv build of add failed", retryable=False)
            [rollout] = await open_items(queue, 1, EVALUATION_ROLLOUT_KIND)
            assert rollout.payload["task_name"] == "add"

            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/cancel", headers=AUTH)).status == 200
            sort_template = queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1))
            assert (sort_template.state, sort_template.error) == ("failed", CANCELLED_ERROR)

            # A resume builds the cancelled template again; the failed build of "add" stays failed.
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "failed"

    asyncio.run(run())


@pytest.mark.integration
@pytest.mark.parametrize("rollout_kept", [True, False])
def test_a_resume_of_an_e2b_evaluation_needs_the_rollouts_of_the_tasks_before_its_first_template_item(
    dispatcher_stack, tmp_path: Path, rollout_kept: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await async_wait_until(
                lambda: bool(queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND))
            )
            assert (await client.post(f"{route}/cancel", headers=AUTH)).status == 200
            # The template item of "add" goes, as after its retention or in an evaluation that ran "add" before Reef
            # had template items. Its rollout goes too when the retention deleted it.
            deleted = {add_template.id} if rollout_kept else {add_template.id, rollout_item_id(evaluation_id, 0, 0)}
            kept = [item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s") if item.id not in deleted]
            queue.maintenance.delete_final(finished_before=time.time() + 1, keep={EVALUATIONS_QUEUE: kept})
            resumed = await client.post(f"{route}/resume", headers=AUTH)
            if rollout_kept:
                assert resumed.status == 202, await resumed.text()
                assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"
            else:
                assert resumed.status == 409, await resumed.text()

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_on_e2b_builds_the_templates_of_the_next_tasks_ahead(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("reef.control.evaluations.settlement.scheduling.TEMPLATE_TASKS_AHEAD", 1)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            [add_template] = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=TASK_TEMPLATE_KIND)
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            # The rollout of "add" is added, and the window moves on to the template of "sort".
            await async_wait_until(
                lambda: queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)) is not None
            )
            [rollout] = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
            assert rollout.payload["task_name"] == "add"
            assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_runs_while_an_outside_service_builds_its_template(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            route = f"/reef/scenarios/s/evaluations/{(await response.json())['evaluation_id']}"
            # Hold the scenario, so that control first sees the item after the whole check.
            with dispatcher.lifecycle.access.locked("s"):
                template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
                later = queue.current_time() + 600
                queue.give_back(EVALUATIONS_QUEUE, template.id, "w", available_at=later, deferred=True, claim=template)
            async with asyncio.timeout(10):
                while (await (await client.get(route, headers=AUTH)).json())["state"] != "running":
                    await asyncio.sleep(0.02)

    asyncio.run(run())


@pytest.mark.integration
def test_the_template_worker_builds_for_the_owner_of_the_scenarios_record_not_its_name(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    builder = OwnerTemplates()
    dispatcher.workers.add(
        TaskTemplateWorker(
            queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), builder, worker_id="evaluation-templates"
        )
    )

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            # The scenario's name says nothing of the owner whose data holds its tasks.
            artifact_id = await created(client, tmp_path, "add", owner="workspace-7")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            await async_wait_until(
                lambda: bool(queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND))
            )
            template = queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 0))
            assert (template.state, template.payload["owner"]) == ("finished", "workspace-7")
            assert builder.builds == [("workspace-7", "s", "add")]

    asyncio.run(run())


@pytest.mark.integration
def test_with_prepared_templates_required_a_failed_template_runs_no_trial_and_a_retry_builds_it_first(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    lab = EnvironmentCallingLab({"add": 1.0, "sort": 0.5})
    unprepared = "the templates of task 'add' were not prepared: the registry holds no image of task add"

    async def rollouts(client: TestClient, route: str) -> list[dict[str, Any]]:
        return (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]

    async def run() -> None:
        # No template worker runs: the test takes and ends each template item itself.
        server, _ = evaluating_server(dispatcher, lab, requires_prepared_templates=True)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "rollouts_per_task": 2,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND])
            sort_template = queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND])
            assert [add_template.payload["task_name"], sort_template.payload["task_name"]] == ["add", "sort"]
            error = "the registry holds no image of task add"
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "builder", error, retryable=False)
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "builder", {})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": ["failed", "failed"]},
                {"task": "sort", "scores": [0.5, 0.5]},
            ]
            progress = answer["progress"]
            assert (progress["ended"], progress["scored"], progress["failed"]) == (4, 2, 2)
            # Each rollout of "add" reports the template's error and ran no trial, so nothing built its template.
            # Each trial of "sort" tells Reef's e2b class to build no template.
            add_rollouts = [view for view in await rollouts(client, route) if view["task"] == "add"]
            assert [(view["state"], view["attempt_count"], view["error"]) for view in add_rollouts] == [
                ("failed", 1, unprepared)
            ] * 2
            assert [task for task, _ in lab.trials] == ["sort", "sort"]
            assert all(environment["kwargs"]["builds_templates"] is False for _, environment in lab.trials)

            # A retry builds the template of "add" again; its rollouts wait until that build ends. The retry reads
            # no payload of all the rollouts or templates.
            reads = PayloadReads(queue)
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            assert reads.flags and not any(reads.flags)
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "queued"
            add_rollouts = [view for view in await rollouts(client, route) if view["task"] == "add"]
            assert [view["state"] for view in add_rollouts] == ["waiting", "waiting"]
            await asyncio.sleep(0.3)
            assert len(lab.trials) == 2
            assert queue.take(EVALUATIONS_QUEUE, "builder", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "builder", {})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 1.0]},
                {"task": "sort", "scores": [0.5, 0.5]},
            ]
            assert sorted(task for task, _ in lab.trials) == ["add", "add", "sort", "sort"]
            assert all(environment["kwargs"]["builds_templates"] is False for _, environment in lab.trials)

    asyncio.run(run())


@pytest.mark.integration
def test_with_prepared_templates_required_a_retry_that_waits_for_its_template_holds_back_no_ready_task(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def rollout_of(task: str) -> WorkItem:
        async def read() -> WorkItem | None:
            items = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
            return next((item for item in items if item.payload["task_name"] == task), None)

        return await async_wait_for_value(read, message=f"the queue holds no rollout of {task!r}")

    async def states(client: TestClient, route: str) -> list[tuple[str, str]]:
        listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
        return [(row["task"], row["state"]) for row in listed]

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = assemble_evaluations(dispatcher, requires_prepared_templates=True)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "max_concurrent_rollouts": 1,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            sort_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            assert [add_template.payload["task_name"], sort_template.payload["task_name"]] == ["add", "sort"]
            error = "the registry holds no image of task add"
            queue.fail(EVALUATIONS_QUEUE, add_template.id, "w", error, retryable=False)
            # The worker fails the rollout of a task whose templates were not prepared, as ``score`` does.
            add = await rollout_of("add")
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == add.id
            unprepared = f"the templates of task 'add' were not prepared: {error}"
            queue.fail(EVALUATIONS_QUEUE, add.id, "w", unprepared, retryable=False)

            # The retry builds the template of "add" again, and its rollout waits for that build.
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            assert queue.read(EVALUATIONS_QUEUE, add_template.id).state == "queued"
            # The template of "sort" is ready meanwhile: its rollout takes the one place, which the waiting retry
            # does not keep.
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "w", {})
            sort = await rollout_of("sort")
            assert await states(client, route) == [("add", "waiting"), ("sort", "queued")]

            # Once the template of "add" is ready, its retry waits for the place, and then runs.
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await asyncio.sleep(0.3)
            assert await states(client, route) == [("add", "waiting"), ("sort", "queued")]
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == sort.id
            queue.finish(EVALUATIONS_QUEUE, sort.id, "w", {"score": RolloutScore(0.5).to_json()})
            assert (await taken(queue)).id == add.id
            queue.finish(EVALUATIONS_QUEUE, add.id, "w", {"score": RolloutScore(1.0).to_json()})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0]},
                {"task": "sort", "scores": [0.5]},
            ]

    asyncio.run(run())


@pytest.mark.integration
def test_collection_revision_binds_full_expansion_before_sampling_and_replays_accepted_groups(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    start = "/reef/scenarios/s/evaluations"
    collections = "/reef/namespaces/s/collections"
    root = f"{collections}/suite"
    child = f"{collections}/child"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum")

            async def put(path, body):
                response = await client.put(path, headers=AUTH, json=body)
                assert response.status == 200, await response.text()

            async def read():
                response = await client.get(root + "?revision=true", headers=AUTH)
                assert response.status == 200, await response.text()
                return await response.json()

            async def patch(item_id, names):
                body = {"ids": [item_id], "patch": {"benchmarks": names}}
                response = await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=body)
                assert response.status == 200, await response.text()

            await patch("add", ["full", "lite"])
            await patch("sort", ["full"])
            await put(child, {"benchmarks": ["full"]})
            suite = {"benchmarks": ["lite", "empty"], "collections": ["child"]}
            await put(root, suite)
            original = await read()
            revision = original.pop("collection_revision")
            assert original == await (await client.get(root, headers=AUTH)).json()
            assert original["task_count"] == 2
            assert original["benchmark_task_counts"] == [
                {"benchmark": name, "task_count": count} for name, count in (("lite", 1), ("empty", 0), ("full", 2))
            ]
            body = {
                "start_id": "once",
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "collection": "suite",
                "expected_collection_revision": revision,
                "num_samples": 1,
            }
            for invalid in (None, 0, "", "ab", "A" * 64):
                bad = {**body, "expected_collection_revision": invalid}
                assert (await client.post(start, headers=AUTH, json=bad)).status == 400
            assert (await client.post(start, headers=AUTH, json={**body, "collection": None})).status == 400

            async def conflict():
                response = await client.post(start, headers=AUTH, json=body)
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == "evaluation_collection_changed"
                assert not queue.items(EVALUATIONS_QUEUE, scenario="s")

            # Change only the order, the averaging policy, then a nested reference.
            await put(root, {**suite, "benchmarks": ["empty", "lite"]})
            await conflict()
            await put(root, {**suite, "average": "benchmark"})
            await conflict()
            await put(root, suite)
            await put(child, {"benchmarks": ["other"]})
            await conflict()
            await put(child, {"benchmarks": ["full"]})
            # Addition, same-size swap, removal. Counts alone cannot detect the swap.
            await patch("sum", ["full"])
            await conflict()
            await patch("sort", [])
            assert (await read())["task_count"] == 2
            await conflict()
            await patch("sum", [])
            await conflict()
            await patch("sort", ["full"])
            assert (await client.delete(root, headers=AUTH)).status == 200
            await conflict()
            await put(root, suite)
            assert (await read())["collection_revision"] == revision

            accepted = await client.post(start, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()
            first = await accepted.json()
            [sampled] = first["request"]["task_names"]
            assert sampled in ("add", "sort")
            groups = first["request"]["collection"]["benchmarks"]
            assert groups == [
                {"benchmark": key, "task_names": [sampled]}
                for key in (["lite", "full"] if sampled == "add" else ["full"])
            ]
            # A reply lost after acceptance may be replayed even if the nested collection no longer matches.
            await put(child, {"benchmarks": ["changed"]})
            changed = (await read())["collection_revision"]

            def unexpected_read(*args):
                pytest.fail("a keyed replay inspected the current collection")

            monkeypatch.setattr(dispatcher.data.store.task_collections, "read_expanded", unexpected_read)
            replay = await client.post(start, headers=AUTH, json=body)
            assert replay.status == 202, await replay.text()
            second = await replay.json()
            assert second["evaluation_id"] == first["evaluation_id"]
            assert second["request"] == first["request"]
            different = {**body, "expected_collection_revision": changed}
            assert (await client.post(start, headers=AUTH, json=different)).status == 409
            assert len(queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1

    asyncio.run(run())


@pytest.mark.integration
def test_collection_revision_rejects_absent_holds_before_sampling_but_keeps_intentional_subsets(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            store = dispatcher.data.store
            store.update("s", ["add"], {"benchmarks": ["a"]})
            directory = write_harbor_task(task_for("sort", "record-2", 9000), tmp_path / "other")
            store.create("s", [NewItem("sort", directory, {"kind": "task", "benchmarks": ["b"]})])
            collection = "/reef/namespaces/s/collections/coding"
            start = "/reef/scenarios/s/evaluations"

            async def prepare(*benchmarks):
                saved = await client.put(collection, headers=AUTH, json={"benchmarks": list(benchmarks)})
                assert saved.status == 200, await saved.text()
                response = await client.get(collection + "?revision=true", headers=AUTH)
                return (await response.json())["collection_revision"]

            before = await prepare("a")
            after = await prepare("a", "b")
            body = {
                "artifact_id": artifact_id,
                "collection": "coding",
                "harness": {"name": "terminus-2"},
                "num_samples": 1,
            }
            for revision, code in (
                (before, "evaluation_collection_changed"),
                (after, "evaluation_collection_not_held"),
            ):
                bound = {**body, "expected_collection_revision": revision}
                response = await client.post(start, headers=AUTH, json=bound)
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == code
                assert not queue.items(EVALUATIONS_QUEUE, scenario="s")
            # A store plugin without snapshot support still handles requests without a revision.
            monkeypatch.setattr(type(store.task_collections), "read_expanded", TaskCollectionStore.read_expanded)
            unsupported = await client.get(collection + "?revision=true", headers=AUTH)
            assert unsupported.status == 501, await unsupported.text()
            assert (await unsupported.json())["error"]["code"] == "not_implemented"
            bound = {**body, "expected_collection_revision": after}
            unsupported = await client.post(start, headers=AUTH, json=bound)
            assert unsupported.status == 501, await unsupported.text()
            subset = await client.post(start, headers=AUTH, json=body)
            assert subset.status == 202, await subset.text()
            assert (await subset.json())["request"]["task_names"] == ["add"]

    asyncio.run(run())


def test_an_evaluation_on_a_collection_runs_its_eval_tasks_and_scores_each_benchmark(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum")
            for item_id, benchmarks in (("add", ["lite", "full"]), ("sort", ["full"])):
                patch = {"ids": [item_id], "patch": {"benchmarks": benchmarks}}
                assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            # The benchmark "other" has no task in the eval split, so the evaluation leaves it out.
            collection = {"benchmarks": ["lite", "full", "other"], "average": "benchmark"}
            stored = "/reef/namespaces/s/collections/coding"
            assert (await client.put(stored, headers=AUTH, json=collection)).status == 200
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "collection": "coding",
                "rollouts_per_task": 2,
            }
            for refused in ({**body, "task_names": ["add"]}, {**body, "collection": "missing"}):
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=refused)
                assert response.status == 400, await response.text()
            for absent in ({"task_names": ["missing"]}, {"collection": "missing"}, {"benchmark": "missing"}):
                bound = {"artifact_id": artifact_id, "harness": body["harness"], "expected_inputs_digest": "0" * 64}
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json={**bound, **absent})
                assert response.status == 409, await response.text()
                assert (await response.json())["error"]["code"] == "evaluation_inputs_changed"
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            accepted = await response.json()
            assert accepted["request"]["task_names"] == ["add", "sort"]
            assert accepted["request"]["collection"] == {
                "name": "coding",
                "average": "benchmark",
                "benchmarks": [
                    {"benchmark": "lite", "task_names": ["add"]},
                    {"benchmark": "full", "task_names": ["add", "sort"]},
                ],
            }
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            # The first repeat of "add" has ended. The other repeats have not ended.
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            running = (await (await client.get(route, headers=AUTH)).json())["progress"]
            ended = {"ended": 1, "scored": 1, "failed": 0, "cancelled": 0, "running": 0, "mean_score": 1.0}
            ended |= {"failed_by_cause": {}, "ended_scored_share": 1.0}
            # The result has no trial-end keys, as one that an older Reef stored: no trial end is known.
            ended |= {"trial_end_known": 0, "timed_out": 0, "truncated": 0}
            assert running["benchmarks"] == [
                {"benchmark": "lite", "total": 2, "scored_share": 0.5, **ended},
                {"benchmark": "full", "total": 4, "scored_share": 0.25, **ended},
            ]
            for _ in range(3):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(0.0).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert [entry["mean_score"] for entry in answer["progress"]["benchmarks"]] == [0.5, 0.25]
            assert answer["benchmark_scores"] == [
                {"benchmark": "lite", "task_count": 1, "mean_score": 0.5},
                {"benchmark": "full", "task_count": 2, "mean_score": 0.25},
            ]
            assert answer["mean_score"] == 0.375

            response = await client.get(f"{route}/rollouts?limit=1&benchmark=lite&calls=false", headers=AUTH)
            assert response.status == 200
            page = await response.json()
            assert page["total"] == 2
            [rollout] = page["rollouts"]
            assert (rollout["task"], rollout["repeat"], rollout["score"]) == ("add", 0, 1.0)
            assert page["task_means"] == {"0": 0.5}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("average", "scores", "threshold", "rule_type", "expected_score", "activates"),
    [
        ("benchmark", (0.0, 1.0, 1.0), 0.6, EvaluatedActivation, 0.5, False),
        ("benchmark", (1.0, 0.0, 0.0), 0.4, EvaluatedActivation, 0.5, True),
        ("task", (0.0, 1.0, 1.0), 0.6, EvaluatedActivation, 2 / 3, True),
        # Every rollout of the benchmark lite fails, so the benchmark average has no mean.
        ("benchmark", (None, 1.0, 1.0), 0.6, EvaluatedActivation, None, False),
        ("benchmark", (0.0, 1.0, 1.0), 0.6, RolloutMeanActivation, 0.5, True),
    ],
)
def test_collection_average_controls_progress_and_activation(
    dispatcher_stack,
    tmp_path: Path,
    average: str,
    scores: tuple[float | None, ...],
    threshold: float,
    rule_type: type[EvaluatedActivation],
    expected_score: float | None,
    activates: bool,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
        activated: list[str] = []
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort", "sum", "wait")
            for task, benchmark in (("add", "lite"), ("sort", "full"), ("sum", "full"), ("wait", "lite")):
                patch = {"ids": [task], "patch": {"benchmarks": [benchmark]}}
                assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            collection = {"benchmarks": ["lite", "full"], "average": average}
            route = "/reef/namespaces/s/collections/coding"
            assert (await client.put(route, headers=AUTH, json=collection)).status == 200
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(rule_type(threshold))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "collection": "coding"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            for task, score in zip(("add", "sort", "sum"), scores, strict=True):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item.payload["task_name"] == task
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()})
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            running = await (await client.get(route, headers=AUTH)).json()
            assert running["state"] in ("queued", "running")
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(None).to_json()})
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished"
            if activates:
                await async_wait_until(lambda: bool(activated), message="the collection never requested activation")
            else:
                with dispatcher.lifecycle.access.locked("s") as current:
                    assert not current.store.evaluations.pending_activations()
            assert (running["progress"]["mean_score"], answer["progress"]["mean_score"], activated) == (
                expected_score,
                expected_score,
                [artifact_id] if activates else [],
            )
            assert answer["mean_score"] == expected_score

            if average == "benchmark" and scores == (None, 1.0, 1.0):
                # Earlier versions kept the mean of the scored benchmarks after the evaluation ended, and no
                # trial-end counts.
                trial_ends = ("trial_end_known", "timed_out", "truncated")
                newer = (*trial_ends, "failed_by_cause", "scored_share")
                with dispatcher.lifecycle.access.locked("s") as current:
                    store = current.store.evaluations
                    stored = store.read(evaluation_id)
                    kept = store.ended_progress([evaluation_id])[evaluation_id][1]
                    older = {key: value for key, value in kept.items() if key not in newer}
                    older["benchmarks"] = [
                        {key: value for key, value in row.items() if key not in newer} for row in kept["benchmarks"]
                    ]
                    store.keep_ended_progress(evaluation_id, stored.finished_at, {**older, "mean_score": 1.0})
                later = EvaluationReads(dispatcher.settings, dispatcher.data.queue, dispatcher.data.store)
                progress = later.status_json("s", [stored], score_levels=True)[0]["progress"]
                assert progress["mean_score"] is None
                for counts in (progress, *progress["benchmarks"]):
                    assert [counts[key] for key in trial_ends] == [0, 0, 0]
                    # Older progress did not count causes, so their counts are unknown.
                    assert counts["failed_by_cause"] is None
                    assert counts["scored_share"] == counts["scored"] / counts["total"]
                assert later.summaries_json("s")[0]["progress"]["mean_score"] is None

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
def test_rollout_views_expose_per_attempt_outcomes_across_deferrals_failures_and_retries(
    dispatcher_stack, tmp_path: Path
) -> None:
    from reef.control.evaluations.progress import AGENT_TIMEOUT_EXCEPTION
    from reef.core.work.evaluation import (
        ATTEMPTS_METADATA,
        CAPACITY_WAIT_ERROR,
        RETRY_WAIT_METADATA,
        RolloutAttempt,
        RolloutResult,
        recorded_attempt_metadata,
    )

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            rollouts_route = f"/reef/scenarios/s/evaluations/{evaluation_id}/rollouts"

            # Four sandbox capacity deferrals (no LLM calls), followed by attempt 5 finishing with AgentTimeoutError.
            base_time = queue.current_time()
            for attempt in range(1, 5):
                take_at = base_time + attempt * 100.0
                taken_item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND], now=take_at)
                assert taken_item is not None and taken_item.attempt_count == attempt
                reason = f"waiting for sandbox capacity: no node free (try {attempt})"
                attempts = recorded_attempt_metadata(
                    taken_item,
                    attempt,
                    RolloutAttempt(
                        "deferred", error=reason, started_at=taken_item.attempt_started_at, ended_at=take_at + 5.0
                    ),
                )
                parked = queue.give_back(
                    EVALUATIONS_QUEUE,
                    taken_item.id,
                    "w",
                    now=take_at + 5.0,
                    available_at=take_at + 6.0,
                    error=CAPACITY_WAIT_ERROR,
                    deferred=True,
                    claim=taken_item,
                    final=True,
                    metadata={RETRY_WAIT_METADATA: True, ATTEMPTS_METADATA: attempts},
                )
                assert parked.started_at is None
                queue.retry(
                    EVALUATIONS_QUEUE,
                    taken_item.id,
                    now=take_at + 7.0,
                    keep_deferrals=True,
                    metadata={RETRY_WAIT_METADATA: False},
                )
            fifth_start = base_time + 5000.0
            fifth_end = fifth_start + 20.0
            fifth = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND], now=fifth_start)
            assert fifth is not None and fifth.attempt_count == 5
            queue.finish(
                EVALUATIONS_QUEUE,
                fifth.id,
                "w",
                RolloutResult(RolloutScore(0.0), trial_exception=AGENT_TIMEOUT_EXCEPTION, truncated_calls=0).to_json(),
                now=fifth_end,
            )
            assert (await finished(client, evaluation_id))["state"] == "finished"

            [row] = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert (row["attempt_count"], row["stopped_attempt_count"], row["deferred_attempt_count"]) == (5, 4, 4)
            # Four earlier deferrals do not anchor started_at; execution time reflects attempt 5 alone.
            assert (row["started_at"], row["attempt_started_at"], row["ended_at"]) == (
                fifth_start,
                fifth_start,
                fifth_end,
            )
            assert [
                (
                    entry["attempt"],
                    entry["outcome"],
                    entry["error"],
                    entry["score"],
                    entry["trial_exception"],
                    entry["started_at"],
                    entry["ended_at"],
                    entry["calls"],
                )
                for entry in row["attempts"]
            ] == [
                (
                    1,
                    "deferred",
                    "waiting for sandbox capacity: no node free (try 1)",
                    None,
                    None,
                    base_time + 100.0,
                    base_time + 105.0,
                    None,
                ),
                (
                    2,
                    "deferred",
                    "waiting for sandbox capacity: no node free (try 2)",
                    None,
                    None,
                    base_time + 200.0,
                    base_time + 205.0,
                    None,
                ),
                (
                    3,
                    "deferred",
                    "waiting for sandbox capacity: no node free (try 3)",
                    None,
                    None,
                    base_time + 300.0,
                    base_time + 305.0,
                    None,
                ),
                (
                    4,
                    "deferred",
                    "waiting for sandbox capacity: no node free (try 4)",
                    None,
                    None,
                    base_time + 400.0,
                    base_time + 405.0,
                    None,
                ),
                (5, "finished", None, 0.0, AGENT_TIMEOUT_EXCEPTION, fifth_start, fifth_end, None),
            ]

            # Retrying the timed-out rollout archives attempt 5's result before attempt 6 runs.
            retry_route = f"/reef/scenarios/s/evaluations/{evaluation_id}/retry"
            assert (await client.post(retry_route, headers=AUTH, json={"timed_out": True})).status == 202
            sixth_start = base_time + 6000.0
            sixth = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND], now=sixth_start)
            assert sixth is not None and sixth.attempt_count == 6
            [running_row] = (await (await client.get(f"{rollouts_route}?calls=false", headers=AUTH)).json())[
                "rollouts"
            ]
            assert (running_row["started_at"], running_row["attempt_started_at"]) == (fifth_start, sixth_start)
            assert [
                (entry["attempt"], entry["outcome"], entry["started_at"]) for entry in running_row["attempts"]
            ] == [
                (1, "deferred", base_time + 100.0),
                (2, "deferred", base_time + 200.0),
                (3, "deferred", base_time + 300.0),
                (4, "deferred", base_time + 400.0),
                (5, "finished", fifth_start),
                (6, "running", sixth_start),
            ]
            assert running_row["attempts"][4]["score"] == 0.0
            assert running_row["attempts"][4]["trial_exception"] == AGENT_TIMEOUT_EXCEPTION
            assert running_row["attempts"][5]["ended_at"] is None
            assert "calls" not in running_row["attempts"][0]

            # Cancelling attempt 6 and resuming preserves attempt 6 as cancelled when attempt 7 finishes.
            assert (
                await client.post(f"/reef/scenarios/s/evaluations/{evaluation_id}/cancel", headers=AUTH)
            ).status == 200
            assert (
                await client.post(f"/reef/scenarios/s/evaluations/{evaluation_id}/resume", headers=AUTH)
            ).status == 202
            seventh_start = base_time + 7000.0
            seventh_end = seventh_start + 15.0
            seventh = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND], now=seventh_start)
            assert seventh is not None and seventh.attempt_count == 7
            queue.finish(
                EVALUATIONS_QUEUE,
                seventh.id,
                "w",
                RolloutResult(RolloutScore(1.0), truncated_calls=0).to_json(),
                now=seventh_end,
            )
            assert (await finished(client, evaluation_id))["mean_score"] == 1.0
            [final_row] = (await (await client.get(f"{rollouts_route}?calls=false", headers=AUTH)).json())["rollouts"]
            assert (final_row["started_at"], final_row["attempt_started_at"], final_row["ended_at"]) == (
                fifth_start,
                seventh_start,
                seventh_end,
            )
            assert [
                (entry["attempt"], entry["outcome"], entry["score"], entry["started_at"])
                for entry in final_row["attempts"]
            ] == [
                (1, "deferred", None, base_time + 100.0),
                (2, "deferred", None, base_time + 200.0),
                (3, "deferred", None, base_time + 300.0),
                (4, "deferred", None, base_time + 400.0),
                (5, "finished", 0.0, fifth_start),
                (6, "cancelled", None, sixth_start),
                (7, "finished", 1.0, seventh_start),
            ]
            assert final_row["attempts"][5]["error"] == CANCELLED_ERROR
            assert final_row["attempts"][6]["ended_at"] == seventh_end

    asyncio.run(run())


@pytest.mark.integration
def test_rollout_views_reconstruct_legacy_attempts_without_recorded_metadata(dispatcher_stack, tmp_path: Path) -> None:
    from reef.core.work.evaluation import RolloutResult

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            harness = {"name": "terminus-2"}
            request = ArtifactEvaluationRequest(
                artifact_id, "weights", harness=harness, task_names=("add",), rollouts_per_task=2
            )
            for repeat in (0, 1):
                rollout = EvaluationRollout(
                    "s", "e", artifact_id, "weights", 0, "add", repeat, PolicyModel("m"), harness, "docker", {}
                )
                queue.append(rollout_work(rollout))
            with dispatcher.lifecycle.access.locked("s") as current:
                current.store.evaluations.create(
                    evaluation_id="e", owner="test", request=request, created_at=time.time()
                )
            # Repeat 0: two unrecorded deferrals, then finished on attempt 3 -> attempts 1..2 are unambiguously deferred.
            for _ in range(2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item is not None and item.payload["repeat"] == 0
                queue.give_back(EVALUATIONS_QUEUE, item.id, "w", error="waiting for capacity", deferred=True)
            third = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert third is not None and third.payload["repeat"] == 0
            queue.finish(
                EVALUATIONS_QUEUE, third.id, "w", RolloutResult(RolloutScore(1.0), truncated_calls=0).to_json()
            )
            # Repeat 1: one unrecorded deferral and one unrecorded failure, then finished -> earlier outcomes unknown.
            first_r1 = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert first_r1 is not None and first_r1.payload["repeat"] == 1
            queue.give_back(EVALUATIONS_QUEUE, first_r1.id, "w", error="waiting for capacity", deferred=True)
            second_r1 = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert second_r1 is not None and second_r1.payload["repeat"] == 1
            queue.fail(EVALUATIONS_QUEUE, second_r1.id, "w", "transient error", retryable=True)
            third_r1 = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert third_r1 is not None and third_r1.payload["repeat"] == 1
            queue.finish(
                EVALUATIONS_QUEUE, third_r1.id, "w", RolloutResult(RolloutScore(0.5), truncated_calls=0).to_json()
            )

            rows = (
                await (await client.get("/reef/scenarios/s/evaluations/e/rollouts?calls=false", headers=AUTH)).json()
            )["rollouts"]
            assert [(entry["attempt"], entry["outcome"]) for entry in rows[0]["attempts"]] == [
                (1, "deferred"),
                (2, "deferred"),
                (3, "finished"),
            ]
            assert [(entry["attempt"], entry["outcome"]) for entry in rows[1]["attempts"]] == [
                (1, "unknown"),
                (2, "unknown"),
                (3, "finished"),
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

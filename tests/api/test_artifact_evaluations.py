"""A client evaluates an artifact of a snapshot: Reef runs the rollouts and stores their policy evaluation."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import math
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import urlencode

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import served_weights_live
from tests.support.task_service_stubs import task_for
from tests.support.trajectory_uploads import dispatcher_for

from reef.artifact import InMemoryRepositoryBackend
from reef.artifact.artifact import Artifact
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations, RetrySelectionConflictError
from reef.control.operations.automatic_evaluations import NewArtifact, NewArtifacts
from reef.control.operations.data import DataAccess
from reef.control.operations.evaluation_activations import ACTIVATION_ATTEMPTS
from reef.control.operations.evaluation_progress import (
    CANCELLED_ERROR,
    FAILURES_ERROR,
    ROLLOUTS_LOST_ERROR,
    STOPPED_ERROR,
    evaluation_stop_reason,
    rollout_work,
)
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_reads_calls import CALLS_SETTLE_SECONDS
from reef.control.operations.evaluation_results import FAILURE_CHECK_ROLLOUTS, EvaluationResults
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.scored_rollouts import ScoredRolloutProcessor
from reef.control.recipe import Recipe
from reef.control.recipe.interface import CallFinished, StartEvaluation
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.control.workers import work_retention
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import CommitPendingError, InternalError, UpstreamLimit, UpstreamStatusError
from reef.core.evaluation import ArtifactEvaluationRequest, EvaluationCall, EvaluationCallSummary, PolicyModel
from reef.core.serving import ServedArtifact
from reef.core.snapshot import SnapshotRef
from reef.core.tasks import write_harbor_task
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    item_position,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate, activation_reference
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.task_environment import HARBOR_MODAL_ENVIRONMENT
from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import TreeAgent
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.tree import HarnessTree
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.startup import serving_evaluation
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import files_digest
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.evaluations import EvaluationStateConflictError, EvaluationStore, StoredEvaluation
from reef.storage.scenario.record_items import evaluation_call_item
from reef.storage.sql.scenario.evaluations import SQLEvaluationStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioDatabase
from reef.train.harness_backend.facts import HarnessFacts

TOKEN = "artifact-evaluation-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class ArtifactHandler(InferenceHandler):
    """Answers every chat call, and records the artifact that it was asked to answer from."""

    def __init__(self) -> None:
        self.artifact_ids: list[str] = []
        self.models: list[str] = []

    async def inference(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.artifact_ids.append(artifact.artifact_id)
        self.models.append(payload["model"])
        return {"choices": [{"message": {"role": "assistant", "content": "ls"}, "finish_reason": "stop"}]}


class ArtifactRuntime(InferenceRuntime):
    """A runtime that answers each call from the snapshot that the call names, as a sampler for each checkpoint.

    Its engine serves every scenario under one model name, so control writes the ``served_models`` rows that the
    inference routes answer from."""

    def __init__(self, *, any_artifact: bool = True) -> None:
        super().__init__(base_url="http://runtime.invalid")
        self.handler = ArtifactHandler()
        self.served: list[str] = []
        #: The scenario of each served artifact, and each serving config that inference applied.
        self.serve_scenarios: list[str] = []
        self.applied: list[str] = []
        self.serve_configs: list[dict] = []
        self.evaluations: list[tuple[str, str] | None] = []
        self.serve_error: str | None = None
        self.any_artifact = any_artifact

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handler

    @property
    def served_weight_kind(self):
        return "model_adapter"

    def served_model_name(self, scenario: str) -> str:
        return "base"

    @property
    def serves_any_artifact(self) -> bool:
        return self.any_artifact

    def artifact_model(self, artifact: Artifact) -> PolicyModel:
        return PolicyModel("base", f"sampler:{artifact.artifact_id}")

    def apply_serving_config(self, scenario, override):
        self.applied.append(scenario)

    def serve_artifact(self, artifact: Artifact, *, scenario: str, serving_config) -> ServedArtifact:
        self.served.append(artifact.artifact_id)
        self.serve_configs.append(dict(serving_config))
        self.evaluations.append(serving_evaluation())
        self.serve_scenarios.append(scenario)
        if self.serve_error is not None:
            raise ValueError(self.serve_error)
        return ServedArtifact(artifact.artifact_id, self.base_url, f"engine:{artifact.artifact_id}")

    def activate_checkpoint(self, artifact, *, scenario=None):
        return "load-0"

    def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact:
        """The test binding: the test engine answers every scenario's active artifact under ``base``."""
        return ServedArtifact(artifact_id, self.base_url, self.served_model_name(scenario))


class ModelCallingLab(TaskLab):
    """Calls the model once through the agent's api_base, then scores the rollout with the task's reward."""

    def __init__(self, rewards: dict[str, float], failing: frozenset[str] = frozenset()) -> None:
        self.rewards = rewards
        self.failing = failing

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        if task_path.name in self.failing:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": f"solve {task_path.name}"}]})
        request = urllib.request.Request(
            f"{agent['kwargs']['api_base']}/chat/completions",
            data=body.encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        return RolloutRow(rewards={"reward": self.rewards[task_path.name]})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def archive(root: Path, *names: str) -> bytes:
    """A tar.gz of one Harbor task directory for each name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for port, name in enumerate(names, start=9000):
            tar.add(write_harbor_task(task_for(name, "record-1", port), root / str(port)), arcname=name)
    return buffer.getvalue()


def evaluating_server(dispatcher: Dispatcher, lab: TaskLab, **options: Any) -> tuple[TestServer, ArtifactEvaluations]:
    """The service and its evaluations. As in one process, the evaluation workers serve each candidate themselves;
    ``options`` go to ``ArtifactEvaluations``."""
    evaluations = ArtifactEvaluations(dispatcher, **options)
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="evaluation-test", lab=lab
        )
    )
    return TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations)), evaluations


async def finished(client: TestClient, evaluation_id: str) -> dict[str, Any]:
    for _ in range(600):
        answer = await (await client.get(f"/reef/scenarios/s/evaluations/{evaluation_id}", headers=AUTH)).json()
        if answer["state"] not in ("queued", "running"):
            return answer
        await asyncio.sleep(0.05)
    raise AssertionError("the evaluation did not end")


async def created(
    client: TestClient, tmp_path: Path, *names: str, owner: str | None = None, scenario_name: str = "s"
) -> str:
    """Create ``scenario_name`` with eval tasks ``names`` in the data of ``owner`` (None: the scenario's own name),
    and return its active artifact."""
    scenario: dict[str, str] = {"name": scenario_name} if owner is None else {"name": scenario_name, "owner": owner}
    await client.post("/reef/scenarios", headers=AUTH, json=scenario)
    metadata = urlencode({"metadata": json.dumps({"scenarios": {scenario_name: "eval"}})})
    upload = await client.post(
        f"/reef/namespaces/{owner or scenario_name}/data/tasks?{metadata}",
        headers={**AUTH, "Content-Type": "application/gzip"},
        data=archive(tmp_path, *names),
    )
    assert upload.status == 201, await upload.text()
    artifacts = await (await client.get(f"/reef/scenarios/{scenario_name}/artifacts", headers=AUTH)).json()
    return next(row["artifact_id"] for row in artifacts["artifacts"] if row["active"])


async def taken(queue: WorkQueue, worker_id: str = "w", kind: str = EVALUATION_ROLLOUT_KIND) -> WorkItem:
    """The next item of ``kind`` that ``worker_id`` takes from the evaluations queue. A rollout enters the queue when
    the results thread settles its evaluation, so the take waits up to 10 seconds."""
    for _ in range(200):
        item = queue.take(EVALUATIONS_QUEUE, worker_id, [kind])
        if item is not None:
            return item
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {kind} item entered the queue")


@pytest.mark.integration
def test_evaluation_start_id_replays_one_evaluation_and_rejects_a_different_request(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    route = "/reef/scenarios/s/evaluations"

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            capability = await client.get("/reef/scenarios/s/evaluation-capabilities", headers=AUTH)
            assert capability.status == 200 and await capability.json() == {"evaluation_start_id": True}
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
            assert len(dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1
            other_artifact = await created(client, tmp_path / "other", "sort", scenario_name="other")
            separate = await client.post(
                "/reef/scenarios/other/evaluations", headers=AUTH, json={**body, "artifact_id": other_artifact}
            )
            assert separate.status == 202
            assert (await separate.json())["evaluation_id"] != evaluation_id

    asyncio.run(run())


@pytest.mark.integration
def test_a_store_without_keyed_starts_keeps_unkeyed_evaluations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluation_store = SQLiteScenarioDatabase.evaluation_store

    def open_legacy_store(database: SQLiteScenarioDatabase) -> EvaluationStore:
        store = evaluation_store(database)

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
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            route = "/reef/scenarios/s/evaluations"
            capability = await client.get("/reef/scenarios/s/evaluation-capabilities", headers=AUTH)
            assert capability.status == 200 and await capability.json() == {"evaluation_start_id": False}
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            unsupported = await client.post(route, headers=AUTH, json={**body, "start_id": "request-1"})
            assert unsupported.status == 501
            assert dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s") == ()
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
    tmp_path: Path, monkeypatch, interruption: str
) -> None:
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    dispatcher = dispatcher_for(tmp_path, Recipe(), factory, live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher, pin_task_files=True)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    original_append = dispatcher.queue.append
    restored_body: dict[str, object] = {}
    accepted_digest = ""

    async def interrupted() -> str:
        nonlocal accepted_digest
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            original = dispatcher.data_store.read("s", "add")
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
                patch.setattr(dispatcher.queue, "append", interrupt)
                with pytest.raises(RuntimeError, match="control stopped"):
                    evaluations.start("s", restored_body)
            [stored] = evaluation_reads.newest("s")
            if interruption == "after_append":
                replay = evaluations.start("s", restored_body)
                assert replay.evaluation_id == stored.evaluation_id
                assert len(dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1
            if interruption == "cancelled":
                cancelled = await client.post(
                    f"/reef/scenarios/s/evaluations/{stored.evaluation_id}/cancel", headers=AUTH
                )
                assert cancelled.status == 200
            if interruption == "expired":
                with dispatcher.locked_scenario("s"):
                    worker = "first-worker"
                    first = dispatcher.queue.take(EVALUATIONS_QUEUE, worker, [EVALUATION_ROLLOUT_KIND])
                    assert first is not None
                    dispatcher.queue.start(EVALUATIONS_QUEUE, first.id, worker)
                    dispatcher.queue.finish(
                        EVALUATIONS_QUEUE, first.id, worker, {"score": RolloutScore(1.0).to_json()}
                    )
                    with monkeypatch.context() as patch:
                        patch.setattr(dispatcher, "work_retention_seconds", 0.000001)
                        dispatcher.queue.maintenance.delete_final(finished_before=time.time())
                        assert dispatcher.queue.read(EVALUATIONS_QUEUE, first.id) is None
                        replay = evaluations.start("s", restored_body)
                        assert replay.evaluation_id == stored.evaluation_id
                        assert replay.state == "failed" and replay.error == STOPPED_ERROR
                        assert replay.stop_reason == "service_stopped"
                        assert not dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s")
            if interruption == "before_append":
                replacement = write_harbor_task(task_for("add", "record-2", 9000), tmp_path / "changed")
                changed = dispatcher.data_store.replace_task("s", "add", replacement)
                assert changed.digest != accepted_digest
            return stored.evaluation_id

    evaluation_id = asyncio.run(interrupted())
    if interruption in ("after_append", "expired"):
        return

    restarted = dispatcher_for(tmp_path, Recipe(), factory, live=served_weights_live(ArtifactRuntime()))

    async def after_restart() -> None:
        server, restored_evaluations = evaluating_server(restarted, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            if interruption == "cancelled":
                restored_evaluations.results.finisher.fail_stopped()
                assert not restarted.queue.items(EVALUATIONS_QUEUE, scenario="s")
                resumed = await client.post(f"/reef/scenarios/s/evaluations/{evaluation_id}/resume", headers=AUTH)
                assert resumed.status == 202, await resumed.text()
            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            replay = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=restored_body)
            assert replay.status == 202
            assert (await replay.json())["evaluation_id"] == evaluation_id
            [rollout] = restarted.queue.items(EVALUATIONS_QUEUE, scenario="s")
            path = LocalCandidateEndpoints(restarted.candidates).task_version(rollout_of(rollout))[0]
            assert files_digest(path) == accepted_digest

    asyncio.run(after_restart())


@pytest.mark.integration
def test_a_model_artifact_is_evaluated_with_the_configured_harness_on_the_snapshot_it_names(tmp_path: Path) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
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
            assert (dispatcher.candidates.candidate_task("s", "add") / "task.toml").is_file()
            with pytest.raises(ReefError, match="uses no task"):
                dispatcher.candidates.candidate_task("s", "missing")
            # A worker in another Pod finds each task by its name: a path here would mean nothing there.
            queued = dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s")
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
            newest = dispatcher.coordination.served_models.current_request("s").payload.get("serving_config", {})
            assert (
                runtime.serve_scenarios == ["s"] * 10 and runtime.serve_configs == [newest] * 10
            ), "inference serves the candidate with the config of the scenario's newest request"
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
            store = dispatcher.data_store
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


class JudgingLab(ModelCallingLab):
    """As ``ModelCallingLab``, and the verifier of each trial writes two judge calls, a bad line and a trajectory."""

    def __init__(self, rewards: dict[str, float], trials: Path) -> None:
        super().__init__(rewards)
        self.trials = trials

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
        judge = self.trials / key / "verifier" / "judge"
        judge.mkdir(parents=True)
        asked = [{"role": "user", "content": "rate the answer"}]
        lines = [
            {
                "request": {"model": "judge", "messages": asked},
                "response": {"choices": [{"message": {"role": "assistant", "content": "4"}, "finish_reason": "stop"}]},
                "started_at": 5.0,
                "duration_s": 0.5,
                "label": "judge:quality",
            },
            {"request": {"model": "judge", "messages": asked}, "response": {"error": "busy"}, "status": 429,
             "started_at": 6.0, "duration_s": 0.1},
        ]  # fmt: skip
        (judge / "calls.jsonl").write_text("\n".join([*map(json.dumps, lines), "not json"]) + "\n")
        document = {"schema_version": "ATIF-v1.4", "agent": {"name": "judge"}, "steps": [{"source": "user"}]}
        (judge / "trajectory.json").write_text(json.dumps(document))
        rewards = {**row.rewards, "rule": 1.0, "judge": 0.5, "unbounded": math.inf}
        return replace(row, rewards=rewards, trial_uri=(self.trials / key).as_uri())


@pytest.mark.integration
def test_an_evaluation_keeps_the_calls_and_trajectories_that_its_verifier_wrote(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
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
            assert without_calls == [
                {key: value for key, value in rollout.items() if key not in totals}
            ], "a read without the call totals keeps every other field"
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
            written, stitched = (
                await (await client.get(f"{trajectories_route}?caller=verifier", headers=AUTH)).json()
            )["trajectories"]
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

            dispatcher.queue.maintenance.delete_final(finished_before=time.time())
            item_id = rollout_item_id(accepted["evaluation_id"], 0, 0)
            assert dispatcher.queue.read(EVALUATIONS_QUEUE, item_id) is None
            [unpaged] = (await (await client.get(rollouts_route, headers=AUTH)).json())["rollouts"]
            assert unpaged["calls"] == rollout["calls"]
            assert unpaged["latest_calls"] is None, "the queue no longer knows the last attempt"
            assert unpaged["verifier_calls"] == rollout["verifier_calls"]
            page = await (await client.get(f"{rollouts_route}?offset=0&limit=1", headers=AUTH)).json()
            assert (page["offset"], page["total"], page["rollouts"]) == (0, 1, [unpaged])

    asyncio.run(run())


@pytest.mark.integration
def test_a_rollout_page_materializes_only_its_range_of_a_large_waiting_evaluation(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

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
            with dispatcher.locked_scenario("s") as current:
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
def test_filtered_rollout_pages_keep_numeric_repeat_order(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    evaluations = ArtifactEvaluations(dispatcher)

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
            with dispatcher.locked_scenario("s") as current:
                current.store.evaluations.create(
                    evaluation_id=evaluation_id, owner="test", request=request, created_at=time.time()
                )
            calls = dispatcher.data_store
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
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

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
            with dispatcher.locked_scenario("s") as current:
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
def test_an_evaluation_keeps_at_most_its_max_concurrent_rollouts_in_the_queue(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    def scored(item: WorkItem, value: float) -> None:
        queue.start(EVALUATIONS_QUEUE, item.id, "w")
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def queued_rollouts(count: int) -> list[WorkItem]:
        for _ in range(200):
            items = [item for item in queue.items(EVALUATIONS_QUEUE, scenario="s") if not item.final]
            if len(items) == count:
                return sorted(items, key=lambda item: item.id)
            await asyncio.sleep(0.05)
        raise AssertionError(f"the queue did not hold {count} rollouts that are not final")

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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

            first, second = await queued_rollouts(2)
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
            still_queued, third = await queued_rollouts(2)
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
            [last] = await queued_rollouts(1)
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
def test_an_evaluation_on_e2b_adds_the_rollouts_of_each_task_whose_template_item_is_final(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    def scored(item: WorkItem, value: float) -> None:
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item.id
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})

    async def open_items(kind: str, count: int) -> list[WorkItem]:
        for _ in range(200):
            items = [item for item in queue.items(EVALUATIONS_QUEUE, scenario="s", kind=kind) if not item.final]
            if len(items) == count:
                return sorted(items, key=lambda item: item.id)
            await asyncio.sleep(0.05)
        raise AssertionError(f"the queue did not hold {count} {kind} items that are not final")

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = ArtifactEvaluations(dispatcher)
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
            add_template, sort_template = await open_items(TASK_TEMPLATE_KIND, 2)
            assert [item.payload["task_name"] for item in (add_template, sort_template)] == ["add", "sort"]
            assert queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND) == ()
            # A ready template of a later task starts its rollouts while the template of an earlier task builds.
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == add_template.id
            assert queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND]).id == sort_template.id
            queue.finish(EVALUATIONS_QUEUE, sort_template.id, "w", {})
            first, second = await open_items(EVALUATION_ROLLOUT_KIND, 2)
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
                evaluations.retry("s", evaluation_id, expected_attempts={rollout_item_id(evaluation_id, 0, 0): 1})
            assert not isinstance(refusal.value, EvaluationStateConflictError)
            # The rollouts of the earlier task start once its template is ready and the limit lets them.
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            await asyncio.sleep(0.3)
            assert len(await open_items(EVALUATION_ROLLOUT_KIND, 2)) == 2
            for item in (first, second):
                scored(item, 0.0)
            for item in await open_items(EVALUATION_ROLLOUT_KIND, 2):
                scored(item, 1.0)

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0, 1.0]},
                {"task": "sort", "scores": [0.0, 0.0]},
            ]

    asyncio.run(run())


@pytest.mark.integration
def test_a_failed_template_item_still_adds_its_tasks_rollouts_and_a_cancel_ends_the_others(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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
            for _ in range(200):
                rollouts = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
                if rollouts:
                    break
                await asyncio.sleep(0.05)
            assert [item.payload["task_name"] for item in rollouts] == ["add"]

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
    tmp_path: Path, rollout_kept: bool
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            add_template = queue.take(EVALUATIONS_QUEUE, "w", [TASK_TEMPLATE_KIND])
            queue.finish(EVALUATIONS_QUEUE, add_template.id, "w", {})
            for _ in range(200):
                if queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND):
                    break
                await asyncio.sleep(0.05)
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
def test_an_evaluation_on_e2b_builds_the_templates_of_the_next_tasks_ahead(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("reef.control.operations.evaluation_results_end.TEMPLATE_TASKS_AHEAD", 1)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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
            for _ in range(200):
                if queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)) is not None:
                    break
                await asyncio.sleep(0.05)
            [rollout] = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
            assert rollout.payload["task_name"] == "add"
            assert queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 1)).state == "queued"

    asyncio.run(run())


class OwnerTemplates(TaskTemplateBuilder):
    """A builder that finds a task's image by owner and task name, as a registry builder does: it keeps
    ``(owner, scenario, task_name)`` of each build in ``builds`` and builds nothing."""

    def __init__(self) -> None:
        self.builds: list[tuple[str | None, str, str]] = []

    async def build_for_version(
        self, owner: str | None, scenario: str, task_name: str, task_directory: Path, *, task_digest: str | None
    ) -> None:
        assert (task_directory / "task.toml").is_file()
        self.builds.append((owner, scenario, task_name))


@pytest.mark.integration
def test_the_template_worker_builds_for_the_owner_of_the_scenarios_record_not_its_name(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    builder = OwnerTemplates()
    dispatcher.workers.add(
        TaskTemplateWorker(
            queue, LocalCandidateEndpoints(dispatcher.candidates), builder, worker_id="evaluation-templates"
        )
    )

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            # The scenario's name says nothing of the owner whose data holds its tasks.
            artifact_id = await created(client, tmp_path, "add", owner="workspace-7")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "sandbox": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            evaluation_id = (await response.json())["evaluation_id"]
            for _ in range(200):
                if queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND):
                    break
                await asyncio.sleep(0.05)
            template = queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 0))
            assert (template.state, template.payload["owner"]) == ("finished", "workspace-7")
            assert builder.builds == [("workspace-7", "s", "add")]

    asyncio.run(run())


class EnvironmentCallingLab(ModelCallingLab):
    """A ``ModelCallingLab`` that keeps the task name and the Harbor environment config of each trial in ``trials``."""

    def __init__(self, rewards: dict[str, float]) -> None:
        super().__init__(rewards)
        self.trials: list[tuple[str, Mapping[str, Any]]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.trials.append((task_path.name, overrides["environment"]))
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


class PayloadReads:
    """The ``payload`` flag of each ``items`` read of ``queue`` since the wrap, in ``flags``. Each rollout's payload
    repeats the evaluation's harness, so a read of all the rollouts with payloads grows with the harness size."""

    def __init__(self, queue: Any) -> None:
        self.flags: list[bool] = []
        read = queue.items

        def items(*args: Any, payload: bool = True, **kwargs: Any) -> Any:
            self.flags.append(payload)
            return read(*args, payload=payload, **kwargs)

        queue.items = items


@pytest.mark.integration
def test_with_prepared_templates_required_a_failed_template_runs_no_trial_and_a_retry_builds_it_first(
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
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
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def rollout_of(task: str) -> WorkItem:
        for _ in range(200):
            found = [
                item
                for item in queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND)
                if item.payload["task_name"] == task
            ]
            if found:
                return found[0]
            await asyncio.sleep(0.05)
        raise AssertionError(f"the queue holds no rollout of {task!r}")

    async def states(client: TestClient, route: str) -> list[tuple[str, str]]:
        listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
        return [(row["task"], row["state"]) for row in listed]

    async def run() -> None:
        # No worker runs: the test takes and ends each item itself.
        evaluations = ArtifactEvaluations(dispatcher, requires_prepared_templates=True)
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
            for _ in range(200):
                retried = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                if retried is not None:
                    break
                await asyncio.sleep(0.05)
            assert retried is not None and retried.id == add.id
            queue.finish(EVALUATIONS_QUEUE, add.id, "w", {"score": RolloutScore(1.0).to_json()})

            answer = await finished(client, evaluation_id)
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [
                {"task": "add", "scores": [1.0]},
                {"task": "sort", "scores": [0.5]},
            ]

    asyncio.run(run())


def test_an_evaluation_on_a_collection_runs_its_eval_tasks_and_scores_each_benchmark(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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
            ended |= {"failed_by_cause": {}}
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


class RolloutMeanActivation(EvaluatedActivation):
    """A deployment plugin that inherits the legacy rollout-mean rule."""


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
    tmp_path: Path,
    average: str,
    scores: tuple[float | None, ...],
    threshold: float,
    rule_type: type[EvaluatedActivation],
    expected_score: float | None,
    activates: bool,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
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
            with dispatcher.locked_scenario("s") as scenario:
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
                with dispatcher.locked_scenario("s") as current:
                    store = current.store.evaluations
                    stored = store.read(evaluation_id)
                    kept = store.ended_progress([evaluation_id])[evaluation_id]
                    older = {key: value for key, value in kept.items() if key not in newer}
                    older["benchmarks"] = [
                        {key: value for key, value in row.items() if key not in newer} for row in kept["benchmarks"]
                    ]
                    store.keep_ended_progress(evaluation_id, stored.finished_at, {**older, "mean_score": 1.0})
                later = EvaluationReads(dispatcher, EvaluationResults(dispatcher))
                progress = later.status_json("s", [stored], score_levels=True)[0]["progress"]
                assert progress["mean_score"] is None
                for counts in (progress, *progress["benchmarks"]):
                    assert [counts[key] for key in trial_ends] == [0, 0, 0]
                    # Older progress did not count causes, so their counts are unknown.
                    assert counts["failed_by_cause"] is None
                    assert counts["scored_share"] == counts["scored"] / counts["total"]
                assert later.summaries_json("s")[0]["progress"]["mean_score"] is None

    asyncio.run(run())


def test_a_retry_that_arrives_while_an_evaluation_ends_runs_after_the_end_and_reopens_it(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        store_end = evaluations.results.finisher.end
        retries: list[threading.Thread] = []

        def end_while_a_retry_arrives(current, evaluation_id, request, **ending):
            if not retries:
                entered = threading.Event()

                def run_retry():
                    entered.set()
                    evaluations.retry("s", evaluation_id)

                retry = threading.Thread(target=run_retry)
                retry.start()
                assert entered.wait(timeout=5)
                # The client treats a stopped thread as a completed retry. Publish it only after it starts.
                retries.append(retry)
                # The retry waits for the scenario's lock, which the settle holds from its read of the rollouts:
                # it cannot finish while the end is stored. An end that is stored under no lock lets it finish.
                retry.join(timeout=5)
            return store_end(current, evaluation_id, request, **ending)

        evaluations.results.finisher.end = end_while_a_retry_arrives
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            scored = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.finish(EVALUATIONS_QUEUE, scored.id, "w", {"score": RolloutScore(0.0).to_json()})
            failed = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, failed.id, "w", "the sandbox stopped", retryable=False)
            for _ in range(200):
                if retries and not retries[0].is_alive():
                    break
                await asyncio.sleep(0.05)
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


def test_an_evaluation_with_num_samples_runs_that_many_tasks_chosen_by_their_names(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        # No worker runs: the test reads the accepted requests only.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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


def test_an_evaluation_with_a_harbor_agent_starts_without_reading_a_task_file(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    def refuse(item) -> Path:
        raise AssertionError(f"the start read the files of {item.item_id}")

    async def run() -> None:
        # No worker runs, so only the start can read a task file.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            monkeypatch.setattr(DataAccess.of(dispatcher).require_store(), "task_path", refuse)
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "task_names": ["sort"],
                "log_probs": True,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            request = (await response.json())["request"]
            assert (request["task_names"], request["log_probs"]) == (["sort"], True)
            [rollout] = dispatcher.queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert rollout_of(rollout).log_probs is True

    asyncio.run(run())


def test_an_evaluation_without_a_sandbox_runs_in_the_deployments_task_sandbox(tmp_path: Path) -> None:
    """A request that names no sandbox takes ``sandbox.tasks.provider``; a request that names one keeps it, and a
    request that names the old key ``environment`` is refused."""
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher, task_sandbox_provider="modal")
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "task_names": ["sort"]}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            assert (await response.json())["request"]["sandbox"] == "modal"
            named = {**body, "sandbox": "docker"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=named)
            assert response.status == 202, await response.text()
            assert (await response.json())["request"]["sandbox"] == "docker"
            # A client's request that names the old key is refused; stored values keep reading it.
            old = {**body, "environment": "e2b"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=old)
            assert response.status == 400 and "names its sandbox provider in sandbox" in await response.text()

    asyncio.run(run())


def test_a_cancelled_evaluation_fails_with_its_rollouts_and_starts_no_waiting_rollout(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        # No worker runs: the test takes the one rollout in the queue, and three rollouts wait.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            taken = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, taken.id, "w")

            answer = await (await client.post(f"{route}/cancel", headers=AUTH)).json()
            assert (answer["state"], answer["error"]) == ("failed", CANCELLED_ERROR)
            assert [(item.state, item.error) for item in queue.items(EVALUATIONS_QUEUE, scenario="s")] == [
                ("failed", CANCELLED_ERROR)
            ]
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [row["state"] for row in listed] == ["failed", "waiting", "waiting", "waiting"]
            # The cancel ended the failed rollout, and its work did not fail: it has no cause, as in the progress.
            assert [row["cause"] for row in listed] == [None] * 4
            # A second cancel changes nothing; an unknown evaluation is 404.
            again = await (await client.post(f"{route}/cancel", headers=AUTH)).json()
            assert again == answer
            unknown = await client.post("/reef/scenarios/s/evaluations/unknown/cancel", headers=AUTH)
            assert unknown.status == 404

    asyncio.run(run())


def test_a_task_lookup_reads_the_task_directory_outside_the_scenario_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Cell reads its Compose tasks through a view whose path waits until the task's images are built
    # (reef_cell.execution.compose_images). The wait must not hold the scenario's lock, and a template build, which
    # makes those images, must not wait for the view.
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    store = dispatcher.data_store.task_files
    stored_path = store.path
    lock_states: list[bool] = []

    def view_path(scenario: str, digest: str) -> Path:
        def take_lock() -> None:
            with dispatcher.access.registry.lock_for("s", blocking=False) as acquired:
                lock_states.append(acquired)

        other = threading.Thread(target=take_lock)
        other.start()
        other.join()
        return stored_path(scenario, digest)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add")

    try:
        asyncio.run(run())
        # Stop background workers so none of them holds the scenario lock when view_path probes it.
        dispatcher.workers.stop()
        monkeypatch.setattr(store, "path", view_path)
        monkeypatch.setattr(store, "stored_path", stored_path)
        item = dispatcher.data_store.read("s", "add")
        assert item is not None

        path, digest = dispatcher.candidates.candidate_task_version("s", "add")
        assert (lock_states, digest, files_digest(path)) == ([True], item.digest, item.digest)
        assert dispatcher.candidates.candidate_task_version("s", "add", stored=True) == (path, item.digest)
        pinned = dispatcher.candidates.candidate_task_for_digest("s", "add", item.digest, stored=True)
        assert (pinned, lock_states) == (path, [True])
        with pytest.raises(ReefError, match="uses no task 'missing'"):
            dispatcher.candidates.candidate_task_version("s", "missing")
    finally:
        dispatcher.close()


@pytest.mark.parametrize("pin_task_files", [False, True])
def test_a_retry_after_a_task_replace_uses_the_configured_task_version(tmp_path: Path, pin_task_files: bool) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    endpoints = LocalCandidateEndpoints(dispatcher.candidates)

    async def run() -> None:
        server = TestServer(
            create_app(
                dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher, pin_task_files=pin_task_files)
            )
        )
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            first, first_digest = endpoints.task_version(rollout_of(item))
            queue.fail(
                EVALUATIONS_QUEUE, item.id, "w", "the task's compose file reads an unset variable", retryable=False
            )

            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
                tar.add(write_harbor_task(task_for("add", "record-2", 9000), tmp_path / "fixed"), arcname="add")
            gzip = {**AUTH, "Content-Type": "application/gzip"}
            put = await client.put("/reef/namespaces/s/data/tasks/add", headers=gzip, data=buffer.getvalue())
            assert put.status == 200, await put.text()
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202

            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            second, second_digest = endpoints.task_version(rollout_of(item))
            assert item.attempt_count == 2 and first.is_dir()
            assert (second == first) is pin_task_files
            assert (second_digest == first_digest) is pin_task_files
            # The detail read gives the pinned digests; the list leaves them out.
            saved = (await (await client.get(route, headers=AUTH)).json())["request"]
            if pin_task_files:
                assert saved["task_digests"] == [first_digest]
            else:
                assert "task_digests" not in saved
            listed = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
            summaries = await client.get("/reef/scenarios/s/evaluations?summary=true", headers=AUTH)
            listed += (await summaries.json())["evaluations"]
            assert listed and all("task_digests" not in view["request"] for view in listed)

            new = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert new.status == 202, await new.text()
            next_item = queue.take(EVALUATIONS_QUEUE, "new", [EVALUATION_ROLLOUT_KIND])
            assert next_item is not None
            latest, latest_digest = endpoints.task_version(rollout_of(next_item))
            assert latest != first
            assert latest_digest == files_digest(latest) == dispatcher.data_store.read("s", "add").digest

    asyncio.run(run())


@pytest.mark.integration
def test_a_deferred_evaluation_task_uses_the_files_from_its_keyed_start(tmp_path: Path) -> None:
    # On e2b, both the template build and the deferred rollout read the task: the check covers docker's rollout too.
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    endpoints = LocalCandidateEndpoints(dispatcher.candidates)
    service = ArtifactEvaluations(dispatcher, pin_task_files=True)
    route = "/reef/scenarios/s/evaluations"

    async def take(kind: str, task_name: str) -> WorkItem:
        item = await taken(queue, kind=kind)
        assert item.payload["task_name"] == task_name
        return item

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=service))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            original = dispatcher.data_store.read("s", "sort")
            assert original is not None
            original_path = dispatcher.data_store.task_path(original)
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "sandbox": "e2b",
                "max_concurrent_rollouts": 1,
                "start_id": "stable-tasks",
            }
            accepted = await client.post(route, headers=AUTH, json=body)
            assert accepted.status == 202, await accepted.text()
            evaluation = await accepted.json()
            assert "task_digests" not in evaluation["request"]
            detail = await client.get(f"{route}/{evaluation['evaluation_id']}", headers=AUTH)
            assert detail.status == 200
            # The detail read gives the pinned digests; the start answer and the list leave them out.
            pinned = [dispatcher.data_store.read("s", "add").digest, original.digest]
            assert (await detail.json())["request"]["task_digests"] == pinned
            listing = await client.get(route, headers=AUTH)
            assert listing.status == 200
            [listed] = (await listing.json())["evaluations"]
            assert "task_digests" not in listed["request"]

            replacement = write_harbor_task(task_for("sort", "record-2", 9000), tmp_path / "changed")
            changed = dispatcher.data_store.replace_task("s", "sort", replacement)
            assert changed.digest != original.digest
            replay = await client.post(route, headers=AUTH, json=body)
            assert replay.status == 202 and (await replay.json())["evaluation_id"] == evaluation["evaluation_id"]

            assert dispatcher.data_store.delete("s", "sort")
            assert dispatcher.data_store.deleted_items.purge("s", "sort")
            first_template = await take(TASK_TEMPLATE_KIND, "add")
            queue.finish(EVALUATIONS_QUEUE, first_template.id, "w", {})
            versions = await client.get(f"{route}/{evaluation['evaluation_id']}", headers=AUTH)
            assert versions.status == 200
            saved = (await versions.json())["request"]
            assert saved["task_names"] == ["add", "sort"]
            assert saved["task_digests"] == pinned
            first = await take(EVALUATION_ROLLOUT_KIND, "add")
            queue.finish(EVALUATIONS_QUEUE, first.id, "w", {"score": 1.0})

            template = await take(TASK_TEMPLATE_KIND, "sort")
            assert endpoints.task_version(rollout_of(template))[0] == original_path
            queue.finish(EVALUATIONS_QUEUE, template.id, "w", {})
            deferred = await take(EVALUATION_ROLLOUT_KIND, "sort")
            assert endpoints.task_version(rollout_of(deferred))[0] == original_path

    asyncio.run(run())


def test_a_retry_runs_the_rollouts_without_a_score_again_and_ends_the_evaluation_again(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409, "no rollout ended yet"

            # While the evaluation runs, a rollout that failed goes back to the queue, and the others stay.
            first_item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first_item.id, "w", "the provider answered 503", retryable=False)
            during = await client.post(f"{route}/retry", headers=AUTH)
            assert during.status == 202 and (await during.json())["state"] in ("queued", "running")
            states = [(item.state, item.attempt_count) for item in queue.items(EVALUATIONS_QUEUE, scenario="s")]
            assert states == [("queued", 1), ("queued", 0), ("queued", 0), ("queued", 0)]

            # One rollout scores, one fails in its sandbox, one finishes with no score, and one scores.
            for end in (1.0, "the sandbox stopped", None, 0.0):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                if isinstance(end, str):
                    queue.fail(EVALUATIONS_QUEUE, item.id, "w", end, retryable=False)
                else:
                    queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(end).to_json()})
            first = await finished(client, accepted["evaluation_id"])
            assert (first["state"], first["mean_score"]) == ("finished", 0.5)

            retried = await client.post(f"{route}/retry", headers=AUTH)
            assert retried.status == 202, await retried.text()
            answer = await retried.json()
            assert (answer["state"], answer["policy_evaluation"], answer["finished_at"]) == ("running", None, None)
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"]) for row in listed] == [
                ("finished", 2),
                ("queued", 1),
                ("queued", 1),
                ("finished", 1),
            ]
            assert listed[0]["score"] == RolloutScore(1.0).to_json(), "a scored rollout keeps its score"

            # The two rollouts run their second attempt, and the evaluation ends with every score.
            for value in (1.0, 1.0):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                assert item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            second = await finished(client, accepted["evaluation_id"])
            assert (second["state"], second["mean_score"]) == ("finished", 0.75)
            assert second["finished_at"] >= first["finished_at"]

            # Every rollout has a score now. An unknown evaluation is 404.
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409
            assert (await client.post("/reef/scenarios/s/evaluations/unknown/retry", headers=AUTH)).status == 404

    asyncio.run(run())


def test_a_retry_with_timed_out_runs_the_timed_out_rollouts_again_and_replaces_their_scores(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"

            # The first rollout scores 0 after its agent ran out of time, and the second scores 1.
            for exception, value in (("AgentTimeoutError", 0.0), (None, 1.0)):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                result = {"score": RolloutScore(value).to_json(), "trial_exception": exception, "truncated_calls": 0}
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", result)
            first = await finished(client, accepted["evaluation_id"])
            assert (first["mean_score"], first["progress"]["timed_out"]) == (0.5, 1)

            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409, "a timed-out rollout scored"
            bad = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": "yes"})
            assert bad.status == 400

            retried = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": True})
            assert retried.status == 202, await retried.text()
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"]) for row in listed] == [("queued", 1), ("finished", 1)]

            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert item.attempt_count == 2
            result = {"score": RolloutScore(1.0).to_json(), "trial_exception": None, "truncated_calls": 0}
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", result)
            second = await finished(client, accepted["evaluation_id"])
            assert (second["mean_score"], second["progress"]["timed_out"]) == (1.0, 0)
            no_more = await client.post(f"{route}/retry", headers=AUTH, json={"timed_out": True})
            assert no_more.status == 409

    asyncio.run(run())


def test_retry_expected_attempts_keeps_peers_and_does_not_repeat_later_failures(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = await (
                await client.post(
                    "/reef/scenarios/s/evaluations",
                    headers=AUTH,
                    json={"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2},
                )
            ).json()
            evaluation_id = accepted["evaluation_id"]
            failed = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, failed.id, "w", "provider unavailable", retryable=False)
            expected = {failed.id: failed.attempt_count}
            retried = evaluations.retry("s", evaluation_id, expected_attempts=expected)
            assert retried.evaluation_id == evaluation_id
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            attempt = queue.take(EVALUATIONS_QUEUE, "replacement", [EVALUATION_ROLLOUT_KIND])
            assert attempt.id == failed.id
            queue.fail(EVALUATIONS_QUEUE, attempt.id, "replacement", "failed again", retryable=False)
            queue.fail(EVALUATIONS_QUEUE, peer.id, "peer", "a later failure", retryable=False)
            before = queue.items(EVALUATIONS_QUEUE, scenario="s")
            evaluations.retry("s", evaluation_id, expected_attempts=expected)
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before
            with pytest.raises(ValueError):
                evaluations.retry("s", evaluation_id, expected_attempts={"other-evaluation:0:0": 1})
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before

    asyncio.run(run())


def test_retry_refuses_a_pruned_attempt_before_changing_a_running_evaluation(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    queue = dispatcher.queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            # The test deletes the failed first rollout of a running evaluation. A settle after the delete fails the
            # evaluation for lost rollouts. Only the test settles, so the evaluation still runs when the retry reads it.
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            # The limit has not added the second rollout yet. Its selection is a bad one, not a conflict.
            never_added = rollout_item_id(evaluation_id, 1, 0)
            assert queue.read(EVALUATIONS_QUEUE, never_added) is None
            with pytest.raises(ValueError) as refusal:
                evaluations.retry("s", evaluation_id, expected_attempts={never_added: 1})
            assert not isinstance(refusal.value, EvaluationStateConflictError)
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
            expected = {first.id: first.attempt_count}
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            evaluations.results.settle("s", evaluation_id)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            before = evaluation_reads.get("s", evaluation_id)
            assert before.state == "running"
            with pytest.raises(RetrySelectionConflictError):
                evaluations.retry("s", evaluation_id, {"max_concurrent_rollouts": 2}, expected_attempts=expected)
            # Bad selections stay plain value errors: an ID out of the evaluation's range, a count above the stored
            # count, and a count of 0 for a rollout that the queue does not hold.
            for selection in (
                {rollout_item_id(evaluation_id, 0, 1): 1},
                {peer.id: peer.attempt_count + 1},
                {first.id: 0},
            ):
                with pytest.raises(ValueError) as refusal:
                    evaluations.retry("s", evaluation_id, expected_attempts=selection)
                assert not isinstance(refusal.value, EvaluationStateConflictError)
            assert evaluation_reads.get("s", evaluation_id) == before
            assert queue.read(EVALUATIONS_QUEUE, first.id) is None
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            # A scored attempt is not a failed one.
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": 1.0})
            with pytest.raises(ValueError) as refusal:
                evaluations.retry("s", evaluation_id, expected_attempts={peer.id: peer.attempt_count})
            assert not isinstance(refusal.value, EvaluationStateConflictError)

    asyncio.run(run())


def test_a_running_evaluation_fails_and_runs_no_rollout_again_when_the_queue_lost_one(tmp_path: Path) -> None:
    # A lost scored rollout: see test_retry_after_a_failure_stop_leaves_unstarted_rollouts_for_resume.
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    queue = dispatcher.queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            evaluations.results.settle("s", evaluation_id)
            # The queue loses the first rollout while its evaluation runs, as an older retention did (issue #1888).
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": RolloutScore(1.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            assert queue.take(EVALUATIONS_QUEUE, "again", [EVALUATION_ROLLOUT_KIND]) is None
            assert queue.read(EVALUATIONS_QUEUE, first.id) is None
            ended = evaluation_reads.get("s", evaluation_id)
            assert (ended.state, ended.error, ended.stop_reason) == ("failed", ROLLOUTS_LOST_ERROR, "rollouts_lost")

    asyncio.run(run())


def test_a_rollout_that_the_queue_loss_ended_has_no_cause_of_its_earlier_attempt(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    queue = dispatcher.queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "the sandbox stopped", retryable=False)
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            # The provider fails the attempt of the peer, and the queue lets the peer run again.
            record = {"attempt": 1, "cause": "provider_unavailable"}
            again = queue.fail(
                EVALUATIONS_QUEUE,
                peer.id,
                "peer",
                "the provider failed",
                retryable=True,
                metadata={FAILURE_CAUSE_METADATA: record},
            )
            assert (again.state, again.attempt_count) == ("queued", 1)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            evaluations.results.settle("s", evaluation_id)
            # Control ended the peer because the queue lost the first rollout, not the provider.
            rows = evaluation_reads.rollouts_json("s", evaluation_id, calls=False)
            [row] = [row for row in rows or [] if row["state"] == "failed"]
            assert (row["error"], row["cause"]) == (ROLLOUTS_LOST_ERROR, "harness_error")
            with dispatcher.locked_scenario("s") as current:
                progress = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id]
            assert progress is not None and progress["failed_by_cause"] == {"harness_error": 1}

    asyncio.run(run())


def test_retention_keeps_the_items_of_an_evaluation_until_the_retention_after_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    queue = dispatcher.queue
    sweeper = dispatcher.sweeper
    sweeper.retention_seconds = 100.0

    def sweep_at(now: float) -> set[str]:
        monkeypatch.setattr(work_retention, "time", SimpleNamespace(time=lambda: now))
        sweeper.sweep()
        return {item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s")}

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            accepted = evaluations.start(
                "s", {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            )
            evaluation_id = accepted.evaluation_id
            first = queue.take(EVALUATIONS_QUEUE, "first", [EVALUATION_ROLLOUT_KIND])
            queue.fail(EVALUATIONS_QUEUE, first.id, "first", "provider unavailable", retryable=False)
            evaluations.results.settle("s", evaluation_id)
            peer = queue.take(EVALUATIONS_QUEUE, "peer", [EVALUATION_ROLLOUT_KIND])
            # The first rollout ended long before the retention, but its evaluation runs.
            assert sweep_at(time.time() + 1000) == {first.id, peer.id}
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": RolloutScore(1.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            ended = evaluation_reads.get("s", evaluation_id)
            assert ended.state == "finished"
            assert sweep_at(ended.finished_at + 50) == {first.id, peer.id}
            assert sweep_at(ended.finished_at + 150) == set()

    asyncio.run(run())


def test_a_rollout_refused_for_capacity_lets_a_ready_sibling_run_and_runs_after_its_wait(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="refused")
    worker.first_deferral_seconds = 1.0

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "large", "small")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            large = await taken(queue, "refused")
            worker.defer(large, "waiting for sandbox capacity: no node has 12 vCPUs free")
            # The refused rollout holds no place of the limit, so the ready sibling runs during its wait.
            evaluations.results.settle("s", evaluation_id)
            small = await taken(queue, "sibling")
            assert small.id == rollout_item_id(evaluation_id, 1, 0)
            assert queue.take(EVALUATIONS_QUEUE, "competing", [EVALUATION_ROLLOUT_KIND]) is None
            queue.finish(EVALUATIONS_QUEUE, small.id, "sibling", {"score": RolloutScore(0.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            assert queue.take(EVALUATIONS_QUEUE, "early", [EVALUATION_ROLLOUT_KIND]) is None
            # No rollout changes when the wait ends: the results thread settles at that time by itself.
            again = await taken(queue, "placed")
            assert again.available_at >= large.started_at + worker.first_deferral_seconds
            assert (again.id, again.attempt_count, again.stopped_attempt_count) == (large.id, 2, 1)
            assert again.deferred_attempt_count == 1, "the wait keeps its deferral count"
            queue.finish(EVALUATIONS_QUEUE, again.id, "placed", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["mean_score"]) == ("finished", 0.5)

    asyncio.run(run())


def test_a_cancel_that_races_a_park_ends_the_parked_rollout_as_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="refused")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            held = await taken(queue, "refused")
            cancel_items = queue.cancel_items

            def parked_first(*args, **kwargs):
                # The worker parks the rollout after the cancel read the rollouts, and before it ends them.
                worker.defer(held, "waiting for sandbox capacity: full")
                return cancel_items(*args, **kwargs)

            monkeypatch.setattr(queue, "cancel_items", parked_first)
            evaluations.cancel("s", evaluation_id)
            monkeypatch.undo()
            parked = queue.read(EVALUATIONS_QUEUE, held.id)
            assert parked.final and parked.metadata[RETRY_WAIT_METADATA] is False
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            cancelled = await (await client.get(route, headers=AUTH)).json()
            assert (cancelled["state"], cancelled["progress"]["cancelled"]) == ("failed", 1)
            resumed = await client.post(f"{route}/resume", headers=AUTH)
            assert resumed.status == 202, await resumed.text()

    asyncio.run(run())


def test_a_resume_gives_parked_rollouts_a_fresh_deferral_count_also_when_they_wait_for_the_limit(
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="refused")

    async def taken_after_a_settle() -> WorkItem:
        for _ in range(200):
            item = queue.take(EVALUATIONS_QUEUE, "refused", [EVALUATION_ROLLOUT_KIND])
            if item is not None:
                return item
            evaluations.results.settle("s", evaluation_id)
            await asyncio.sleep(0.05)
        raise AssertionError("no rollout entered the queue")

    async def run() -> None:
        nonlocal evaluation_id
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # Both rollouts find no capacity and wait, then a cancel ends them.
            for _ in range(2):
                worker.defer(await taken_after_a_settle(), "waiting for sandbox capacity: full")
            evaluations.cancel("s", evaluation_id)
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            # The limit queues one at once; the other waits for it, and both start their waits from the first.
            first = await taken_after_a_settle()
            assert first.deferred_attempt_count == 0
            queue.finish(EVALUATIONS_QUEUE, first.id, "refused", {"score": RolloutScore(1.0).to_json()})
            second = await taken_after_a_settle()
            assert second.id != first.id and second.deferred_attempt_count == 0

    evaluation_id = ""
    asyncio.run(run())


def test_a_retry_after_a_cancel_that_found_a_parked_rollout_ends_as_cancelled(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="w")

    async def taken_after_a_settle(evaluation_id: str) -> WorkItem:
        for _ in range(200):
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            if item is not None:
                return item
            evaluations.results.settle("s", evaluation_id)
            await asyncio.sleep(0.05)
        raise AssertionError("no rollout entered the queue")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # The first rollout fails; the second finds no capacity and waits. Then a client cancels.
            first = await taken_after_a_settle(evaluation_id)
            queue.fail(EVALUATIONS_QUEUE, first.id, "w", "boom", retryable=False)
            second = await taken_after_a_settle(evaluation_id)
            worker.defer(second, "waiting for sandbox capacity: full")
            cancelled = evaluations.cancel("s", evaluation_id)
            assert (cancelled.error, cancelled.stop_reason) == (CANCELLED_ERROR, "cancelled")
            parked = queue.read(EVALUATIONS_QUEUE, second.id)
            assert (parked.error, parked.metadata[RETRY_WAIT_METADATA]) == (CANCELLED_ERROR, False)
            # A retry runs the failed rollout; the evaluation ends again as the cancel ended it.
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            again = await taken_after_a_settle(evaluation_id)
            assert again.id == first.id
            queue.finish(EVALUATIONS_QUEUE, again.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["error"]) == ("failed", CANCELLED_ERROR)

    asyncio.run(run())


def test_a_cancel_and_a_resume_right_after_a_park_leave_the_resumed_rollout_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.candidates), worker_id="refused")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            held = await taken(queue, "refused")
            give_back = queue.give_back

            def cancelled_and_resumed(*args, **kwargs):
                # A client cancels and resumes the evaluation just after the worker gave the rollout back.
                given = give_back(*args, **kwargs)
                evaluations.cancel("s", evaluation_id)
                evaluations.resume("s", evaluation_id)
                return given

            monkeypatch.setattr(queue, "give_back", cancelled_and_resumed)
            worker.defer(held, "waiting for sandbox capacity: full")
            monkeypatch.undo()
            # The resume queued the rollout again; the worker's park did not end it afterwards.
            resumed = queue.read(EVALUATIONS_QUEUE, held.id)
            assert resumed.state == "queued" and not resumed.metadata.get(RETRY_WAIT_METADATA)
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await (await client.get(route, headers=AUTH)).json())["state"] == "running"

    asyncio.run(run())


def test_rollouts_refused_for_capacity_never_exceed_the_limit_with_concurrent_workers(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
    endpoints = LocalCandidateEndpoints(dispatcher.candidates)
    task_names = ("a", "b", "c", "d")
    done = threading.Event()
    most_active: list[int] = []
    failures: list[BaseException] = []

    def active_rollouts() -> int:
        rollouts = queue.items(EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND, payload=False)
        return sum(not item.final for item in rollouts)

    def work(worker_id: str) -> None:
        worker = EvaluationRolloutWorker(queue, endpoints, worker_id=worker_id)
        worker.first_deferral_seconds = 0.2
        try:
            while not done.is_set():
                item = queue.take(EVALUATIONS_QUEUE, worker_id, [EVALUATION_ROLLOUT_KIND])
                if item is None:
                    time.sleep(0.01)
                    continue
                most_active.append(active_rollouts())
                # Each of the first two tasks finds no capacity at its first two attempts.
                if item_position(item.id)[1] < 2 and item.deferred_attempt_count < 2:
                    worker.defer(item, "waiting for sandbox capacity: full")
                else:
                    queue.finish(EVALUATIONS_QUEUE, item.id, worker_id, {"score": RolloutScore(1.0).to_json()})
        except BaseException as error:
            failures.append(error)

    def settle(evaluation_id: str) -> None:
        try:
            while not done.is_set():
                evaluations.results.settle("s", evaluation_id)
                most_active.append(active_rollouts())
        except BaseException as error:
            failures.append(error)

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, *task_names)
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            threads = [threading.Thread(target=work, args=(name,)) for name in ("w1", "w2")]
            threads.append(threading.Thread(target=settle, args=(evaluation_id,)))
            for thread in threads:
                thread.start()
            try:
                ended = await finished(client, evaluation_id)
            finally:
                done.set()
                for thread in threads:
                    thread.join()
            assert not failures
            assert (ended["state"], ended["mean_score"]) == ("finished", 1.0)
            assert max(most_active) <= 1

    asyncio.run(run())


@pytest.mark.parametrize(
    ("initial_pin", "initial_prepared", "next_pin", "next_prepared"),
    [
        (False, False, True, True),
        (True, True, False, False),
    ],
    ids=["unpinned-to-pinned", "pinned-to-unpinned"],
)
def test_an_in_flight_evaluation_preserves_its_recorded_task_mode_across_rolling_deploy(
    tmp_path: Path, initial_pin: bool, initial_prepared: bool, next_pin: bool, next_prepared: bool
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    old_control = ArtifactEvaluations(
        dispatcher, pin_task_files=initial_pin, requires_prepared_templates=initial_prepared
    )
    new_control = ArtifactEvaluations(dispatcher, pin_task_files=next_pin, requires_prepared_templates=next_prepared)

    def scored(item_id: str) -> None:
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item_id
        queue.finish(EVALUATIONS_QUEUE, item_id, "w", {"score": RolloutScore(1.0).to_json()})

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=old_control))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            # The old deployment stops: only new_control settles the evaluation from here on.
            old_control.results.close()

            first_item = queue.items(EVALUATIONS_QUEUE, scenario="s")[0]
            first_rollout = rollout_of(first_item)
            assert (first_rollout.task_digest is not None) is initial_pin
            scored(first_item.id)

            # After rolling deploy switches task-mode settings, new_control settles the next rollout using the
            # evaluation's recorded task mode rather than the new deployment's default.
            new_control.results.settle("s", evaluation_id)
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 2
            second_rollout = rollout_of(items[1])
            assert (second_rollout.task_digest is not None) is initial_pin
            assert second_rollout.requires_prepared_templates is first_rollout.requires_prepared_templates

            scored(items[1].id)
            new_control.results.settle("s", evaluation_id)
            stored = EvaluationReads(dispatcher, new_control.results).get("s", evaluation_id)
            assert stored is not None and stored.state == "finished" and stored.mean_score == 1.0

    asyncio.run(run())


@pytest.mark.parametrize("fixed_selection", [False, True])
def test_a_retry_keeps_max_concurrent_rollouts_and_queues_the_others_as_rollouts_end(
    tmp_path: Path, fixed_selection: bool
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def taken_under_the_limit() -> WorkItem:
        item = await taken(queue)
        assert sum(not other.final for other in queue.items(EVALUATIONS_QUEUE, scenario="s")) <= 2
        return item

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 2,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            for _ in range(4):
                item = await taken_under_the_limit()
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "agent setup timed out", retryable=False)
            assert (await finished(client, accepted["evaluation_id"]))["progress"]["failed"] == 4

            # Two rollouts go back to the queue; the other two wait, and no rollout counts as ended.
            if fixed_selection:
                expected = {item.id: item.attempt_count for item in queue.items(EVALUATIONS_QUEUE, scenario="s")}
                evaluations = ArtifactEvaluations(dispatcher)
                evaluations.retry("s", accepted["evaluation_id"], expected_attempts=expected)
                before = queue.items(EVALUATIONS_QUEUE, scenario="s")
                evaluations.retry("s", accepted["evaluation_id"], expected_attempts=expected)
                assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before
            else:
                assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            listed = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert [(row["state"], row["attempt_count"], row["error"]) for row in listed] == [
                ("queued", 1, "agent setup timed out"),
                ("queued", 1, "agent setup timed out"),
                ("waiting", 1, None),
                ("waiting", 1, None),
            ]
            progress = (await (await client.get(route, headers=AUTH)).json())["progress"]
            assert (progress["ended"], progress["failed"], progress["cancelled"]) == (0, 0, 0)

            # Each rollout that ends lets one that waits go back to the queue, and the evaluation ends with all four.
            for value in (1.0, 0.0, 1.0, 1.0):
                item = await taken_under_the_limit()
                assert item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.75)
            assert not any(
                item.metadata.get("waits_for_retry") for item in queue.items(EVALUATIONS_QUEUE, scenario="s")
            )

    asyncio.run(run())


def test_the_calls_of_an_ended_rollout_are_complete_when_the_store_keeps_its_counted_calls(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"

            def keep_call(index: int) -> None:
                summary = EvaluationCallSummary(0, 0, 1, index, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0)
                call = EvaluationCall(summary, {"messages": []}, {"choices": []})
                dispatcher.candidates.add_evaluation_call("s", evaluation_id, artifact_id, call)

            async def count() -> int:
                rows = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
                return rows[0]["calls"]["count"]

            item = await taken(queue)
            # The worker counted two agent calls and ended the attempt; the store keeps one of them so far.
            queue.write_metadata(EVALUATIONS_QUEUE, item.id, AGENT_CALLS_METADATA, {"1": 2})
            keep_call(0)
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = queue.read(EVALUATIONS_QUEUE, item.id)
            assert await count() == 1
            assert not evaluation_reads.rollout_calls_kept("s", evaluation_id, ended, ended.ended_at)
            assert evaluation_reads.rollout_calls_kept(
                "s", evaluation_id, ended, ended.ended_at + CALLS_SETTLE_SECONDS
            )
            keep_call(1)
            assert await count() == 2, "the totals that missed a call are read again"
            assert evaluation_reads.rollout_calls_kept("s", evaluation_id, ended, ended.ended_at)
            # An older Reef kept the calls without their totals: the read adds up the calls and repairs the totals.
            data = dispatcher.data_store
            owner = dispatcher.scenario_owner("s")
            data.call_totals.write(owner, "s", evaluation_id, (0, 0), {})
            assert await count() == 2
            assert data.call_totals.read(owner, "s", evaluation_id, None)[(0, 0)][(1, "agent")].count == 2

    asyncio.run(run())


def test_a_retry_runs_the_failed_rollouts_and_a_resume_runs_the_cancelled_and_unstarted_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reads of every rollout take the calls of the evaluation in one pass, as for a large evaluation.
    monkeypatch.setattr("reef.control.operations.evaluation_reads.SINGLE_ROLLOUT_READS", 0)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            # The first rollout fails in its sandbox, the cancel stops the second in its run, and two never start.
            first = await taken(queue)

            def keep_call(attempt: int) -> None:
                summary = EvaluationCallSummary(
                    0, 0, attempt, 0, "/v1/chat/completions", 200, 5.0, 0.1, 3, 1, "stop", 0
                )
                call = EvaluationCall(summary, {"messages": []}, {"choices": []})
                dispatcher.candidates.add_evaluation_call("s", accepted["evaluation_id"], artifact_id, call)

            async def first_calls(query: str = "") -> tuple[int, int | None]:
                rows = (await (await client.get(f"{route}/rollouts{query}", headers=AUTH)).json())["rollouts"]
                latest = rows[0]["latest_calls"]
                return rows[0]["calls"]["count"], None if latest is None else latest["count"]

            keep_call(1)
            queue.fail(EVALUATIONS_QUEUE, first.id, "w", "the sandbox stopped", retryable=False)
            assert await first_calls() == (1, 1)
            second = await taken(queue)
            queue.start(EVALUATIONS_QUEUE, second.id, "w")
            assert (await (await client.post(f"{route}/cancel", headers=AUTH)).json())["state"] == "failed"

            page = await (await client.get(f"{route}/rollouts?limit=4&state=failed&calls=false", headers=AUTH)).json()
            assert page["total"] == 1
            assert [(row["task"], row["repeat"]) for row in page["rollouts"]] == [("add", 0)]

            # A retry runs the failed rollout only: the cancelled rollout stays, and no other rollout starts.
            assert (await (await client.post(f"{route}/retry", headers=AUTH)).json())["state"] == "running"
            item = await taken(queue)
            assert (item.id, item.attempt_count) == (first.id, 2)
            assert await first_calls("?limit=1") == (1, None)
            keep_call(2)
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            # The totals of the rollout's first end do not hide the call of its second attempt.
            assert await first_calls() == (2, 1)
            assert await first_calls("?limit=1") == (2, 1)
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["error"]) == ("failed", CANCELLED_ERROR)
            progress = answer["progress"]
            assert (progress["ended"], progress["scored"], progress["cancelled"]) == (1, 1, 1)
            assert len(queue.items(EVALUATIONS_QUEUE, scenario="s")) == 2
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 409, "no rollout failed"

            # A resume runs the cancelled rollout again and starts the two others, one at a time. It reads no
            # payload of all the rollouts.
            reads = PayloadReads(queue)
            assert (await (await client.post(f"{route}/resume", headers=AUTH)).json())["state"] == "running"
            assert reads.flags and not any(reads.flags)
            for value in (0.0, 1.0, 0.0):
                item = await taken(queue)
                assert sum(not other.final for other in queue.items(EVALUATIONS_QUEUE, scenario="s")) == 1
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"], answer["error"]) == ("finished", 0.5, None)
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 409
            assert (await client.post("/reef/scenarios/s/evaluations/unknown/resume", headers=AUTH)).status == 404

    asyncio.run(run())


@pytest.mark.parametrize("limit", [3, None])
def test_a_resume_can_change_max_concurrent_rollouts(tmp_path: Path, limit: int | None) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    def not_final() -> list[WorkItem]:
        return [item for item in queue.items(EVALUATIONS_QUEUE, scenario="s") if not item.final]

    async def queued_rollouts(count: int) -> list[WorkItem]:
        # A rollout enters the queue when the results thread settles the evaluation after a rollout ended.
        for _ in range(200):
            if len(not_final()) == count:
                return not_final()
            await asyncio.sleep(0.05)
        raise AssertionError(f"the queue did not hold {count} rollouts that are not final")

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 2,
                "max_concurrent_rollouts": 1,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            await queued_rollouts(1)
            first = await taken(queue)
            queue.start(EVALUATIONS_QUEUE, first.id, "w")
            assert (await (await client.post(f"{route}/cancel", headers=AUTH)).json())["state"] == "failed"

            # A refused body changes nothing.
            for refused in (
                {"max_concurrent_rollouts": 0},
                {"max_concurrent_rollouts": True},
                {"rollouts_per_task": 1},
            ):
                assert (await client.post(f"{route}/resume", headers=AUTH, json=refused)).status == 400
            answer = await (await client.get(route, headers=AUTH)).json()
            assert (answer["state"], answer["request"]["max_concurrent_rollouts"]) == ("failed", 1)

            # The cancelled rollout and the three that never started run at the new limit.
            resumed = await client.post(f"{route}/resume", headers=AUTH, json={"max_concurrent_rollouts": limit})
            assert resumed.status == 202, await resumed.text()
            assert (await resumed.json())["request"]["max_concurrent_rollouts"] == limit
            running = 4 if limit is None else limit
            await queued_rollouts(running)
            for value in (1.0, 0.0, 1.0, 1.0):
                item = await taken(queue)
                assert len(not_final()) <= running
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.75)
            assert answer["request"]["max_concurrent_rollouts"] == limit

    asyncio.run(run())


def test_a_retry_of_an_evaluation_that_too_many_failures_stopped_runs_on(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    queue_retry = queue.retry
    slow = iter([0.5])

    def retry_with_a_pause(queue_name: str, item_id: str) -> WorkItem | None:
        # The pause after the first rollout lets the results thread settle while the other rollouts are still failed.
        item = queue_retry(queue_name, item_id)
        time.sleep(next(slow, 0.0))
        return item

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                # Exactly ``FAILURE_CHECK_ROLLOUTS`` rollouts: the stop comes after the last one ends, so it cancels none
                # that the loop below has not failed yet.
                "rollouts_per_task": FAILURE_CHECK_ROLLOUTS // 2,
                "max_failed_fraction": 0.5,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            for _ in range(FAILURE_CHECK_ROLLOUTS):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "the sandbox refused the task", retryable=False)
            assert (await finished(client, accepted["evaluation_id"]))["state"] == "failed"

            monkeypatch.setattr(queue, "retry", retry_with_a_pause)
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            await asyncio.sleep(0.5)
            answer = await (await client.get(route, headers=AUTH)).json()
            assert (answer["state"], answer["error"]) == ("running", None)
            states = {item.state for item in queue.items(EVALUATIONS_QUEUE, scenario="s")}
            assert states == {"queued"}

    asyncio.run(run())


def test_after_a_failure_stop_a_retry_runs_the_failed_rollouts_and_a_resume_the_stopped_ones(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    def ended_all(error: str | None) -> None:
        for _ in range(len(queue.items(EVALUATIONS_QUEUE, scenario="s"))):
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            if item is None:
                return
            if error is None:
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            else:
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", error, retryable=False)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 6,
                "max_failed_fraction": 0.5,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
            # Ten of the twelve rollouts fail, and the failure check stops the other two.
            for item in queue.items(EVALUATIONS_QUEUE, scenario="s")[:10]:
                queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "the sandbox refused the task", retryable=False)
            stopped = (await finished(client, accepted["evaluation_id"]))["progress"]
            assert (stopped["failed"], stopped["cancelled"]) == (10, 2)

            # The retried rollouts score; the two stopped rollouts do not count as failed, and do not run.
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            ended_all(None)
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "failed"
            assert answer["error"] == "too many rollouts failed: the stop ended 2 rollouts, which wait for a resume"
            with dispatcher.locked_scenario("s") as current:
                assert current.store.evaluations.read(accepted["evaluation_id"]).stop_reason == "failure_stop"
            assert (answer["progress"]["scored"], answer["progress"]["cancelled"]) == (10, 2)

            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            ended_all(None)
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 1.0)

    asyncio.run(run())


@pytest.mark.parametrize("expire_completed", [False, True])
def test_retry_after_a_failure_stop_leaves_unstarted_rollouts_for_resume(
    tmp_path: Path, expire_completed: bool
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 6,
                "max_failed_fraction": 0.5,
                "max_concurrent_rollouts": 1,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            failed_ids = set()
            completed = await taken(queue)
            queue.finish(EVALUATIONS_QUEUE, completed.id, "w", {"score": RolloutScore(1.0).to_json()})
            cutoff = time.time()
            for _ in range(FAILURE_CHECK_ROLLOUTS - 1):
                item = await taken(queue)
                failed_ids.add(item.id)
                queue.fail(EVALUATIONS_QUEUE, item.id, "w", "the sandbox refused the task", retryable=False)
            stopped = await finished(client, evaluation_id)
            assert (stopped["progress"]["failed"], stopped["progress"]["cancelled"]) == (9, 0)

            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            if expire_completed:
                # The queue lost the scored rollout of the running evaluation: the next settle fails the evaluation,
                # and no rollout runs on (issue #1888).
                queue.maintenance.delete_final(finished_before=cutoff)
                item = await taken(queue)
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
                lost = await finished(client, evaluation_id)
                assert (lost["state"], lost["error"]) == ("failed", ROLLOUTS_LOST_ERROR)
                assert all(item.final for item in queue.items(EVALUATIONS_QUEUE, scenario="s"))
                assert (await client.post(f"{route}/resume", headers=AUTH)).status == 409
                return
            retained = failed_ids | {completed.id}
            for _ in range(FAILURE_CHECK_ROLLOUTS - 1):
                item = await taken(queue)
                assert item.id in failed_ids and item.attempt_count == 2
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})

            for _ in range(200):
                settled = await (await client.get(route, headers=AUTH)).json()
                assert {item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s")} == retained
                if settled["state"] == "failed":
                    break
                await asyncio.sleep(0.05)
            assert settled["state"] == "failed"
            assert settled["error"] == "too many rollouts failed: 2 unstarted rollouts wait for a resume"
            assert (settled["progress"]["scored"], settled["progress"]["cancelled"]) == (len(retained), 0)
            assert (settled["progress"]["total"], settled["progress"]["ended"]) == (12, len(retained))

            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            for _ in range(2):
                item = await taken(queue)
                assert item.id not in failed_ids and item.attempt_count == 1
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            complete = await finished(client, evaluation_id)
            assert (complete["state"], complete["mean_score"]) == ("finished", 1.0)

    asyncio.run(run())


@pytest.mark.integration
def test_max_failed_fraction_stops_an_evaluation_when_402_refusals_are_followed_by_auxiliary_calls(
    tmp_path: Path,
) -> None:
    class RefusingToolsHandler(ArtifactHandler):
        """An ``ArtifactHandler`` that refuses tool-bearing chat calls with HTTP 402 and answers tool-less calls.

        Values: inherits ``artifact_ids: list[str]`` and ``models: list[str]`` from ``ArtifactHandler`` (both initially
        empty). Invariant: only answered (tool-less) calls are recorded in ``artifact_ids`` and ``models``; refused
        calls raise before ``super().inference`` runs.

        Purpose: used by this circuit-breaker test to model a provider that rejects main-loop calls with payment
        refusals while answering auxiliary title calls. ``inference(artifact, path, payload)`` raises
        ``UpstreamStatusError(..., status=402, limit=UpstreamLimit.PAYMENT)`` iff ``bool(payload.get("tools"))`` is
        True, and otherwise delegates to ``ArtifactHandler.inference`` to record the call and return a 200 reply.
        """

        async def inference(self, artifact: Artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
            if payload.get("tools"):
                raise UpstreamStatusError("insufficient credits", status=402, limit=UpstreamLimit.PAYMENT)
            return await super().inference(artifact, path, payload)

    class RefusedThenTitleLab(TaskLab):
        """A test ``TaskLab`` that sends a refused tool-bearing call followed by a tool-less call and exits cleanly.

        Values: ``runs`` is a non-negative int (initially 0) counting how many times ``run`` was invoked.

        Purpose: used by this circuit-breaker test to reproduce a harness (such as OpenCode) whose main-loop call hits
        HTTP 402 and whose trailing title call returns 200 before the trial finishes without an error. ``run`` requires
        ``agent["kwargs"]["api_base"]`` as a base URL string, increments ``runs``, posts two ``/chat/completions``
        requests (the first with a non-empty ``tools`` list, the second without ``tools``) while suppressing
        ``urllib.error.HTTPError``, and always returns ``RolloutRow(rewards={"reward": 0.0}, error=None)``.
        ``build_environment`` starts no sandbox and returns ``""``.
        """

        def __init__(self) -> None:
            self.runs = 0

        async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
            self.runs += 1
            api_base = agent["kwargs"]["api_base"]
            payloads = [
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "solve"}],
                    "tools": [{"type": "function", "function": {"name": "bash"}}],
                },
                {"model": "m", "messages": [{"role": "user", "content": "title"}]},
            ]
            for payload in payloads:
                request = urllib.request.Request(
                    f"{api_base}/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with contextlib.suppress(urllib.error.HTTPError):
                    await asyncio.to_thread(lambda req=request: urllib.request.urlopen(req, timeout=10).read())
            return RolloutRow(rewards={"reward": 0.0}, error=None)

        async def build_environment(self, task_path, *, overrides) -> str:
            return ""

    runtime = ArtifactRuntime()
    runtime.handler = RefusingToolsHandler()
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
    lab = RefusedThenTitleLab()

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 6,
                "max_concurrent_rollouts": 1,
                "max_failed_fraction": 0.5,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "failed"
            assert answer["error"] == "too many rollouts failed: 10 of 10 ended (100%), over the limit of 50%"
            assert "stop_reason" not in answer, "the reason is not in the HTTP answer"
            with dispatcher.locked_scenario("s") as current:
                assert current.store.evaluations.read(accepted["evaluation_id"]).stop_reason == "failure_stop"
            assert (
                answer["progress"]["total"],
                answer["progress"]["ended"],
                answer["progress"]["scored"],
                answer["progress"]["failed"],
                answer["progress"]["cancelled"],
            ) == (12, 10, 0, 10, 0)
            assert lab.runs == 10

    asyncio.run(run())


class TreeCallingLab(TaskLab):
    """Builds the agent as Harbor does, keeps what it rendered, and calls the model with the rendered binding."""

    def __init__(self, logs: Path) -> None:
        self.logs = logs
        self.rendered: dict[str, str] = {}
        self.overrides: Mapping[str, object] = {}
        self.agent: TreeAgent | None = None

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        import_path = str(agent["import_path"])
        assert import_path == "reef.harness.harbor.agent:TreeAgent"
        kwargs = cast(dict[str, Any], agent["kwargs"])
        self.overrides = overrides
        # Harbor gives the agent the config's env as extra_env.
        self.agent = TreeAgent(self.logs, extra_env=cast(dict[str, str], agent.get("env") or {}), **kwargs)
        files = Path(kwargs["files_dir"])
        self.rendered = {str(path.relative_to(files)): path.read_text() for path in files.rglob("*") if path.is_file()}
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "solve"}]}).encode()
        request = urllib.request.Request(
            f"{kwargs['base_url']}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        return RolloutRow(rewards={"reward": 1.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def harness_tree(root: Path) -> str:
    """The URI of a directory that holds a harness tree for pi, whose skill holds the text of a placeholder."""
    HarnessTree({"skills/check/SKILL.md": "---\nname: check\ndescription: Check.\n---\nCall {model} once.\n"}).write(
        root
    )
    return f"file://{root}/"


def tree_item(dispatcher: Dispatcher, uri: str | None, *, kind: str = "harness", adapter: str | None = "pi") -> str:
    """Store an artifact item of a harness in another scenario of the owner of ``s``, and return its ID."""
    item_id = f"other/artifact:{uuid.uuid4().hex}"
    metadata = {
        "kind": "artifact",
        "origin": {"scenario": "other", "artifact_id": item_id.removeprefix("other/")},
        **({"adapter": adapter} if adapter else {}),
    }
    content = {"source_uri": uri, "kind": kind, "component": "harness"}
    owner = cast(str, dispatcher.scenario_owner("s"))
    DataAccess.of(dispatcher).require_store().create(owner, [NewItem(item_id, content, metadata)])
    return item_id


@pytest.mark.integration
def test_a_model_artifact_is_evaluated_with_a_harness_tree_from_an_artifact_item(tmp_path: Path) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
    lab = TreeCallingLab(tmp_path / "logs")
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.queue,
            LocalCandidateEndpoints(dispatcher.candidates),
            worker_id="trees",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            rule = {
                "activation": {"module": "evaluated", "config": {"min_mean_score": 0.5}},
                "artifact_evaluation": {"harness": {"name": "terminus-2"}},
            }
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=rule)
            assert response.status == 200, await response.text()
            activated: list[str] = []
            evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
            item_id = tree_item(dispatcher, harness_tree(tmp_path / "tree"))
            harness = {
                "item": item_id,
                "env": {"REEF_MAX_OUTPUT_TOKENS": "8192", "TASK_MODE": "fast"},
                "config": {"primary": {"defaultTools": []}},
            }
            body = {"artifact_id": artifact_id, "harness": harness}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert activated == [], "a score with a harness from an item activates nothing"
            # The reads of the rollouts read no payload, which holds the tree, and answer as before.
            route = f"/reef/scenarios/s/evaluations/{answer['evaluation_id']}"
            for query in ("", "?calls=false", "?limit=10", "?limit=10&state=failed", "?limit=10&sort=score"):
                rollouts = await client.get(f"{route}/rollouts{query}", headers=AUTH)
                assert rollouts.status == 200, await rollouts.text()
                rows = (await rollouts.json())["rollouts"]
                assert [(row["task"], row["task_index"], row["repeat"]) for row in rows] == (
                    [] if "failed" in query else [("add", 0, 0)]
                )
            status = await (await client.get(f"{route}?score_levels=true", headers=AUTH)).json()
            assert status["progress"]["score_levels"]["full"] == 1
            [stored_rollout] = evaluations.results.rollouts(answer["evaluation_id"], "s")
            [read_rollout] = evaluations.results.rollouts(answer["evaluation_id"], "s", payload=False)
            assert stored_rollout.payload["tree"] is not None
            assert read_rollout == replace(stored_rollout, payload={})

        assert answer["state"] == "finished", answer
        assert answer["request"]["harness"] == harness
        assert lab.agent is not None and lab.agent.extra_env["TASK_MODE"] == "fast", "the agent's commands get the env"
        assert '"maxTokens": 8192' in lab.rendered["pi-agent/models.json"], "the env sets the binding's reply budget"
        assert json.loads(lab.rendered["plugin/settings.json"]) == {"defaultTools": []}, "the config merges in"
        evaluation = answer["policy_evaluation"]
        assert evaluation["harness"]["base"] == "pi"
        assert evaluation["scores"] == [{"task": "add", "scores": [1.0]}]
        assert runtime.handler.artifact_ids == [artifact_id]
        rendered = "".join(lab.rendered.values())
        assert "Call {model} once." in rendered, "the runner fills no placeholder in the tree's own text"
        assert "http://127.0.0.1:" in rendered, "the rendered binding names the address of the capture proxy"
        assert "127.0.0.1" not in json.dumps(evaluation["harness"]["plugin"]), "the result keeps no endpoint"

    asyncio.run(run())


@pytest.mark.integration
def test_a_harbor_package_requires_a_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse packages on a deployment without releases, even with an adapter."""
    monkeypatch.delenv("REEF_HARBOR_RELEASES", raising=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            store = DataAccess.of(dispatcher).require_store()
            for adapter in ({}, {"adapter": "harbor"}):
                item_id = "upload-source" if not adapter else "upload-conflict"
                source = NewItem(
                    item_id,
                    {"source_uri": (tmp_path / "unopened").as_uri() + "/", "kind": "harness", "component": None},
                    {"kind": "artifact", "harbor_package": {"services": 2}, **adapter},
                )
                store.create("s", [source])
                reference = {"item": item_id}
                for action, request in (
                    ("artifacts", reference),
                    ("evaluations", {"artifact_id": artifact_id, "harness": reference}),
                ):
                    response = await client.post(f"/reef/scenarios/s/{action}", headers=AUTH, json=request)
                    expected = "cannot initialize" if action == "artifacts" else "release catalog"
                    assert response.status == 400 and expected in await response.text()

    asyncio.run(run())


@pytest.mark.integration
def test_an_uploaded_harbor_item_uses_the_existing_agent_rollout(tmp_path: Path) -> None:
    """Keep the item in the request and snapshot its bound config in the rollout, without a tree."""
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    root = tmp_path / "agent"
    root.mkdir()
    profile = root / "agent.json"
    profile.write_text('{"name":"terminus-2","kwargs":{"max_turns":7}}')

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            item = NewItem(
                "upload-agent",
                {"source_uri": root.as_uri() + "/", "kind": "harness", "component": None},
                {"kind": "artifact", "name": "Short run", "adapter": "harbor"},
            )
            DataAccess.of(dispatcher).require_store().create("s", [item])
            route = "/reef/scenarios/s/evaluations"
            body = {"artifact_id": artifact_id, "harness": {"item": "upload-agent"}}
            for extra in ({"env": {"X": "y"}}, {"config": {"primary": {"k": 1}}}):
                refused = await client.post(
                    route, headers=AUTH, json={**body, "harness": {**body["harness"], **extra}}
                )
                assert refused.status == 400 and "overrides" in await refused.text()
            other = root / "other"
            other.touch()
            refused = await client.post(route, headers=AUTH, json=body)
            assert refused.status == 400 and "exactly one" in await refused.text()
            other.unlink()
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            profile.unlink()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["request"]["harness"] == body["harness"]
            assert answer["policy_evaluation"]["harness"]["base"] == "terminus-2"
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.results.rollouts(answer["evaluation_id"], "s")
            assert row.payload.get("tree") is None
            assert row.payload["agent"]["kwargs"]["max_turns"] == 7
            assert row.payload["agent"]["kwargs"]["api_base"] == "{base_url}/v1"

    asyncio.run(run())


@pytest.mark.integration
def test_a_tree_in_a_remote_environment_bridges_its_container_to_the_proxy(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    lab = TreeCallingLab(tmp_path / "logs")

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            item_id = tree_item(dispatcher, harness_tree(tmp_path / "tree"))
            body = {"artifact_id": artifact_id, "harness": {"item": item_id}, "sandbox": "modal"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer

    asyncio.run(run())
    assert lab.overrides["environment"] == {
        "type": "modal",
        "import_path": HARBOR_MODAL_ENVIRONMENT,
        "kwargs": {"sandbox_timeout_secs": 7200},
    }
    assert lab.agent is not None and lab.agent.bridge_port is not None
    assert f"http://127.0.0.1:{lab.agent.bridge_port}" in "".join(lab.rendered.values())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"kind": "model"}, "not an artifact of the kind harness"),
        ({"uri": None}, "only a published artifact"),
        ({"adapter": None}, "names no adapter"),
        ({"adapter": "missing"}, "unknown harness adapter"),
        ({"adapter": "native"}, "cannot run in a task's container"),
        ({"adapter": "claude"}, "cannot call this runtime's API dialect"),
        ({"env": {"REEF_CONTEXT_WINDOW": "big"}}, "REEF_CONTEXT_WINDOW must be a positive number of tokens"),
        ({"env": {"TOKEN": "${REEF_TOKEN}"}}, "text values without ${"),
        ({"env": {"1BAD": "x"}}, "maps variable names"),
        ({"config": {"primary": "x"}}, "maps config target names to JSON objects"),
        ({"config": {"missing": {}}}, "declares no config target 'missing'"),
        ({"config": {"models": {"providers": {"evil": {}}}}}, "the harness config fails validation"),
        ({"config": {"primary": {"defaultTools": ["bash"]}}}, "the harness config fails validation"),
    ],
)
def test_an_artifact_item_that_cannot_run_is_refused_before_any_rollout(
    tmp_path: Path, options: dict[str, Any], reason: str
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            uri = options.pop("uri", harness_tree(tmp_path / "tree"))
            environment = options.pop("environment", "docker")
            extra = {key: options.pop(key) for key in ("env", "config") if key in options}
            body = {
                "artifact_id": artifact_id,
                "harness": {"item": tree_item(dispatcher, uri, **options), **extra},
                "sandbox": environment,
            }
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and reason in await response.text()

    asyncio.run(run())


@pytest.mark.integration
def test_an_item_of_another_owner_and_automatic_settings_are_refused(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            item_id = tree_item(dispatcher, harness_tree(tmp_path / "tree"))

            body = {"artifact_id": artifact_id, "harness": {"item": "another/artifact:1"}}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and "stores no item" in await response.text()

            settings = {"artifact_evaluation": {"harness": {"item": item_id}}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=settings)
            assert response.status == 400 and "not an artifact item" in await response.text()

    asyncio.run(run())


def test_retention_after_read_preserves_legacy_rollout_names_and_scores(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    try:
        dispatcher.get_or_create_scenario("s", allow_implicit_creation=True)
        results = ArtifactEvaluations(dispatcher).results
        queue = dispatcher.queue
        request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
        with dispatcher.locked_scenario("s") as current:
            current.store.evaluations.create(evaluation_id="eval", owner="test", request=request, created_at=0.0)
        for index, name in enumerate(("add", "sort")):
            rollout = EvaluationRollout(
                "s", "eval", "a1", "weights", index, name, 0, PolicyModel("m"), {"name": "terminus-2"}, "docker", {}
            )
            queue.append(rollout_work(rollout))
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, item.id, "w")
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(float(index)).to_json()})
        items = queue.items

        def expire_after_read(*args, **kwargs):
            rows = items(*args, **kwargs)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            return rows

        monkeypatch.setattr(queue, "items", expire_after_read)
        results.settle("s", "eval")
        with dispatcher.locked_scenario("s") as current:
            result = current.store.evaluations.read("eval").result
            assert result.scores.to_json() == [{"task": "add", "scores": [0.0]}, {"task": "sort", "scores": [1.0]}]
    finally:
        dispatcher.close()


@pytest.mark.parametrize("environment", ["docker", "e2b"])
def test_settlement_reads_scores_only_after_the_failure_check_can_stop_the_run(
    tmp_path: Path, monkeypatch, environment: str
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    try:
        dispatcher.get_or_create_scenario("s", allow_implicit_creation=True)
        results = ArtifactEvaluations(dispatcher).results
        queue = dispatcher.queue
        request = ArtifactEvaluationRequest(
            "a1",
            "weights",
            harness={"name": "terminus-2"},
            task_names=("add",),
            rollouts_per_task=12,
            sandbox=environment,
            max_failed_fraction=0.5,
        )
        with dispatcher.locked_scenario("s") as current:
            current.store.evaluations.create(
                evaluation_id="eval", owner="test", request=request, created_at=time.time()
            )
        for repeat in range(request.rollouts_per_task):
            rollout = EvaluationRollout(
                "s",
                "eval",
                "a1",
                "weights",
                0,
                "add",
                repeat,
                PolicyModel("m"),
                {"name": "terminus-2"},
                environment,
                {},
            )
            queue.append(rollout_work(rollout))
        bulk_reads: list[tuple[int, bool]] = []
        items = queue.items

        def read_items(*args, **kwargs):
            rows = items(*args, **kwargs)
            bulk_reads.append((len(rows), kwargs.get("payload", True)))
            return rows

        monkeypatch.setattr(queue, "items", read_items)
        for ended in range(1, FAILURE_CHECK_ROLLOUTS + 1):
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            queue.start(EVALUATIONS_QUEUE, item.id, "w")
            if ended == 1:
                results.settle("s", "eval")
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(None).to_json()})
            results.settle("s", "eval")
            if ended < FAILURE_CHECK_ROLLOUTS:
                assert bulk_reads == []
        with dispatcher.locked_scenario("s") as current:
            assert current.store.evaluations.read("eval").state == "failed"
        assert any(size == 12 for size, _ in bulk_reads)
        assert all(not payload for _, payload in bulk_reads)
    finally:
        dispatcher.close()


def test_an_evaluation_stops_when_too_many_of_its_ended_rollouts_fail_and_reports_its_progress(
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue

    async def end(score: float | None, **limits: str | int) -> None:
        for _ in range(200):
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            if item is not None:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("no rollout was queued")
        queue.start(EVALUATIONS_QUEUE, item.id, "w")
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()} | limits)

    async def status(client: TestClient, route: str, ended: int) -> dict[str, Any]:
        for _ in range(200):
            answer = await (await client.get(route, headers=AUTH)).json()
            if answer["progress"]["ended"] == ended:
                return answer
            await asyncio.sleep(0.05)
        raise AssertionError(f"the evaluation did not count {ended} ended rollouts")

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself, 12 rollouts of 2 tasks, 2 at once.
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {
                "artifact_id": artifact_id,
                "harness": {"name": "terminus-2"},
                "rollouts_per_task": 6,
                "max_concurrent_rollouts": 2,
                "max_failed_fraction": 0.5,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            assert accepted["request"]["max_failed_fraction"] == 0.5
            route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"

            # 9 ended, 6 of them failed: more than half, but fewer than 10 ended, so the evaluation runs on.
            # A time limit cut short one scored rollout, and the token limit two. The failed one has no score to qualify.
            await end(1.0, trial_exception="AgentTimeoutError", truncated_calls=3)
            await end(0.5, truncated_calls=1)
            await end(0.0, truncated_calls=0)
            await end(None, trial_exception="AgentTimeoutError", truncated_calls=1)
            await end(None, trial_exception="VerifierTimeoutError", truncated_calls=0)
            for _ in range(4):
                await end(None)
            answer = await status(client, route, 9)
            assert answer["state"] == "running"
            progress = answer["progress"]
            assert {key: progress[key] for key in ("total", "ended", "scored", "failed", "cancelled")} == {
                "total": 12,
                "ended": 9,
                "scored": 3,
                "failed": 6,
                "cancelled": 0,
            }
            # The mean leaves out the failed rollouts.
            assert progress["mean_score"] == 0.5
            assert (progress["trial_end_known"], progress["timed_out"], progress["truncated"]) == (3, 1, 2)
            rollouts = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            assert sorted(
                (entry["trial_exception"], entry["truncated_calls"]) for entry in rollouts if entry["score"] == 1.0
            ) == [("AgentTimeoutError", 3)]
            assert progress["eta_seconds"] is not None and progress["eta_seconds"] > 0
            assert progress["benchmarks"] == []
            # The verifier's error has its cause. An error that the list does not name is a harness error.
            assert progress["failed_by_cause"] == {"harness_error": 5, "verifier_failed": 1}
            # 3 of the 12 rollouts of the evaluation have a score.
            assert progress["scored_share"] == 0.25
            listed = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
            assert listed[0]["progress"] == progress | {"eta_seconds": listed[0]["progress"]["eta_seconds"]}

            # The tenth: 7 of 10 failed, over 50%. The evaluation fails, and the queued rollout is stopped.
            await end(None)
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "failed"
            assert answer["error"] == "too many rollouts failed: 7 of 10 ended (70%), over the limit of 50%"
            assert answer["progress"]["ended"] == 10
            assert answer["progress"]["eta_seconds"] is None
            # The rollouts that did not end are stopped, and the ones that wait never start.
            rows = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
            stopped = [row for row in rows if row["error"] == FAILURES_ERROR]
            assert answer["progress"]["cancelled"] == len(stopped)
            assert len(stopped) + [row["state"] for row in rows].count("waiting") == 2
            page = await (await client.get(f"{route}/rollouts?limit=12&state=failed&calls=false", headers=AUTH)).json()
            assert page["total"] == 7
            assert all(row["error"] != FAILURES_ERROR for row in page["rollouts"])
            assert sorted(row["cause"] for row in page["rollouts"]) == ["harness_error"] * 6 + ["verifier_failed"]
            progress = (await (await client.get(f"{route}?score_levels=true", headers=AUTH)).json())["progress"]
            assert progress["score_levels"] == {
                "full": 1,
                "part": 1,
                "zero": 1,
                "failed": 7,
                "pending": 2 - len(stopped),
            }

    asyncio.run(run())


def test_the_end_of_an_evaluation_keeps_its_progress_and_a_list_reads_no_rollout_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)

    def kept(evaluation_id: str) -> dict[str, object]:
        with dispatcher.locked_scenario("s") as current:
            return dict(current.store.evaluations.ended_progress([evaluation_id]))

    def counted(service: ArtifactEvaluations | EvaluationReads) -> list[str]:
        reads: list[str] = []
        read_rollouts = service.results.rollouts

        def counted_rollouts(evaluation_id: str, scenario: str, *, payload: bool = True) -> tuple[WorkItem, ...]:
            reads.append(evaluation_id)
            return read_rollouts(evaluation_id, scenario, payload=payload)

        monkeypatch.setattr(service.results, "rollouts", counted_rollouts)
        return reads

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            route = "/reef/scenarios/s/evaluations"
            first = (await (await client.post(route, headers=AUTH, json=body)).json())["evaluation_id"]
            assert kept(first) == {}
            for _ in range(2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            # No list reads the evaluation here: the end keeps the progress.
            for _ in range(200):
                if evaluation_reads.get("s", first).state == "finished":
                    break
                await asyncio.sleep(0.05)
            progress = kept(first)[first]
            assert (progress["total"], progress["scored"], progress["mean_score"]) == (2, 2, 1.0)
            ended = await finished(client, first)
            assert ended["progress"]["scored"] == 2

            # The lists of this process read no rollout of the ended evaluation.
            reads = counted(evaluations)
            for _ in range(2):
                listed = (await (await client.get(route, headers=AUTH)).json())["evaluations"]
                assert listed[0]["progress"] == ended["progress"]
            assert reads == []
            # A process that starts later has no progress in memory: the store gives the progress that was kept.
            stored = evaluation_reads.get("s", first)
            later = EvaluationReads(dispatcher, EvaluationResults(dispatcher))
            later_reads = counted(later)
            assert later.status_json("s", [stored])[0]["progress"] == ended["progress"]
            assert later_reads == []

            # A cancel ends the rollouts, then keeps the progress with them as cancelled.
            second = (await (await client.post(route, headers=AUTH, json=body)).json())["evaluation_id"]
            assert (await client.post(f"{route}/{second}/cancel", headers=AUTH)).status == 200
            assert kept(second)[second]["cancelled"] == 2

            # A retry or a resume gives a new end: the progress of the earlier end is not read.
            with dispatcher.locked_scenario("s") as current:
                store = current.store.evaluations
                store.keep_ended_progress(stored.evaluation_id, stored.finished_at + 1, {"total": 9})
                assert store.ended_progress([stored.evaluation_id]) == {stored.evaluation_id: progress}
                store.reopen(stored.evaluation_id)
                assert store.ended_progress([stored.evaluation_id]) == {}

    asyncio.run(run())


def test_the_summary_list_reads_an_ended_evaluation_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    evaluations = ArtifactEvaluations(dispatcher)
    read_for_list = SQLEvaluationStore.read_for_list
    reads: list[list[str]] = []

    def counted_read(store: SQLEvaluationStore, evaluation_ids: Sequence[str]) -> tuple[StoredEvaluation, ...]:
        reads.append(list(evaluation_ids))
        return read_for_list(store, evaluation_ids)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            first = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            for _ in range(2):
                item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, first["evaluation_id"])
            keyed = {**body, "start_id": "request-2"}
            second = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=keyed)).json()

            monkeypatch.setattr(SQLEvaluationStore, "read_for_list", counted_read)
            route = "/reef/scenarios/s/evaluations?summary=true"
            for _ in range(2):
                running, summary = (await (await client.get(route, headers=AUTH)).json())["evaluations"]
                assert running["evaluation_id"] == second["evaluation_id"] and running["policy_evaluation"] is None
                # Each summary names the start ID of its request, also the ended one that the list keeps.
                assert (running["start_id"], summary["start_id"]) == ("request-2", None)
                # The summary has the scores of the evaluation, and not its tasks or the score of each rollout.
                assert "task_names" not in summary["request"] and "task_names" in ended["request"]
                assert summary["policy_evaluation"] == {"harness": ended["policy_evaluation"]["harness"]}
                assert (summary["mean_score"], summary["progress"]) == (ended["mean_score"], ended["progress"])
                tasks = [ended["request"]["task_names"], None, None, None]
                digest = hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                assert summary["tasks_digest"] == running["tasks_digest"] == digest
            # The evaluation that runs is read for each list, and the ended one only for the first.
            assert reads == [[second["evaluation_id"], first["evaluation_id"]], [second["evaluation_id"]]]

    asyncio.run(run())


def test_ended_progress_keeps_nothing_while_a_rollout_has_not_ended(tmp_path: Path) -> None:
    # A cancel stores the failed evaluation before it ends the rollouts; a reader in between sees a running rollout.
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            running = evaluations.results.rollouts(accepted["evaluation_id"], "s")
            stored = replace(
                evaluation_reads.get("s", accepted["evaluation_id"]), state="failed", error="x", finished_at=1e10
            )
            evaluation_reads.ended_progress.add("s", stored, running, {"ended": 0})
            assert evaluation_reads.ended_progress.read("s", stored) == (False, None)

    asyncio.run(run())


def test_the_list_reads_an_ended_evaluation_without_rollouts_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The queue deletes the rollouts of an old evaluation, and an evaluation that fails at its start has none.
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    evaluations = ArtifactEvaluations(dispatcher)
    evaluation_reads = EvaluationReads(dispatcher, evaluations.results)
    reads: list[str] = []

    def no_rollouts(evaluation_id: str, scenario: str, *, payload: bool = True) -> tuple[WorkItem, ...]:
        reads.append(evaluation_id)
        return ()

    monkeypatch.setattr(evaluations.results, "rollouts", no_rollouts)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            running = evaluation_reads.get("s", accepted["evaluation_id"])
            ended = replace(running, state="failed", error="x", finished_at=1e10)
            for _ in range(2):
                assert evaluation_reads.status_json("s", [ended])[0]["progress"] is None
            assert reads == [ended.evaluation_id]
            # An evaluation that runs can get its rollouts later: each list reads them.
            for _ in range(2):
                assert evaluation_reads.status_json("s", [running])[0]["progress"] is None
            assert reads == [ended.evaluation_id] * 3

    asyncio.run(run())


class NoCallLab(TaskLab):
    """A trial whose verifier writes a reward, though the agent reached no model: the endpoint went away."""

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        return RolloutRow(rewards={"reward": 0.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


@pytest.mark.integration
def test_a_rollout_that_reached_no_model_fails_though_its_verifier_wrote_a_reward(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, NoCallLab())
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            rollouts = await (
                await client.get(f"/reef/scenarios/s/evaluations/{answer['evaluation_id']}/rollouts", headers=AUTH)
            ).json()

        assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": ["failed"]}]
        assert answer["mean_score"] is None
        [row] = rollouts["rollouts"]
        assert row["attempt_count"] > 1, "a rollout that reached no model is retried"
        assert row["error"] == "ReefError: the rollout reached no model: the agent made no model call"

    asyncio.run(run())


@pytest.mark.integration
def test_a_candidate_that_inference_cannot_serve_fails_its_rollouts_and_scores_nothing(tmp_path: Path) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
    lab = ModelCallingLab({"add": 1.0})

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            runtime.serve_error = "the weights are gone"
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])

        assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": ["failed"]}]
        assert runtime.handler.artifact_ids == [], "no trial ran"

    asyncio.run(run())


@pytest.mark.integration
def test_an_artifact_that_is_not_published_is_refused_before_any_rollout(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            monkeypatch.setattr(
                ScenarioSnapshots, "find_snapshot", lambda self, revision: (SnapshotRef(revision, None), False)
            )
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and "no durable bytes" in await response.text()
            monkeypatch.undo()
            listing = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert listing["evaluations"] == []

    asyncio.run(run())


@pytest.mark.integration
def test_a_request_that_the_scenario_cannot_run_is_refused_before_any_rollout(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        app = create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher))
        async with TestClient(TestServer(app)) as client:
            artifact_id = await created(client, tmp_path, "add")
            agent = {"name": "terminus-2"}
            for body, status, message in (
                ({"artifact_id": artifact_id, "model": "served"}, 400, "configure the harness"),
                ({"artifact_id": artifact_id, "harness": agent, "task_names": ["sort"]}, 400, "holds no tasks"),
                ({"artifact_id": artifact_id, "harness": agent, "component": "harness"}, 400, "no component"),
                ({"artifact_id": artifact_id, "harness": agent, "rollouts": 2}, 400, "take no"),
                ({"artifact_id": "missing", "harness": agent}, 404, "missing"),
            ):
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                assert (response.status, message in await response.text()) == (status, True), await response.text()
            body = {"artifact_id": artifact_id, "harness": agent}
            unknown = await client.post("/reef/scenarios/other/evaluations", headers=AUTH, json=body)
            assert unknown.status == 404
            assert (await client.get("/reef/scenarios/s/evaluations/missing", headers=AUTH)).status == 404
            assert (await client.post("/reef/scenarios/s/evaluations", json={})).status == 401

    asyncio.run(run())


@pytest.mark.unit
def test_a_rollout_settles_its_evaluation_when_its_state_changes_and_not_for_a_lease_or_progress(
    tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue, results = dispatcher.queue, ArtifactEvaluations(dispatcher).results
    settled: list[str] = []
    monkeypatch.setattr(results, "settle", lambda scenario, evaluation_id: settled.append(evaluation_id))

    def settles(count: int) -> None:
        deadline = time.monotonic() + 10
        while len(settled) < count and time.monotonic() < deadline:
            time.sleep(0.02)
        # Three polls of the results thread, so that a settle too many would show.
        time.sleep(0.6)
        assert len(settled) == count, settled

    item_id = "evaluation_rollout:e1:00000:00000"
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", EVALUATION_ROLLOUT_KIND, {"evaluation_id": "e1"}))
    results.open()
    try:
        settles(1)
        assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]).id == item_id
        settles(2)
        queue.extend_lease(EVALUATIONS_QUEUE, item_id, "w")
        queue.append_progress(EVALUATIONS_QUEUE, item_id, "w", {"step": 1}, number=0)
        settles(2)
        queue.start(EVALUATIONS_QUEUE, item_id, "w")
        settles(3)
        queue.finish(EVALUATIONS_QUEUE, item_id, "w", {"score": RolloutScore(1.0).to_json()})
        settles(4)
        assert set(settled) == {"e1"}
    finally:
        results.close()
        dispatcher.close()


def test_a_changed_rollout_of_a_deleted_scenario_is_no_failure(tmp_path: Path, caplog) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    try:
        evaluations = ArtifactEvaluations(dispatcher)
        with caplog.at_level(logging.ERROR, logger="reef.control.operations.evaluation_results"):
            evaluations.results.settle_changed("deleted-scenario", "evaluation-1")
        assert caplog.records == []
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_runtime_that_serves_only_its_current_artifact_or_a_scenario_with_a_harness_is_refused(
    tmp_path: Path,
) -> None:
    async def run(dispatcher: Dispatcher, root: Path, message: str, *, harness: bool) -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, root, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "component": "weights"}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and message in await response.text(), await response.text()
            if harness:
                body = {"artifact_id": artifact_id, "model": "served", "component": "harness"}
                refused = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                assert refused.status == 400 and "harness artifact yet" in await refused.text()

    current = ArtifactRuntime(any_artifact=False)
    asyncio.run(
        run(
            dispatcher_for(
                tmp_path / "current",
                Recipe(),
                live=served_weights_live(current),
            ),
            tmp_path / "current",
            "serves only its current",
            harness=False,
        )
    )
    # A deployment that declares weights and a harness: the scenario's recipe trains neither.
    asyncio.run(
        run(
            dispatcher_for(
                tmp_path / "harness",
                Recipe(),
                live=served_weights_live(ArtifactRuntime(), harness=HarnessFacts(get_adapter("pi"))),
            ),
            tmp_path / "harness",
            "artifacts hold no harness",
            harness=True,
        )
    )


@pytest.mark.integration
def test_a_started_evaluation_service_fails_the_evaluations_whose_rollouts_the_queue_lost(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            request = ArtifactEvaluationRequest(artifact_id, "weights", harness={"name": "terminus-2"})
            with dispatcher.locked_scenario("s") as current:
                current.store.evaluations.create(
                    evaluation_id="stale", owner="a-stopped-service", request=request, created_at=time.time()
                )
            # A read changes nothing.
            answer = await (await client.get("/reef/scenarios/s/evaluations/stale", headers=AUTH)).json()
            assert answer["state"] == "running"
            restarted = ArtifactEvaluations(dispatcher)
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
def test_reef_evaluates_each_new_artifact_with_the_scenarios_settings_through_the_queue(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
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
            with dispatcher.locked_scenario("s") as scenario:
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
            rollouts = evaluations.results.rollouts(queued[0]["evaluation_id"], "s")
            assert [rollout_of(item).repeat for item in rollouts] == [0, 1]
            answer = await finished(client, queued[0]["evaluation_id"])
            assert answer["state"] == "finished" and answer["mean_score"] == 1.0
            assert len(await until(client, lambda listing: True)) == 1, "a step that published nothing is no artifact"

            # Without settings, a new artifact is not evaluated.
            off = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": None})
            assert (await off.json())["artifact_evaluation"] is None
            assert evaluations.automatic.evaluate_new(NewArtifact("s", artifact_id, None, "r")) is None

    asyncio.run(run())


async def settings_of(client: TestClient) -> dict[str, Any]:
    response = await client.get("/reef/scenarios/s/settings", headers=AUTH)
    assert response.status == 200, await response.text()
    return await response.json()


def test_an_activation_that_waits_for_a_commit_is_tried_again_until_the_commit_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    monkeypatch.setattr("reef.control.operations.evaluation_activations.ACTIVATION_RETRY_SECONDS", 0.05)

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            if len(tries) < 3:
                raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.locked_scenario("s") as scenario:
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    # The next try is far away: a reader of the results that waited for it would end no evaluation meanwhile.
    monkeypatch.setattr("reef.control.operations.evaluation_activations.ACTIVATION_RETRY_SECONDS", 60.0)

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        tries: list[str] = []

        def activate(scenario: str, artifact_id: str, component: str | None) -> None:
            tries.append(artifact_id)
            raise CommitPendingError("a training result waits for its commit")

        monkeypatch.setattr(dispatcher.serving, "activate", activate)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add")
            with dispatcher.locked_scenario("s") as scenario:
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    results = EvaluationResults(dispatcher)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    results = EvaluationResults(dispatcher)

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        raise CommitPendingError("a training result waits for its commit")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"}))
    results.activations.activate("s", ArtifactEvaluationRequest("a1", "harness", model="served"))
    assert set(results.activations.due_activations) == {("s", "weights", "a1"), ("s", "harness", "a1")}


def test_a_waiting_activation_is_tried_at_most_the_attempt_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    results = EvaluationResults(dispatcher)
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    results = EvaluationResults(dispatcher)

    called: list[tuple[str, str, str | None]] = []

    def activate(scenario: str, artifact_id: str, component: str | None) -> None:
        called.append((scenario, artifact_id, component))
        raise InternalError("the serving store failed")

    monkeypatch.setattr(dispatcher.serving, "activate", activate)
    monkeypatch.setattr("reef.control.operations.evaluation_activations.ACTIVATION_RETRY_SECONDS", 0.01)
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
            assert isinstance(dispatcher.registry.get_loaded("s").activation_rule, AlwaysActivate)

    asyncio.run(run())
    dispatcher.close()

    restarted = dispatcher_for(tmp_path, recipe, factory, live=live)

    async def after_restart() -> None:
        async with TestClient(TestServer(create_app(restarted, tokens=TOKEN))) as client:
            assert (await settings_of(client))["effective_activation"]["module"] == "always"
            assert isinstance(restarted.registry.get_loaded("s").activation_rule, AlwaysActivate)
            # null follows the deployment's rule again.
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"activation": None})
            assert (await response.json())["activation"] is None
            settings = await settings_of(client)
            assert settings["activation"] is None and settings["effective_activation"]["module"] == "never"
            assert isinstance(restarted.registry.get_loaded("s").activation_rule, NeverActivate)
            missing = await client.get("/reef/scenarios/other/settings", headers=AUTH)
            assert missing.status == 404

    asyncio.run(after_restart())
    restarted.close()


@pytest.mark.integration
def test_the_evaluated_activation_needs_artifact_evaluation_in_either_order_and_a_plugin_rule_is_refused(
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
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
            assert isinstance(dispatcher.registry.get_loaded("s").activation_rule, EvaluatedActivation)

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
        dispatcher.get_or_create_scenario("s", allow_implicit_creation=True)
    assert "activates no new artifact" in caplog.text
    with pytest.raises(ValueError, match="set artifact_evaluation"):
        dispatcher.set_evaluation_and_activation("s", artifact_evaluation=None, activation=None)
    dispatcher.close()


async def until(client: TestClient, done) -> list[dict[str, Any]]:
    for _ in range(200):
        listing = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
        if done(listing):
            return listing
        await asyncio.sleep(0.05)
    raise AssertionError("the evaluations did not reach the expected state")


@pytest.mark.integration
def test_an_evaluation_that_a_recipe_asks_for_starts_once_and_gives_its_end_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.control.operations.recipe_calls.POLL_SECONDS", 0.05)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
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
def test_reefs_processor_writes_the_rollouts_with_the_score_into_a_trajectory_set(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0, "sort": 0.0}))
        processor = ScoredRolloutProcessor(dispatcher, EvaluationReads(dispatcher, evaluations.results))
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
            dispatcher.candidates.add_evaluation_call("s", evaluation_id, artifact_id, call)
            for _ in range(2):
                await asyncio.to_thread(processor.start, "s", "s", "run-1", request)
            result = processor.end("s", "s", "run-1")
            assert result == {"set": result["set"], "read": 2, "kept": 1, "trajectory_count": 2}
            store = dispatcher.data_store
            (written,) = store.stored_sets.read("s", "trajectory_set", source_key="recipe-run:s:run-1")
            assert (written.name, written.attributes["title"]) == (result["set"], "rounds round 1")
            items = store.query("s", kind="trajectory", trajectory_set=result["set"])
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
    tmp_path, monkeypatch, override
):
    runtime = ArtifactRuntime()

    def check(fields):
        if set(fields) - {"replicas"}:
            raise ValueError("unknown engine field")
        return dict(fields)

    monkeypatch.setattr(runtime, "serving_config", check)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            dispatcher.set_serving_config("s", {"weights": {"replicas": 2}})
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
            dispatcher.set_serving_config("s", {"weights": {"replicas": 3}})
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert runtime.serve_configs == [override or {"replicas": 2}] * 2
            assert runtime.evaluations == [("s", accepted["evaluation_id"])] * 2
            assert routes.read_scenario("s") == {}
            assert routes.read_serving_config("s") == {}
            with dispatcher.locked_scenario("s") as current:
                assert current.served_serving_config() == {"replicas": 3}
            changed = {**body, "serving_config": {"replicas": 5}}
            assert (await client.post(path, headers=AUTH, json=changed)).status == 409
            for invalid in [None, [], {"unknown": 3}]:
                bad = {**body, "start_id": "refused", "serving_config": invalid}
                assert (await client.post(path, headers=AUTH, json=bad)).status == 400

    asyncio.run(run())


@pytest.mark.integration
def test_recipe_cancels_only_its_existing_evaluation(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    calls = RecipeCalls()
    evaluations = ArtifactEvaluations(dispatcher)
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
def test_dedicated_evaluation_admits_no_rollouts_until_its_one_server_is_ready(tmp_path, monkeypatch, keyed):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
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
                assert not dispatcher.queue.items(EVALUATIONS_QUEUE, kind=EVALUATION_ROLLOUT_KIND)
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
    tmp_path, monkeypatch, sandbox
):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))
    evaluations = ArtifactEvaluations(dispatcher)
    queue = dispatcher.queue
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
                assert evaluations.results.preparation(evaluation_id).cancelled
                evaluations.resume("s", evaluation_id)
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
                monkeypatch.setattr(work_retention, "time", SimpleNamespace(time=lambda: time.time() + 1000000))
                dispatcher.sweeper.sweep()
                assert evaluations.results.preparation(evaluation_id).state == "finished"
                evaluations.cancel("s", evaluation_id)
                evaluations.resume("s", evaluation_id)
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
def test_dedicated_start_failure_ends_the_evaluation_without_failing_any_rollout(tmp_path, monkeypatch):
    runtime = ArtifactRuntime()
    monkeypatch.setattr(runtime, "serving_config", dict)
    runtime.serve_error = "server refused the weights"
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(runtime))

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
            assert not dispatcher.queue.items(EVALUATIONS_QUEUE)
            runtime.serve_error = None
            evaluations.resume("s", evaluation_id)
            assert (await finished(client, evaluation_id))["state"] == "finished"

    asyncio.run(run())


def test_client_evaluation_types_have_one_definition() -> None:
    from reef.core import evaluation
    from reef.core.evaluation import calls, collection, requests

    assert evaluation.request_settings is requests.request_settings
    assert evaluation.ArtifactEvaluationRequest is requests.ArtifactEvaluationRequest
    assert evaluation.EvaluationCollection is collection.EvaluationCollection
    assert evaluation.EvaluationCall is calls.EvaluationCall


@pytest.mark.integration
def test_partial_append_many_failure_cancels_already_queued_rollouts(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))
    queue = dispatcher.queue
    real_append_many = queue.append_many

    def fail_after_first(works, *, now=None):
        real_append_many(works[:1], now=now)
        raise RuntimeError("second append failed")

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=ArtifactEvaluations(dispatcher)))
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


@pytest.mark.integration
@pytest.mark.parametrize("acp", [True, False])
def test_harbor_package_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, acp: bool) -> None:
    """A ZIP resolves by content, the worker binds the model, and the evaluation receives the score."""
    import shutil
    import sys
    import zipfile

    from reef.artifact.files import directory_checksum
    from reef.harness.harbor.releases import PACKAGE, scope_of

    task = task_for("add", "record-1", 9000)
    task = replace(task, config={"verifier": {"environment_mode": "separate"}})
    monkeypatch.setattr(sys.modules[__name__], "task_for", lambda *args: task)
    releases = tmp_path / "releases"
    (releases / "runner").mkdir(parents=True)
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(releases))
    root = tmp_path / "app"
    root.mkdir()
    if acp:
        (root / "harbor-agent.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "add",
                    "version": "1",
                    "protocol": "acp",
                    "runtime": {"kind": "python-uv", "python": "3.12", "entrypoint": ["add"]},
                }
            )
        )
        (root / "uv.lock").touch()
        (root / "pyproject.toml").touch()
    else:
        (root / "agent.json").write_text('{"name":"terminus-2"}')
    (root / "compose.yaml").write_text("services:\n  index:\n    image: index@sha256:" + "a" * 64)
    digest = directory_checksum(root)
    upload = tmp_path / "upload"
    upload.mkdir()
    with zipfile.ZipFile(upload / "add.harbor.zip", "w") as archive:
        for path in root.iterdir():
            archive.write(path, "add/" + path.name)

    class ApplicationLab(ModelCallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            [path] = overrides["environment"]["extra_docker_compose"]
            overlay = json.loads(Path(path).read_text())
            assert overlay["networks"]["default"]["internal"]
            assert overlay["services"]["index"]["read_only"]
            if acp:
                assert agent["import_path"].endswith(":ReleaseAgent")
                assert agent["kwargs"]["release"] == digest
                agent = {"kwargs": {"api_base": agent["kwargs"]["capture_url"] + "/v1"}}
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(ArtifactRuntime()))

    async def run() -> None:
        server, evaluations = evaluating_server(dispatcher, ApplicationLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            item = NewItem(
                "upload-app",
                {"source_uri": upload.as_uri() + "/", "kind": "harness", "component": None},
                {"kind": "artifact", "harbor_package": {"services": 1}},
            )
            DataAccess.of(dispatcher).require_store().create("s", [item])
            route = "/reef/scenarios/s/evaluations"
            body = {"artifact_id": artifact_id, "harness": {"item": "upload-app"}}
            refused = await client.post(route, headers=AUTH, json=body)
            assert refused.status == 400 and "not approved" in await refused.text()
            shutil.copytree(root, releases / scope_of("s") / digest[7:])
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.results.rollouts(answer["evaluation_id"], "s")
            assert row.payload["agent"] == {"name": PACKAGE, "kwargs": {"scope": scope_of("s"), "release": digest}}

    asyncio.run(run())

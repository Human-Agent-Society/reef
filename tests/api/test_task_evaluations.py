"""Evaluations that run tasks without a model, and evaluations of a named benchmark."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, rollout_of
from reef.core.work.inference import SERVING_QUEUE
from reef.evaluation.activation import EvaluatedActivation
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.protocol.evaluation.scores import RolloutScore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    ModelCallingLab,
    archive,
    created,
    evaluating_server,
    finished,
)
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

ROUTE = "/reef/scenarios/s/evaluations"


class SolutionLab(TaskLab):
    """Scores 1 for the oracle agent and 0 for nop, as the verifier of a sound task does, and keeps each agent
    configuration. The first trial of each task of ``failing``
    gives no reward, and ``error``, which can be empty. Each verifier writes one judge call."""

    def __init__(self, trials: Path, failing: frozenset[str] = frozenset(), error: str = "") -> None:
        self.trials = trials
        self.error = error
        self.failing = set(failing)
        self.agents: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.agents.append(dict(agent))
        if task_path.name in self.failing:
            self.failing.remove(task_path.name)
            return RolloutRow(rewards={}, error=self.error)
        judge = self.trials / key / "verifier" / "judge"
        judge.mkdir(parents=True)
        call = {"request": {"model": "judge", "messages": []}, "response": None, "started_at": 5.0, "duration_s": 0.5}
        (judge / "calls.jsonl").write_text(json.dumps(call) + "\n")
        reward = {"oracle": 1.0, "nop": 0.0}[agent["name"]]
        return RolloutRow(rewards={"reward": reward}, trial_uri=(self.trials / key).as_uri())

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


async def upload(client: TestClient, tmp_path: Path, owner: str, metadata: dict[str, Any], *names: str) -> None:
    """Upload the tasks ``names`` to the data of ``owner``."""
    response = await client.post(
        f"/reef/namespaces/{owner}/data/tasks?{urlencode({'metadata': json.dumps(metadata)})}",
        headers={**AUTH, "Content-Type": "application/gzip"},
        data=archive(tmp_path, *names),
    )
    assert response.status == 201, await response.text()


async def refused(client: TestClient, body: dict[str, Any]) -> str:
    response = await client.post(ROUTE, headers=AUTH, json=body)
    assert response.status == 400, await response.text()
    return await response.text()


@pytest.mark.integration
@pytest.mark.parametrize("runtime", ["current_artifact_only", "none"])
def test_oracle_and_nop_evaluate_tasks_on_a_scenario_whose_runtime_serves_no_candidate(
    dispatcher_stack, tmp_path: Path, runtime: str
) -> None:
    live = served_weights_live(ArtifactRuntime(any_artifact=False)) if runtime == "current_artifact_only" else None
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=live))
    # The first trial of "sort" gives no reward, with and without an error text.
    error = "the sandbox did not start" if runtime == "none" else ""
    lab = SolutionLab(tmp_path / "trials", frozenset({"sort"}), error)

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, lab)
        async with TestClient(server) as client:
            await created(client, tmp_path, "add", "sort")
            for name, mean in (("oracle", 1.0), ("nop", 0.0)):
                response = await client.post(ROUTE, headers=AUTH, json={"harness": {"name": name}, "start_id": name})
                assert response.status == 202, await response.text()
                accepted = await response.json()
                assert (accepted["request"]["artifact_id"], accepted["request"]["component"]) == (None, None)
                answer = await finished(client, accepted["evaluation_id"])
                assert (answer["state"], answer["mean_score"]) == ("finished", mean), answer
                assert answer["policy_evaluation"]["model"] is None
                assert answer["policy_evaluation"]["harness"] == {"base": name, "plugin": {}}
                assert answer["request"]["task_names"] == ["add", "sort"]
                rollouts = await (
                    await client.get(f"{ROUTE}/{accepted['evaluation_id']}/rollouts", headers=AUTH)
                ).json()
                # A trial that gave no reward is a failed attempt, not a score of 0. A trial that failed with an
                # error runs again. A trial with no error ran its verifier, which wrote no reward: a failed verifier
                # counts with no retry.
                verifier_failed = name == "oracle" and not error
                assert [(row["score"], row["error"], row["calls"]) for row in rollouts["rollouts"]] == [
                    (mean, None, None),
                    (None, "the verifier gave no finite reward: {}", None) if verifier_failed else (mean, None, None),
                ]
                verifier_calls = [row["verifier_calls"] for row in rollouts["rollouts"]]
                assert [None if calls is None else calls["count"] for calls in verifier_calls] == [
                    1,
                    None if verifier_failed else 1,
                ]
                assert rollouts["rollouts"][1]["attempt_count"] == (2 if name == "oracle" and error else 1)
                export = await client.get(f"{ROUTE}/{accepted['evaluation_id']}/trajectories", headers=AUTH)
                assert (export.status, await export.text()) == (200, "")
            for query in ("", "?summary=true"):
                listed = await (await client.get(ROUTE + query, headers=AUTH)).json()
                assert [row["request"]["artifact_id"] for row in listed["evaluations"]] == [None, None]
            replay = await client.post(ROUTE, headers=AUTH, json={"harness": {"name": "nop"}, "start_id": "nop"})
            assert (await replay.json())["evaluation_id"] == accepted["evaluation_id"]
            assert lab.agents.count({"name": "oracle"}) == (3 if error else 2)
            assert lab.agents.count({"name": "nop"}) == 2
            assert dispatcher.coordination.work_queue.items(SERVING_QUEUE, scenario="s", kind="serve_artifact") == ()

    asyncio.run(run())


@pytest.mark.integration
def test_an_evaluation_without_an_artifact_takes_only_what_it_can_use(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            oracle = {"harness": {"name": "oracle"}}
            assert "artifact_id" in await refused(client, {"harness": {"name": "terminus-2"}})
            assert "artifact_id" in await refused(client, {"model": "served"})
            assert "artifact_id" in await refused(client, {"harness": {"name": "oracle", "kwargs": {}}})
            assert "leave out artifact_id" in await refused(client, {**oracle, "artifact_id": artifact_id})
            assert "artifact_id" in await refused(client, {**oracle, "component": "weights"})
            assert "log_probs" in await refused(client, {**oracle, "log_probs": True})
            assert "stop_when_decided" in await refused(client, {**oracle, "stop_when_decided": True})
            assert "serving_config" in await refused(client, {**oracle, "serving_config": {"temperature": 0}})
            # An automatic evaluation evaluates an artifact.
            practice = {"harness": {"name": "terminus-2"}, "benchmark": "practice"}
            for settings, message in ((oracle, "leave out artifact_id"), (practice, "names no benchmark")):
                response = await client.post(
                    "/reef/scenarios/s/update", headers=AUTH, json={"artifact_evaluation": settings}
                )
                assert response.status == 400 and message in await response.text()
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()

    asyncio.run(run())


@pytest.mark.integration
def test_a_cancelled_evaluation_without_a_model_resumes(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            await created(client, tmp_path, "add")
            body = {"harness": {"name": "oracle"}}
            evaluation_id = (await (await client.post(ROUTE, headers=AUTH, json=body)).json())["evaluation_id"]
            assert (await client.post(f"{ROUTE}/{evaluation_id}/cancel", headers=AUTH)).status == 200
            assert (await client.post(f"{ROUTE}/{evaluation_id}/resume", headers=AUTH)).status == 202
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            assert rollout_of(item).model is None
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(None).to_json(), "error": "gone"})
            assert (await finished(client, evaluation_id))["state"] == "finished"
            retried = await client.post(f"{ROUTE}/{evaluation_id}/retry", headers=AUTH)
            assert retried.status == 202, await retried.text()

    asyncio.run(run())


@pytest.mark.integration
def test_a_named_benchmark_runs_tasks_outside_the_eval_split_and_activates_nothing(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    activated: list[str] = []

    async def run() -> None:
        server, evaluations = evaluating_server(
            dispatcher, ModelCallingLab({"add": 1.0, "train-a": 1.0, "train-b": 1.0})
        )
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", owner="team")
            # No scenario uses these tasks, and another owner stores the benchmark "private".
            await upload(client, tmp_path / "train", "team", {"benchmarks": ["practice"]}, "train-a", "train-b")
            await upload(client, tmp_path / "other", "other", {"benchmarks": ["private"]}, "secret")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}

            assert "practice" in await refused(client, {**body, "benchmark": "practice", "task_names": ["add"]})
            assert "private" in await refused(client, {**body, "benchmark": "private"})
            assert "not both" in await refused(client, {**body, "benchmark": "practice", "collection": "c"})
            assert "eval split" in await refused(client, {**body, "task_names": ["train-a"]})

            async def evaluated(fields: dict[str, Any]) -> dict[str, Any]:
                response = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert response.status == 202, await response.text()
                answer = await finished(client, (await response.json())["evaluation_id"])
                assert (answer["state"], answer["mean_score"]) == ("finished", 1.0), answer
                return answer["request"]

            whole = await evaluated({"benchmark": "practice"})
            assert (whole["benchmark"], whole["task_names"]) == ("practice", ["train-a", "train-b"])
            assert len(whole["task_digests"]) == 2
            assert (await evaluated({"benchmark": "practice", "task_names": ["train-b"]}))["task_names"] == ["train-b"]
            assert activated == []
            # An evaluation that names no benchmark runs the eval split alone, and it can activate.
            ordinary = await evaluated({})
            assert ordinary["task_names"] == ["add"] and "benchmark" not in ordinary
            # The evaluation reads as finished just before it activates the artifact.
            async with asyncio.timeout(30):
                while not activated:
                    await asyncio.sleep(0.01)
            assert activated == [artifact_id]

    asyncio.run(run())


@pytest.mark.integration
def test_an_open_evaluation_of_a_benchmark_keeps_the_owner_of_its_scenario(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            await upload(client, tmp_path, "s", {"benchmarks": ["practice"]}, "add")
            body = {"harness": {"name": "oracle"}, "benchmark": "practice"}
            started = await client.post(ROUTE, headers=AUTH, json=body)
            assert started.status == 202, await started.text()
            moved = {"name": "s", "owner": "team"}
            held = await client.post("/reef/scenarios", headers=AUTH, json=moved)
            assert held.status == 400 and "runs an evaluation of a benchmark" in await held.text()
            evaluation_id = (await started.json())["evaluation_id"]
            assert (await client.post(f"{ROUTE}/{evaluation_id}/cancel", headers=AUTH)).status == 200
            changed = await client.post("/reef/scenarios", headers=AUTH, json=moved)
            assert changed.status in (200, 201), await changed.text()
            # The new owner stores no such benchmark.
            assert "practice" in await refused(client, body)

    asyncio.run(run())

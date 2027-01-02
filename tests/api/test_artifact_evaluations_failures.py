"""Failures that stop an artifact evaluation, and rollouts or requests that cannot run."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact.artifact import Artifact
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import FAILURES_ERROR, rollout_work
from reef.control.evaluations.settlement.settlement import FAILURE_CHECK_ROLLOUTS
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.snapshot import SnapshotRef
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.protocol.evaluation.scores import RolloutScore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactHandler,
    ArtifactRuntime,
    ModelCallingLab,
    NoCallLab,
    created,
    evaluating_server,
    finished,
    taken,
)
from tests.support.polling import async_wait_for_value, async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


@pytest.mark.integration
def test_one_402_refusal_stops_an_evaluation_when_auxiliary_calls_follow_it(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    class RefusingToolsHandler(ArtifactHandler):
        """An ``ArtifactHandler`` that refuses tool-bearing chat calls with HTTP 402 and answers tool-less calls.

        Values: inherits ``artifact_ids: list[str]`` and ``models: list[str]`` from ``ArtifactHandler`` (both initially
        empty). Invariant: only answered (tool-less) calls are recorded in ``artifact_ids`` and ``models``; refused
        calls raise before ``super().inference`` runs.

        Purpose: used by this test to model a provider that rejects main-loop calls with payment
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

        Purpose: used by this test to reproduce a harness (such as OpenCode) whose main-loop call hits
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
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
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
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "failed"
            assert answer["error"] == (
                "rollouts failed for a cause that stops the evaluation: 1 with provider_credit, of 1 ended"
            )
            assert answer["stop_reason"] == "failure_stop"
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.store.evaluations.read(accepted["evaluation_id"]).stop_reason == "failure_stop"
            assert (
                answer["progress"]["total"],
                answer["progress"]["ended"],
                answer["progress"]["scored"],
                answer["progress"]["failed"],
                answer["progress"]["cancelled"],
            ) == (12, 1, 0, 1, 0)
            assert lab.runs == 1

    asyncio.run(run())


@pytest.mark.parametrize("environment", ["docker", "e2b"])
def test_settlement_reads_scores_only_after_the_failure_check_can_stop_the_run(
    tmp_path: Path, monkeypatch, environment: str
) -> None:
    dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
    try:
        dispatcher.lifecycle.registry.get_or_create("s", allow_implicit_creation=True)
        results = assemble_evaluations(dispatcher).results
        queue = dispatcher.coordination.work_queue
        request = ArtifactEvaluationRequest(
            "a1",
            "weights",
            harness={"name": "terminus-2"},
            task_names=("add",),
            rollouts_per_task=12,
            sandbox=environment,
            max_failed_fraction=0.5,
        )
        with dispatcher.lifecycle.access.locked("s") as current:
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

        def read_items(name, *args, **kwargs):
            rows = items(name, *args, **kwargs)
            # The service's background threads read the queues at any time.
            if threading.current_thread() is threading.main_thread():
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
        with dispatcher.lifecycle.access.locked("s") as current:
            assert current.store.evaluations.read("eval").state == "failed"
        assert any(size == 12 for size, _ in bulk_reads)
        assert all(not payload for _, payload in bulk_reads)
    finally:
        dispatcher.close()


def test_an_evaluation_stops_when_too_many_of_its_ended_rollouts_fail_and_reports_its_progress(
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def end(score: float | None, **limits: str | int) -> None:
        item = await taken(queue)
        queue.start(EVALUATIONS_QUEUE, item.id, "w")
        queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(score).to_json()} | limits)

    async def status(client: TestClient, route: str, ended: int) -> dict[str, Any]:
        async def read() -> dict[str, Any] | None:
            answer = await (await client.get(route, headers=AUTH)).json()
            return answer if answer["progress"]["ended"] == ended else None

        return await async_wait_for_value(read, message=f"the evaluation did not count {ended} ended rollouts")

    async def run() -> None:
        # No worker runs: the test takes and ends each rollout itself, 12 rollouts of 2 tasks, 2 at once.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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
            # A score of 0 is a score, and a rollout that finished without one is unscored.
            ended = [(entry["score"], entry["outcome"]) for entry in rollouts if entry["ended_at"] is not None]
            assert sorted(ended, key=str) == [
                *[("failed", "unscored")] * 6,
                (0.0, "scored"),
                (0.5, "scored"),
                (1.0, "scored"),
            ]
            assert {entry["outcome"] for entry in rollouts if entry["ended_at"] is None} == {None}
            assert progress["eta_seconds"] is not None and progress["eta_seconds"] > 0
            assert progress["benchmarks"] == []
            # The verifier's error has its cause. An error that the list does not name is a harness error.
            assert progress["failed_by_cause"] == {"harness_error": 5, "verifier_failed": 1}
            # 3 of the 12 rollouts of the evaluation have a score.
            assert progress["scored_share"] == 0.25
            listed = (await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json())["evaluations"]
            assert listed[0]["progress"] == progress | {"eta_seconds": listed[0]["progress"]["eta_seconds"]}

            # Settling the ninth queues the eleventh rollout, which the failed evaluation then stops.
            async def one_rollout_waits() -> bool:
                rows = (await (await client.get(f"{route}/rollouts", headers=AUTH)).json())["rollouts"]
                return [row["state"] for row in rows].count("waiting") == 1

            await async_wait_until(one_rollout_waits, message="the eleventh rollout was not queued")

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
            assert {row["outcome"] for row in stopped} == {"cancelled"}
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


@pytest.mark.integration
def test_a_rollout_that_reached_no_model_fails_though_its_verifier_wrote_a_reward(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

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
def test_a_candidate_that_inference_cannot_serve_fails_its_rollouts_and_scores_nothing(
    dispatcher_stack, tmp_path: Path
) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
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
def test_an_artifact_that_is_not_published_is_refused_before_any_rollout(
    dispatcher_stack, tmp_path: Path, monkeypatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            monkeypatch.setattr(
                ScenarioSnapshots,
                "find_snapshot",
                lambda self, revision, **_kwargs: (SnapshotRef(revision, None), False),
            )
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
            assert response.status == 400 and "no durable bytes" in await response.text()
            monkeypatch.undo()
            listing = await (await client.get("/reef/scenarios/s/evaluations", headers=AUTH)).json()
            assert listing["evaluations"] == []

    asyncio.run(run())


@pytest.mark.integration
def test_a_request_that_the_scenario_cannot_run_is_refused_before_any_rollout(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        app = create_app(dispatcher, tokens=TOKEN)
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


def test_a_changed_rollout_of_a_deleted_scenario_is_no_failure(tmp_path: Path, caplog) -> None:
    dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
    try:
        evaluations = assemble_evaluations(dispatcher)
        with caplog.at_level(logging.ERROR, logger="reef.control.evaluations.settlement.results"):
            evaluations.results.settle_changed("deleted-scenario", "evaluation-1")
        assert caplog.records == []
    finally:
        dispatcher.close()

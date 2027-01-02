"""Pages and views of the rollouts and attempts of an artifact evaluation."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import CANCELLED_ERROR, rollout_work
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    EvaluationRollout,
)
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.record_items import evaluation_call_item
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    created,
    finished,
)
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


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

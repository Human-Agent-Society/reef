"""Artifact evaluation retries, resumes, failure stops, and retention tests."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluation_progress import CANCELLED_ERROR, FAILURES_ERROR, ROLLOUTS_LOST_ERROR, rollout_work
from reef.control.evaluation_reads import EvaluationReads
from reef.control.evaluations.settlement import FAILURE_CHECK_ROLLOUTS
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.snapshot import SnapshotRef
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.task_environment import HARBOR_MODAL_ENVIRONMENT
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.items import NewItem
from reef.storage.scenario.evaluations import StoredEvaluation
from reef.storage.sql.scenario.evaluations import SQLEvaluationStore
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactHandler,
    ArtifactRuntime,
    ModelCallingLab,
    NoCallLab,
    PayloadReads,
    TreeCallingLab,
    created,
    evaluating_server,
    finished,
    harness_tree,
    open_items,
    taken,
    tree_item,
)
from tests.support.polling import async_wait_for_value, async_wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def test_a_repeated_cancel_finishes_a_cancel_whose_queue_write_failed(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    real_cancel_items = queue.cancel_items
    fail_next = False

    def fail_once(queue_name: str, item_ids: Sequence[str], error: str) -> int:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("coordination database refused cancel_items")
        return real_cancel_items(queue_name, item_ids, error)

    monkeypatch.setattr(queue, "cancel_items", fail_once)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            await open_items(queue, 4)

            # First cancel stores failed/cancelled, then fails while cancelling rollout items.
            nonlocal fail_next
            fail_next = True
            first = await client.post(f"{route}/cancel", headers=AUTH)
            assert first.status == 500
            stored = await (await client.get(route, headers=AUTH)).json()
            assert (stored["state"], stored["error"]) == ("failed", CANCELLED_ERROR)
            assert any(not item.final for item in queue.items(EVALUATIONS_QUEUE, scenario="s"))

            # A settle on the halfway-cancelled evaluation does not store premature progress.
            evaluations.results.settle("s", evaluation_id)
            with dispatcher.lifecycle.access.locked("s") as current:
                assert evaluation_id not in current.store.evaluations.ended_progress([evaluation_id])

            # Repeating cancel finishes cancelling all rollout items, and a worker takes none.
            second = await client.post(f"{route}/cancel", headers=AUTH)
            assert second.status == 200, await second.text()
            body_after = await second.json()
            assert (body_after["state"], body_after["error"]) == ("failed", CANCELLED_ERROR)
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 4
            assert all(item.final and item.state == "failed" and item.error == CANCELLED_ERROR for item in items)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]) is None
            with dispatcher.lifecycle.access.locked("s") as current:
                saved = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
            assert saved["cancelled"] == 4

            # Repeating cancel after retention prunes the rollouts preserves the saved ended progress.
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == ()
            third = await client.post(f"{route}/cancel", headers=AUTH)
            assert third.status == 200, await third.text()
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1] == saved

    asyncio.run(run())


def test_a_repeated_cancel_after_partial_retention_preserves_saved_progress(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    real_cancel_items = queue.cancel_items
    fail_next = False

    def fail_once(queue_name: str, item_ids: Sequence[str], error: str) -> int:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("coordination database refused cancel_items")
        return real_cancel_items(queue_name, item_ids, error)

    monkeypatch.setattr(queue, "cancel_items", fail_once)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            await open_items(queue, 4)

            # Finish one rollout early with a score so its end time precedes the remaining cancellations.
            early = await taken(queue)
            queue.finish(EVALUATIONS_QUEUE, early.id, "w", {"score": RolloutScore(1.0).to_json()})
            early_after = queue.read(EVALUATIONS_QUEUE, early.id)
            assert early_after is not None and early_after.ended_at is not None
            early_ended_at = early_after.ended_at

            # First cancel stores failed/cancelled, then fails while cancelling the remaining rollout items.
            nonlocal fail_next
            fail_next = True
            first = await client.post(f"{route}/cancel", headers=AUTH)
            assert first.status == 500

            # Second cancel runs much later, ends the remaining three rollouts, and saves complete progress.
            monkeypatch.setattr(queue.database, "current_time", lambda: early_ended_at + 10.0)
            second = await client.post(f"{route}/cancel", headers=AUTH)
            assert second.status == 200, await second.text()
            with dispatcher.lifecycle.access.locked("s") as current:
                saved = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
            assert saved is not None
            assert (saved["scored"], saved["cancelled"], saved["mean_score"]) == (1, 3, 1.0)

            # Retention removes only the earlier scored rollout; the three cancelled rollouts remain.
            queue.maintenance.delete_final(finished_before=early_ended_at + 1.0)
            remaining = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(remaining) == 3
            assert all(item.id != early.id for item in remaining)

            # Repeating cancel while only some items remain preserves the complete saved progress.
            third = await client.post(f"{route}/cancel", headers=AUTH)
            assert third.status == 200, await third.text()
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1] == saved
            status = await (await client.get(route, headers=AUTH)).json()
            assert (status["progress"]["scored"], status["progress"]["cancelled"]) == (1, 3)
            assert status["progress"]["mean_score"] == 1.0

    asyncio.run(run())


def test_a_repeated_cancel_after_retention_expires_finishes_cleanup_without_saving_partial_progress(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    real_cancel_items = queue.cancel_items
    fail_next = False

    def fail_once(queue_name: str, item_ids: Sequence[str], error: str) -> int:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("coordination database refused cancel_items")
        return real_cancel_items(queue_name, item_ids, error)

    monkeypatch.setattr(queue, "cancel_items", fail_once)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            await open_items(queue, 4)

            early = await taken(queue)
            queue.finish(EVALUATIONS_QUEUE, early.id, "w", {"score": RolloutScore(1.0).to_json()})
            early_after = queue.read(EVALUATIONS_QUEUE, early.id)
            assert early_after is not None and early_after.ended_at is not None
            early_ended_at = early_after.ended_at

            # First cancel stores failed/cancelled, then fails before cancelling siblings or saving progress.
            nonlocal fail_next
            fail_next = True
            first = await client.post(f"{route}/cancel", headers=AUTH)
            assert first.status == 500
            with dispatcher.lifecycle.access.locked("s") as current:
                stored = current.store.evaluations.read(evaluation_id)
                assert stored is not None and stored.finished_at is not None
                assert evaluation_id not in current.store.evaluations.ended_progress([evaluation_id])
            finished_at = stored.finished_at

            # Retention removes the scored rollout while the remaining three rollouts are still open.
            queue.maintenance.delete_final(finished_before=early_ended_at + 1.0)
            remaining = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(remaining) == 3
            assert all(item.id != early.id and not item.final for item in remaining)

            # Second cancel arrives after retention expired: cleanup finishes, no incomplete snapshot is saved.
            monkeypatch.setattr(
                "reef.control.evaluations.results.time",
                SimpleNamespace(time=lambda: finished_at + evaluations.results.work_retention_seconds + 1.0),
            )
            second = await client.post(f"{route}/cancel", headers=AUTH)
            assert second.status == 200, await second.text()
            body_after = await second.json()
            assert (body_after["state"], body_after["error"]) == ("failed", CANCELLED_ERROR)
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert len(items) == 3
            assert all(item.final and item.state == "failed" and item.error == CANCELLED_ERROR for item in items)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]) is None
            with dispatcher.lifecycle.access.locked("s") as current:
                assert evaluation_id not in current.store.evaluations.ended_progress([evaluation_id])

            evaluations.results.settle("s", evaluation_id)
            with dispatcher.lifecycle.access.locked("s") as current:
                assert evaluation_id not in current.store.evaluations.ended_progress([evaluation_id])

    asyncio.run(run())


def test_a_repeated_cancel_also_cancels_open_template_and_preparation_items(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reef.core.work.evaluation import TASK_TEMPLATE_KIND, preparation_id, rollout_item_id, template_item_id
    from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    real_cancel_items = queue.cancel_items
    fail_next = False

    def fail_once(queue_name: str, item_ids: Sequence[str], error: str) -> int:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("coordination database refused cancel_items")
        return real_cancel_items(queue_name, item_ids, error)

    monkeypatch.setattr(queue, "cancel_items", fail_once)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            await open_items(queue, 1)

            # Seed an open template item for the evaluation.
            template_id = template_item_id(evaluation_id, 0)
            queue.append(
                NewWork(EVALUATIONS_QUEUE, template_id, "s", TASK_TEMPLATE_KIND, {"evaluation_id": evaluation_id})
            )
            prep_id = preparation_id(evaluation_id)

            nonlocal fail_next
            fail_next = True
            first = await client.post(f"{route}/cancel", headers=AUTH)
            assert first.status == 500
            # Simulate a partial failure that also left the preparation item queued (held back from the live worker).
            queue.append(
                NewWork(
                    SERVING_QUEUE,
                    prep_id,
                    "s",
                    SERVE_ARTIFACT_KIND,
                    {"evaluation_id": evaluation_id},
                    available_at=queue.current_time() + 3600,
                )
            )

            second = await client.post(f"{route}/cancel", headers=AUTH)
            assert second.status == 200, await second.text()
            body_after = await second.json()
            assert (body_after["state"], body_after["error"]) == ("failed", CANCELLED_ERROR)

            prep_after = queue.read(SERVING_QUEUE, prep_id)
            assert prep_after is not None and prep_after.final and prep_after.error == CANCELLED_ERROR
            items = queue.items(EVALUATIONS_QUEUE, scenario="s")
            assert {item.id for item in items} == {rollout_item_id(evaluation_id, 0, 0), template_id}
            assert all(item.final and item.state == "failed" and item.error == CANCELLED_ERROR for item in items)
            assert queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND]) is None

    asyncio.run(run())


def test_a_retry_runs_the_failed_rollouts_and_a_resume_runs_the_cancelled_and_unstarted_ones(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reads of every rollout take the calls of the evaluation in one pass, as for a large evaluation.
    monkeypatch.setattr("reef.control.evaluation_reads.SINGLE_ROLLOUT_READS", 0)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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
                dispatcher.lifecycle.candidates.add_evaluation_call("s", accepted["evaluation_id"], artifact_id, call)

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


def test_http_retry_accepts_expected_attempts_and_rejects_invalid_values(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            evaluation_id = accepted["evaluation_id"]
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            selected = await taken(queue)
            peer = await taken(queue)
            queue.fail(EVALUATIONS_QUEUE, selected.id, "w", "provider unavailable", retryable=False)
            queue.fail(EVALUATIONS_QUEUE, peer.id, "w", "provider unavailable", retryable=False)
            await finished(client, evaluation_id)
            before = queue.items(EVALUATIONS_QUEUE, scenario="s")

            for invalid in ({}, {selected.id: -1}, {selected.id: True}, [selected.id], "not-a-dict", 1):
                refused = await client.post(f"{route}/retry", headers=AUTH, json={"expected_attempts": invalid})
                assert refused.status == 400, invalid
                error = await refused.json()
                assert error["error"]["code"] == "invalid_request"
                assert error["error"]["retryable"] is False
                assert error["request_id"]
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before

            for invalid_id in (None, "", " ", 42, "x" * 257):
                refused = await client.post(f"{route}/retry", headers=AUTH, json={"operation_id": invalid_id})
                assert refused.status == 400
            expected = {selected.id: selected.attempt_count}
            keyed = {"expected_attempts": expected, "operation_id": "retry/once"}
            retried = await client.post(f"{route}/retry", headers=AUTH, json=keyed)
            assert retried.status == 202, await retried.text()
            assert (await retried.json())["state"] == "running"
            unchanged_peer = queue.read(EVALUATIONS_QUEUE, peer.id)
            assert unchanged_peer is not None
            assert (unchanged_peer.state, unchanged_peer.attempt_count) == ("failed", 1)

            replacement = await taken(queue)
            assert (replacement.id, replacement.attempt_count) == (selected.id, 2)
            queue.fail(EVALUATIONS_QUEUE, replacement.id, "w", "failed again", retryable=False)
            settled_evaluation = await finished(client, evaluation_id)
            settled = queue.items(EVALUATIONS_QUEUE, scenario="s")

            replayed = await client.post(f"{route}/retry", headers=AUTH, json={"expected_attempts": expected})
            assert replayed.status == 202, await replayed.text()
            assert (await replayed.json())["state"] == settled_evaluation["state"]
            assert (await client.post(f"{route}/retry", headers=AUTH, json=keyed)).status == 202
            changed = {**keyed, "max_concurrent_rollouts": 2}
            assert (await client.post(f"{route}/retry", headers=AUTH, json=changed)).status == 409
            conflict = await client.post(f"{route}/resume", headers=AUTH, json={"operation_id": "retry/once"})
            assert conflict.status == 409
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == settled

    asyncio.run(run())


@pytest.mark.parametrize("limit", [3, None])
def test_a_resume_can_change_max_concurrent_rollouts(dispatcher_stack, tmp_path: Path, limit: int | None) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    def not_final() -> list[WorkItem]:
        return [item for item in queue.items(EVALUATIONS_QUEUE, scenario="s") if not item.final]

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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
            await open_items(queue, 1)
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
            await open_items(queue, running)
            for value in (1.0, 0.0, 1.0, 1.0):
                item = await taken(queue)
                assert len(not_final()) <= running
                queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(value).to_json()})
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 0.75)
            assert answer["request"]["max_concurrent_rollouts"] == limit

    asyncio.run(run())


# Fixes: 5d20f4d3a
@settings(max_examples=3, deadline=None)
@given(st.integers(1, 8))
@example(1)
@example(2)
def test_a_retry_of_an_evaluation_that_too_many_failures_stopped_runs_on(retry_prefix) -> None:
    with (
        TemporaryDirectory() as directory,
        ExitStack() as dispatcher_stack,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        tmp_path = Path(directory)
        extra_per_task = (retry_prefix + 1) // 2
        dispatcher = dispatcher_stack.enter_context(
            dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        )
        evaluations = assemble_evaluations(dispatcher)
        queue = dispatcher.coordination.work_queue
        access = dispatcher.lifecycle.access
        queue_retry, locked = queue.retry, access.locked
        settling_threads: set[int] = set()
        at_lock = threading.Event()

        def observed_lock(scenario: str, **options):
            if threading.get_ident() in settling_threads:
                at_lock.set()
            return locked(scenario, **options)

        def settle(evaluation_id: str) -> None:
            settling_threads.add(threading.get_ident())
            evaluations.results.settle("s", evaluation_id)

        async def run() -> None:
            server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
            async with TestClient(server) as client:
                artifact_id = await created(client, tmp_path, "add", "sort")
                body = {
                    "artifact_id": artifact_id,
                    "harness": {"name": "terminus-2"},
                    # Even after the retry prefix, enough failures remain for a second stop.
                    "rollouts_per_task": FAILURE_CHECK_ROLLOUTS // 2 + extra_per_task,
                    "max_failed_fraction": 0.5,
                }
                accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
                route = f"/reef/scenarios/s/evaluations/{accepted['evaluation_id']}"
                with locked("s"):
                    # No settle runs meanwhile, so the stop cancels no rollout.
                    for _ in range(FAILURE_CHECK_ROLLOUTS + 2 * extra_per_task):
                        item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
                        queue.fail(EVALUATIONS_QUEUE, item.id, "w", "the sandbox refused the task", retryable=False)
                stopped = await finished(client, accepted["evaluation_id"])
                assert (stopped["state"], stopped["progress"]["cancelled"]) == ("failed", 0)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    settlements: list[Future[None]] = []
                    retried = []

                    def retry_beside_a_settle(
                        queue_name: str, item_id: str, *args: object, **kwargs: object
                    ) -> WorkItem | None:
                        # A settle starts while a prefix is queued again and the others are still failed.
                        item = queue_retry(queue_name, item_id, *args, **kwargs)
                        retried.append(item_id)
                        if len(retried) == retry_prefix:
                            settlements.append(pool.submit(settle, accepted["evaluation_id"]))
                            assert at_lock.wait(30), "the settle did not reach the scenario lock"
                        return item

                    monkeypatch.setattr(access, "locked", observed_lock)
                    monkeypatch.setattr(queue, "retry", retry_beside_a_settle)
                    assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
                    await asyncio.wrap_future(settlements[0])
                answer = await (await client.get(route, headers=AUTH)).json()
                assert (answer["state"], answer["error"]) == ("running", None)
                items = queue.items(EVALUATIONS_QUEUE, scenario="s")
                assert len(retried) == len(set(retried)) == len(items) == FAILURE_CHECK_ROLLOUTS + 2 * extra_per_task
                assert {item.state for item in items} == {"queued"}

        asyncio.run(run())


def test_after_a_failure_stop_a_retry_runs_the_failed_rollouts_and_a_resume_the_stopped_ones(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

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
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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
            with dispatcher.lifecycle.access.locked("s") as current:
                assert current.store.evaluations.read(accepted["evaluation_id"]).stop_reason == "failure_stop"
            assert (answer["progress"]["scored"], answer["progress"]["cancelled"]) == (10, 2)

            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            ended_all(None)
            answer = await finished(client, accepted["evaluation_id"])
            assert (answer["state"], answer["mean_score"]) == ("finished", 1.0)

    asyncio.run(run())


# Fixes: b044f8bf8, ae78ba82d, 689242c48
@settings(max_examples=3, deadline=None)
@given(st.integers(6, 9), st.booleans())
@example(6, True)
@example(6, False)
@example(8, False)
def test_retry_after_a_failure_stop_leaves_unstarted_rollouts_for_resume(per_task, expire_completed) -> None:
    with TemporaryDirectory() as directory, ExitStack() as dispatcher_stack:
        tmp_path = Path(directory)
        pending = 2 * per_task - FAILURE_CHECK_ROLLOUTS
        dispatcher = dispatcher_stack.enter_context(
            dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        )
        queue = dispatcher.coordination.work_queue

        async def run() -> None:
            server = TestServer(create_app(dispatcher, tokens=TOKEN))
            async with TestClient(server) as client:
                artifact_id = await created(client, tmp_path, "add", "sort")
                body = {
                    "artifact_id": artifact_id,
                    "harness": {"name": "terminus-2"},
                    "rollouts_per_task": per_task,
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
                    # and no rollout runs on (issue #1888). The results thread can do so before the rollout finishes.
                    item = await taken(queue)
                    queue.maintenance.delete_final(finished_before=cutoff)
                    with contextlib.suppress(WorkLeaseLostError):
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

                async def failed_evaluation() -> dict[str, Any] | None:
                    answer = await (await client.get(route, headers=AUTH)).json()
                    assert {item.id for item in queue.items(EVALUATIONS_QUEUE, scenario="s")} == retained
                    return answer if answer["state"] == "failed" else None

                settled = await async_wait_for_value(failed_evaluation)
                assert settled["error"] == f"too many rollouts failed: {pending} unstarted rollouts wait for a resume"
                assert (settled["progress"]["scored"], settled["progress"]["cancelled"]) == (len(retained), 0)
                assert (settled["progress"]["total"], settled["progress"]["ended"]) == (2 * per_task, len(retained))

                assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
                for _ in range(pending):
                    item = await taken(queue)
                    assert item.id not in failed_ids and item.attempt_count == 1
                    queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
                complete = await finished(client, evaluation_id)
                assert (complete["state"], complete["mean_score"]) == ("finished", 1.0)

        asyncio.run(run())


@pytest.mark.integration
def test_max_failed_fraction_stops_an_evaluation_when_402_refusals_are_followed_by_auxiliary_calls(
    dispatcher_stack,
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
                "max_failed_fraction": 0.5,
            }
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            answer = await finished(client, accepted["evaluation_id"])
            assert answer["state"] == "failed"
            assert answer["error"] == "too many rollouts failed: 10 of 10 ended (100%), over the limit of 50%"
            assert "stop_reason" not in answer, "the reason is not in the HTTP answer"
            with dispatcher.lifecycle.access.locked("s") as current:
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


@pytest.mark.integration
def test_a_model_artifact_is_evaluated_with_a_harness_tree_from_an_artifact_item(
    dispatcher_stack, tmp_path: Path
) -> None:
    runtime = ArtifactRuntime()
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(runtime)))
    lab = TreeCallingLab(tmp_path / "logs")
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
            worker_id="trees",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )

    async def run() -> None:
        evaluations = assemble_evaluations(dispatcher)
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
            (tmp_path / "tree" / "reef-deps.json").write_text('{"deps":["rg"]}')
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
            [stored_rollout] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            [read_rollout] = evaluations.reads.rollouts(answer["evaluation_id"], "s", payload=False)
            assert stored_rollout.payload["tree"] is not None
            assert read_rollout == replace(stored_rollout, payload={})

        assert answer["state"] == "finished", answer
        assert answer["request"]["harness"] == harness
        assert lab.agent is not None and lab.agent.deps == ("rg",)
        assert "reef-deps.json" not in lab.rendered
        assert lab.agent.extra_env["TASK_MODE"] == "fast", "the agent's commands get the env"
        assert '"maxTokens": 8192' in lab.rendered["pi-agent/models.json"], "the env sets the binding's reply budget"
        assert json.loads(lab.rendered["plugin/settings.json"]) == {"defaultTools": []}, "the config merges in"
        evaluation = answer["policy_evaluation"]
        assert evaluation["harness"]["base"] == "pi"
        assert json.loads(evaluation["harness"]["plugin"]["reef-deps.json"]) == {"deps": ["rg"]}
        assert evaluation["scores"] == [{"task": "add", "scores": [1.0]}]
        assert runtime.handler.artifact_ids == [artifact_id]
        rendered = "".join(lab.rendered.values())
        assert "Call {model} once." in rendered, "the runner fills no placeholder in the tree's own text"
        assert "http://127.0.0.1:" in rendered, "the rendered binding names the address of the capture proxy"
        assert "127.0.0.1" not in json.dumps(evaluation["harness"]["plugin"]), "the result keeps no endpoint"

    asyncio.run(run())


@pytest.mark.integration
def test_a_harbor_package_requires_a_catalog(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse packages on a deployment without releases, even with an adapter."""
    monkeypatch.delenv("REEF_HARBOR_RELEASES", raising=False)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, ModelCallingLab({"add": 1.0}))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            store = dispatcher.data.require_store()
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
@pytest.mark.parametrize("deps", [False, True])
def test_an_uploaded_harbor_item_uses_the_existing_agent_rollout(dispatcher_stack, tmp_path: Path, deps: bool) -> None:
    """Keep the item in the request and snapshot its bound config in the rollout, without a tree."""
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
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
            dispatcher.data.require_store().create("s", [item])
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
            if deps:
                manifest = root / "reef-deps.json"
                manifest.write_text('{"deps":["../rg"]}')
                refused = await client.post(route, headers=AUTH, json=body)
                assert refused.status == 400 and "command names" in await refused.text()
                manifest.write_text('{"deps":["rg"]}')
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            profile.unlink()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["request"]["harness"] == body["harness"]
            policy = answer["policy_evaluation"]["harness"]
            assert policy["base"] == "terminus-2"
            if deps:
                assert json.loads(policy["plugin"]["reef-deps.json"]) == {"deps": ["rg"]}
            else:
                assert policy["plugin"] == {}
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            assert row.payload.get("tree") is None
            if deps:
                assert row.payload["agent"]["import_path"].endswith(":Terminus2WithDeps")
                assert row.payload["agent"]["kwargs"]["deps"] == ["rg"]
            else:
                assert row.payload["agent"]["name"] == "terminus-2"
            assert row.payload["agent"]["kwargs"]["max_turns"] == 7
            assert row.payload["agent"]["kwargs"]["api_base"] == "{base_url}/v1"

    asyncio.run(run())


@pytest.mark.integration
def test_a_tree_in_a_remote_environment_bridges_its_container_to_the_proxy(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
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
def test_an_artifact_item_that_cannot_run_is_refused_before_any_rollout(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    tree = harness_tree(tmp_path / "tree")
    refused_items = (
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
        ({"owner": "stranger"}, "stores no item"),
    )

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})
            for options, reason in refused_items:
                stored = {key: value for key, value in options.items() if key not in ("env", "config")}
                overrides = {key: value for key, value in options.items() if key in ("env", "config")}
                item_id = tree_item(dispatcher, **{"uri": tree, **stored})
                body = {"artifact_id": artifact_id, "harness": {"item": item_id, **overrides}}
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                assert (response.status, reason in await response.text()) == (400, True), options
            assert dispatcher.coordination.work_queue.items(EVALUATIONS_QUEUE, scenario="s") == ()

            settings = {"artifact_evaluation": {"harness": {"item": tree_item(dispatcher, tree)}}}
            response = await client.post("/reef/scenarios/s/update", headers=AUTH, json=settings)
            assert response.status == 400 and "not an artifact item" in await response.text()

    asyncio.run(run())


@pytest.mark.integration
def test_evaluation_admission_selects_adapter_dialect_from_multi_protocol_runtime(
    dispatcher_stack, tmp_path: Path
) -> None:
    from reef.control.evaluations.admission import select_adapter_api
    from reef.harness.adapters import get_adapter

    assert select_adapter_api(get_adapter("pi"), ("openai", "responses", "anthropic")) == "openai"
    assert select_adapter_api(get_adapter("claude"), ("openai", "responses", "anthropic")) == "anthropic"
    assert select_adapter_api(get_adapter("codex"), ("openai", "responses", "anthropic")) == "responses"
    with pytest.raises(ValueError, match="cannot call this runtime's API dialect"):
        select_adapter_api(get_adapter("claude"), ("openai", "responses"))

    class MultiApiArtifactRuntime(ArtifactRuntime):
        @property
        def apis(self) -> tuple[str, ...]:
            return ("openai", "responses", "anthropic")

    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, live=served_weights_live(MultiApiArtifactRuntime()))
    )
    evaluations = assemble_evaluations(dispatcher)

    async def run() -> None:
        server, _ = evaluating_server(dispatcher, TreeCallingLab(tmp_path / "logs"))
        async with TestClient(server) as client:
            await created(client, tmp_path, "add")
            await client.post("/reef/scenarios", headers=AUTH, json={"name": "other", "owner": "s"})

            claude_dir = tmp_path / "claude-tree"
            claude_dir.mkdir()
            (claude_dir / "rules.md").write_text("Follow the task.\n", encoding="utf-8")
            codex_dir = tmp_path / "codex-tree"
            (codex_dir / "skills" / "demo").mkdir(parents=True)
            (codex_dir / "skills" / "demo" / "SKILL.md").write_text("# Demo\nFollow the task.\n", encoding="utf-8")

            claude_item = tree_item(dispatcher, f"file://{claude_dir}/", adapter="claude")
            codex_item = tree_item(dispatcher, f"file://{codex_dir}/", adapter="codex")
            pi_item = tree_item(dispatcher, harness_tree(tmp_path / "pi-tree"), adapter="pi")

            supported = ("openai", "responses", "anthropic")
            claude_harness = evaluations.admission.item_harness("s", claude_item, supported, {}, {}, "docker")
            codex_harness = evaluations.admission.item_harness("s", codex_item, supported, {}, {}, "docker")
            pi_harness = evaluations.admission.item_harness("s", pi_item, supported, {}, {}, "docker")
            assert claude_harness.api == "anthropic"
            assert codex_harness.api == "responses"
            assert pi_harness.api == "openai"

    asyncio.run(run())


def test_retention_after_read_preserves_legacy_rollout_names_and_scores(tmp_path: Path, monkeypatch) -> None:
    dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
    try:
        dispatcher.lifecycle.registry.get_or_create("s", allow_implicit_creation=True)
        results = assemble_evaluations(dispatcher).results
        queue = dispatcher.coordination.work_queue
        request = ArtifactEvaluationRequest("a1", "weights", harness={"name": "terminus-2"})
        with dispatcher.lifecycle.access.locked("s") as current:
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
        caller_thread = threading.get_ident()
        expired = False

        def expire_after_read(*args, **kwargs):
            nonlocal expired
            rows = items(*args, **kwargs)
            queue_name = args[0] if args else kwargs.get("queue")
            if (
                not expired
                and threading.get_ident() == caller_thread
                and queue_name == EVALUATIONS_QUEUE
                and kwargs.get("kind") == EVALUATION_ROLLOUT_KIND
                and rows
            ):
                expired = True
                queue.maintenance.delete_final(finished_before=time.time() + 1)
            return rows

        monkeypatch.setattr(queue, "items", expire_after_read)
        results.settle("s", "eval")
        assert expired is True
        with dispatcher.lifecycle.access.locked("s") as current:
            store = current.store.evaluations
            ended = store.read("eval")
            result = ended.result
            assert result.scores.to_json() == [{"task": "add", "scores": [0.0]}, {"task": "sort", "scores": [1.0]}]
            # A writer that used the absent task list as its denominator saved zero.
            store.keep_ended_progress("eval", ended.finished_at, {"total": 0, "scored": 2, "benchmarks": []})
        progress = results.reads.status_json("s", [ended])[0]["progress"]
        assert (progress["total"], progress["scored"], progress["scored_share"]) == (2, 2, 1.0)
    finally:
        dispatcher.close()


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


def test_the_end_of_an_evaluation_keeps_its_progress_and_a_list_reads_no_rollout_after_it(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads

    def kept(evaluation_id: str) -> dict[str, object]:
        with dispatcher.lifecycle.access.locked("s") as current:
            return {
                key: progress
                for key, (_, progress) in current.store.evaluations.ended_progress([evaluation_id]).items()
            }

    def counted(service: EvaluationReads) -> list[str]:
        reads: list[str] = []
        read_rollouts = service.rollouts

        def counted_rollouts(evaluation_id: str, scenario: str, *, payload: bool = True) -> tuple[WorkItem, ...]:
            reads.append(evaluation_id)
            return read_rollouts(evaluation_id, scenario, payload=payload)

        monkeypatch.setattr(service, "rollouts", counted_rollouts)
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
            await async_wait_until(lambda: evaluation_reads.get("s", first).state == "finished")
            progress = kept(first)[first]
            assert (progress["total"], progress["scored"], progress["mean_score"]) == (2, 2, 1.0)
            ended = await finished(client, first)
            assert ended["progress"]["scored"] == 2

            # The lists of this process read no rollout of the ended evaluation.
            reads = counted(evaluation_reads)
            for _ in range(2):
                listed = (await (await client.get(route, headers=AUTH)).json())["evaluations"]
                assert listed[0]["progress"] == ended["progress"]
            assert reads == []
            # A process that starts later has no progress in memory: the store gives the progress that was kept.
            stored = evaluation_reads.get("s", first)
            later = EvaluationReads(dispatcher.settings, dispatcher.data.queue, dispatcher.data.store)
            later_reads = counted(later)
            assert later.status_json("s", [stored])[0]["progress"] == ended["progress"]
            assert later_reads == []

            # A cancel ends the rollouts, then keeps the progress with them as cancelled.
            second = (await (await client.post(route, headers=AUTH, json=body)).json())["evaluation_id"]
            assert (await client.post(f"{route}/{second}/cancel", headers=AUTH)).status == 200
            assert kept(second)[second]["cancelled"] == 2

            # A retry or a resume gives a new end: the progress of the earlier end is not read.
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.keep_ended_progress(stored.evaluation_id, stored.finished_at + 1, {"total": 9})
                assert store.ended_progress([stored.evaluation_id]) == {
                    stored.evaluation_id: (stored.finished_at, progress)
                }
                store.reopen(stored.evaluation_id)
                assert store.ended_progress([stored.evaluation_id]) == {}

    asyncio.run(run())


def test_the_summary_list_reads_an_ended_evaluation_once(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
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


def test_ended_progress_keeps_nothing_while_a_rollout_has_not_ended(dispatcher_stack, tmp_path: Path) -> None:
    # A cancel stores the failed evaluation before it ends the rollouts; a reader in between sees a running rollout.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            item = queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND])
            with dispatcher.lifecycle.access.locked("s") as current:
                stored = current.store.evaluations.fail(accepted["evaluation_id"], error="x", finished_at=time.time())
            assert evaluation_reads.status_json("s", [stored])[0]["progress"]["scored"] == 0
            queue.finish(EVALUATIONS_QUEUE, item.id, "w", {"score": RolloutScore(1.0).to_json()})
            assert evaluation_reads.status_json("s", [stored])[0]["progress"]["scored"] == 1
            fresh = EvaluationReads(dispatcher.settings, queue, dispatcher.data.store)
            with dispatcher.lifecycle.access.locked("s") as current:
                store = current.store.evaluations
                store.reopen(stored.evaluation_id)
                later = store.fail(stored.evaluation_id, error="retry", finished_at=stored.finished_at + 1)
            assert fresh.status_json("s", [stored])[0]["progress"] is None
            assemble_evaluations(dispatcher).results.settle("s", stored.evaluation_id)
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert fresh.status_json("s", [later])[0]["progress"]["scored"] == 1

    asyncio.run(run())


def test_the_list_reads_an_ended_evaluation_without_rollouts_once(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The queue deletes the rollouts of an old evaluation, and an evaluation that fails at its start has none.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    reads: list[str] = []

    def no_rollouts(evaluation_id: str, scenario: str, *, payload: bool = True) -> tuple[WorkItem, ...]:
        reads.append(evaluation_id)
        return ()

    monkeypatch.setattr(evaluation_reads, "rollouts", no_rollouts)
    # An evaluation that runs asks the queue for the rollouts that changed since its last read.
    monkeypatch.setattr(
        evaluation_reads, "running_rollouts", lambda evaluation_id, scenario: no_rollouts(evaluation_id, scenario)
    )

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluations.results.close()
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}}
            accepted = await (await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)).json()
            running = evaluation_reads.get("s", accepted["evaluation_id"])
            with dispatcher.lifecycle.access.locked("s") as current:
                ended = current.store.evaluations.fail(running.evaluation_id, error="x", finished_at=time.time())
            for _ in range(2):
                assert evaluation_reads.status_json("s", [ended])[0]["progress"] is None
            assert reads == [ended.evaluation_id]
            # An evaluation that runs can get its rollouts later: each list reads them.
            for _ in range(2):
                assert evaluation_reads.status_json("s", [running])[0]["progress"] is None
            assert reads == [ended.evaluation_id] * 3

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


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(st.booleans(), min_size=0, max_size=6))
@example([])
@example([False, True, False])
def test_lease_and_progress_noise_never_settles_another_rollout_or_changes_settlement_order(
    updates: list[bool],
) -> None:
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
        dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        queue, results = dispatcher.coordination.work_queue, assemble_evaluations(dispatcher).results
        settled: list[str] = []
        drained = threading.Condition()
        drained_sequence = 0
        read_changes = queue.read_changes

        def observed_changes(queue_name: str, after_sequence: int, **options) -> tuple[WorkItem, ...]:
            nonlocal drained_sequence
            changes = read_changes(queue_name, after_sequence, **options)
            if queue_name == EVALUATIONS_QUEUE and not changes:
                # An empty read after this sequence shows that the results thread settled the changes before it.
                with drained:
                    drained_sequence = after_sequence
                    drained.notify_all()
            return changes

        monkeypatch.setattr(results, "settle", lambda scenario, evaluation_id: settled.append(evaluation_id))
        monkeypatch.setattr(queue, "read_changes", observed_changes)

        expected: list[str] = []

        def check(item: WorkItem | None, transition: str | None = None) -> None:
            assert item is not None
            if transition is not None:
                expected.append(transition)
            with drained:
                assert drained.wait_for(lambda: drained_sequence >= item.changed_sequence, timeout=30), item
            assert settled == expected

        results.open()
        try:
            for name in ("e1", "e2"):
                item_id = f"evaluation_rollout:{name}:00000:00000"
                check(
                    queue.append(
                        NewWork(EVALUATIONS_QUEUE, item_id, "s", EVALUATION_ROLLOUT_KIND, {"evaluation_id": name})
                    ),
                    name,
                )
                check(queue.take(EVALUATIONS_QUEUE, "w", [EVALUATION_ROLLOUT_KIND]), name)
                check(queue.extend_lease(EVALUATIONS_QUEUE, item_id, "w"))
                check(queue.append_progress(EVALUATIONS_QUEUE, item_id, "w", {"step": 1}, number=0))
                check(queue.start(EVALUATIONS_QUEUE, item_id, "w"), name)
                step = 1
                for renew in updates:
                    if renew:
                        check(queue.extend_lease(EVALUATIONS_QUEUE, item_id, "w"))
                    else:
                        check(queue.append_progress(EVALUATIONS_QUEUE, item_id, "w", {"step": step + 1}, number=step))
                        step += 1
            for name in ("e2", "e1"):
                item_id = f"evaluation_rollout:{name}:00000:00000"
                check(queue.finish(EVALUATIONS_QUEUE, item_id, "w", {"score": RolloutScore(1.0).to_json()}), name)
        finally:
            results.close()
            dispatcher.close()


def test_a_changed_rollout_of_a_deleted_scenario_is_no_failure(tmp_path: Path, caplog) -> None:
    dispatcher = dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
    try:
        evaluations = assemble_evaluations(dispatcher)
        with caplog.at_level(logging.ERROR, logger="reef.control.evaluations.results"):
            evaluations.results.settle_changed("deleted-scenario", "evaluation-1")
        assert caplog.records == []
    finally:
        dispatcher.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "sandbox, source, acp, compose",
    [
        # Each deployment runs a package with services and one without. The agent format depends on neither.
        ("docker", "catalog", True, True),
        ("docker", "catalog", True, False),
        ("docker", "workspace", False, True),
        ("docker", "workspace", True, False),
        ("e2b", "workspace", True, True),
        ("e2b", "workspace", True, False),
        ("modal", "catalog", False, True),
        ("modal", "catalog", True, False),
        ("modal", "workspace", True, True),
        ("modal", "workspace", True, False),
    ],
)
def test_harbor_package_evaluation(
    dispatcher_stack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    acp: bool,
    compose: bool,
    sandbox: str,
    source: str,
) -> None:
    """A ZIP resolves by content, the worker binds the model, and the evaluation receives the score."""
    import shutil
    import zipfile

    from reef.artifact.files import directory_checksum
    from reef.artifact.sources import ArtifactSources, FileReader
    from reef.evaluation.service.endpoints import LocalCandidateEndpoints
    from reef.evaluation.service.template_worker import TaskTemplateWorker
    from reef.harness.harbor.releases import PACKAGE, release_root, scope_of
    from tests.support import artifact_evaluations as support

    # Source CI has no Modal SDK. Exercise Harbor's provider class without constructing a cloud sandbox.
    if sandbox == "modal":
        monkeypatch.setattr(
            "reef.execution.sandbox.task_environment.HARBOR_MODAL_ENVIRONMENT",
            "harbor.environments.modal:ModalEnvironment",
        )
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", json.dumps({sandbox: source}))
    task = support.task_for("add", "record-1", 9000)
    task = replace(task, config={"verifier": {"environment_mode": "separate"}})
    monkeypatch.setattr(support, "task_for", lambda *args: task)
    releases = tmp_path / "releases"
    (releases / "runner").mkdir(parents=True)
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(releases))
    root = tmp_path / "app"
    root.mkdir()
    if source == "workspace":
        (root / "reef-deps.json").write_text('{"deps":["rg"]}')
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
    if compose:
        (root / "compose.yaml").write_text("services:\n  index:\n    image: index@sha256:" + "a" * 64)
    digest = directory_checksum(root)
    upload = tmp_path / "upload"
    upload.mkdir()
    with zipfile.ZipFile(upload / "add.harbor.zip", "w") as archive:
        for path in root.iterdir():
            archive.write(path, "add/" + path.name)

    class ApplicationLab(ModelCallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            environment = overrides["environment"]
            if sandbox == "e2b":
                assert environment["kwargs"]["builds_templates"] is False
            if source == "workspace":
                assert directory_checksum(release_root(scope_of("s"), digest, isolated=True)) == digest
            if sandbox == "modal":
                assert environment.get("kwargs", {}).get("offline_agent", False) is (not compose)
            if compose or sandbox == "docker":
                [path] = environment["extra_docker_compose"]
                overlay = json.loads(Path(path).read_text())
                assert overlay["networks"]["default"]["internal"]
                if compose:
                    assert overlay["services"]["index"]["read_only"]
            else:
                assert "extra_docker_compose" not in environment
            assert "harbor_application" not in environment.get("kwargs", {})
            if source == "workspace":
                assert agent["kwargs"]["deps"] == ["rg"]
            else:
                assert "deps" not in agent["kwargs"]
            if acp:
                assert agent["import_path"].endswith(":ReleaseAgent")
                assert agent["kwargs"]["release"] == digest
                agent = {"kwargs": {"api_base": agent["kwargs"]["capture_url"] + "/v1"}}
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))

    reads = []

    def authorized(reader, uri, owner):
        reads.append((uri, owner))
        return reader.open(uri)

    if sandbox == "e2b":
        monkeypatch.setenv("REEF_E2B_TRIAL_ENVIRONMENT", "harbor.environments.e2b:E2BEnvironment")
        dispatcher.workers.add(
            TaskTemplateWorker(
                dispatcher.coordination.work_queue,
                LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
                support.OwnerTemplates(),
                worker_id="templates",
            )
        )

    async def run() -> None:
        server, evaluations = evaluating_server(
            dispatcher,
            ApplicationLab({"add": 1.0}),
            task_sandbox_provider=sandbox,
            requires_prepared_templates=sandbox == "e2b",
            sources=ArtifactSources.from_setting(()),
        )
        async with TestClient(server) as client:
            artifact_id = await created(client, tmp_path, "add")
            item = NewItem(
                "upload-app",
                {"source_uri": upload.as_uri() + "/", "kind": "harness", "component": None},
                {"kind": "artifact", "harbor_package": {"services": 1, "deps_manifest": source == "workspace"}},
            )
            dispatcher.data.require_store().create("s", [item])
            route = "/reef/scenarios/s/evaluations"
            body = {"artifact_id": artifact_id, "harness": {"item": "upload-app"}}
            refused = await client.post(route, headers=AUTH, json=body)
            assert refused.status == 400, await refused.text()
            if source == "workspace":
                assert "does not authorize" in await refused.text()
                monkeypatch.setattr(FileReader, "open_harbor_package", authorized)
            else:
                assert "not approved" in await refused.text()
                shutil.copytree(root, releases / scope_of("s") / digest[7:])
            response = await client.post(route, headers=AUTH, json=body)
            assert response.status == 202, await response.text()
            answer = await finished(client, (await response.json())["evaluation_id"])
            assert answer["state"] == "finished", answer
            assert answer["policy_evaluation"]["scores"] == [{"task": "add", "scores": [1.0]}]
            [row] = evaluations.reads.rollouts(answer["evaluation_id"], "s")
            pin = {"digest": digest, "deps": ["rg"]} if source == "workspace" else digest
            files = answer["policy_evaluation"]["harness"]["plugin"]
            assert json.loads(files["release.json"]) == {"release": digest}
            if source == "workspace":
                assert json.loads(files["reef-deps.json"]) == {"deps": ["rg"]}
            else:
                assert "reef-deps.json" not in files
            expected = {"scope": scope_of("s"), "release": pin}
            if source == "workspace":
                expected["item"] = "upload-app"
                assert reads == [(upload.as_uri() + "/", "s")] * 2
            assert row.payload["agent"] == {"name": PACKAGE, "kwargs": expected}

    asyncio.run(run())

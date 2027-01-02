"""Retries, resumes and repeated cancels of artifact evaluations."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import CANCELLED_ERROR, ROLLOUTS_LOST_ERROR
from reef.control.evaluations.settlement.settlement import FAILURE_CHECK_ROLLOUTS
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactRuntime,
    PayloadReads,
    created,
    finished,
    open_items,
    taken,
)
from tests.support.polling import async_wait_for_value
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


async def start_four_rollouts(client: TestClient, tmp_path: Path, queue: WorkQueue) -> tuple[str, str]:
    artifact_id = await created(client, tmp_path, "add", "sort")
    body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "rollouts_per_task": 2}
    response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
    assert response.status == 202, await response.text()
    evaluation_id = (await response.json())["evaluation_id"]
    await open_items(queue, 4)
    return evaluation_id, f"/reef/scenarios/s/evaluations/{evaluation_id}"


async def interrupt_cancel(client: TestClient, route: str, queue: WorkQueue) -> None:
    """Fail the first queue write after the evaluation is marked cancelled, then restore the real queue."""
    interrupted = False

    def fail_once(queue_name: str, item_ids: Sequence[str], error: str, *, metadata: object = None) -> int:
        nonlocal interrupted
        interrupted = True
        patch.undo()
        raise RuntimeError("coordination database refused cancel_items")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(queue, "cancel_items", fail_once)
        response = await client.post(f"{route}/cancel", headers=AUTH)
        assert interrupted and response.status == 500, await response.text()


def test_the_next_settle_finishes_a_cancel_whose_queue_write_failed_and_a_repeated_cancel_keeps_its_progress(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluation_id, route = await start_four_rollouts(client, tmp_path, queue)

            # First cancel stores failed/cancelled, then fails while cancelling rollout items.
            await interrupt_cancel(client, route, queue)
            stored = await (await client.get(route, headers=AUTH)).json()
            assert (stored["state"], stored["error"]) == ("failed", CANCELLED_ERROR)

            # The next settle finishes the cancel, and a repeated cancel changes nothing.
            evaluations.results.settle("s", evaluation_id)
            assert all(item.final for item in queue.items(EVALUATIONS_QUEUE, scenario="s"))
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

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluation_id, route = await start_four_rollouts(client, tmp_path, queue)

            # Finish one rollout early with a score so its end time precedes the remaining cancellations.
            early = await taken(queue)
            queue.finish(EVALUATIONS_QUEUE, early.id, "w", {"score": RolloutScore(1.0).to_json()})
            early_after = queue.read(EVALUATIONS_QUEUE, early.id)
            assert early_after is not None and early_after.ended_at is not None
            early_ended_at = early_after.ended_at

            # Both cancels run much later. The dispatcher can finish the first one before the second one starts.
            monkeypatch.setattr(queue.database, "current_time", lambda: early_ended_at + 10.0)

            # First cancel stores failed/cancelled, then fails while cancelling the remaining rollout items.
            await interrupt_cancel(client, route, queue)

            # The second cancel ends the remaining three rollouts, and saves complete progress.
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

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))
        async with TestClient(server) as client:
            evaluation_id, route = await start_four_rollouts(client, tmp_path, queue)

            # This control settles nothing more, as one that stopped halfway through the cancel.
            evaluations.results.close()
            early = await taken(queue)
            queue.finish(EVALUATIONS_QUEUE, early.id, "w", {"score": RolloutScore(1.0).to_json()})
            early_after = queue.read(EVALUATIONS_QUEUE, early.id)
            assert early_after is not None and early_after.ended_at is not None
            early_ended_at = early_after.ended_at

            # First cancel stores failed/cancelled, then fails before cancelling siblings or saving progress.
            await interrupt_cancel(client, route, queue)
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
                "reef.control.evaluations.settlement.cleanup.time",
                SimpleNamespace(time=lambda: finished_at + evaluations.results.cleanup.work_retention_seconds + 1.0),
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


def test_a_repeated_cancel_also_cancels_open_template_and_preparation_items(dispatcher_stack, tmp_path: Path) -> None:
    from reef.core.work.evaluation import TASK_TEMPLATE_KIND, preparation_id, rollout_item_id, template_item_id
    from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE

    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue
    evaluations = assemble_evaluations(dispatcher)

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

            await interrupt_cancel(client, route, queue)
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
    monkeypatch.setattr("reef.control.evaluations.reads.reads.SINGLE_ROLLOUT_READS", 0)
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

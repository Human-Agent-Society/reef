"""Artifact evaluation rollouts that wait for sandbox capacity or the concurrency limit."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import CANCELLED_ERROR
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    item_position,
    rollout_item_id,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.protocol.evaluation.scores import RolloutScore
from tests.support.artifact_evaluations import AUTH, TOKEN, ArtifactRuntime, created, finished, taken
from tests.support.polling import WAIT_SECONDS
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def test_a_rollout_refused_for_capacity_lets_a_ready_sibling_run_and_runs_after_its_wait(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )
    worker.first_deferral_seconds = 1.0

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "large", "small")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            large = small = await taken(queue, "refused")
            deferrals = 0
            while small.id == large.id:
                # On a slow machine, the wait can end before the sibling is taken. A new refusal waits twice as long.
                large = small
                worker.defer(large, "waiting for sandbox capacity: no node has 12 vCPUs free")
                deferrals += 1
                wait_ends = queue.read(EVALUATIONS_QUEUE, large.id).available_at
                assert wait_ends >= large.started_at + worker.first_deferral_seconds
                # The refused rollout holds no place of the limit, so the ready sibling runs during its wait.
                evaluations.results.settle("s", evaluation_id)
                small = await taken(queue, "refused")
                assert small.id != large.id or time.time() >= wait_ends
            assert small.id == rollout_item_id(evaluation_id, 1, 0)
            assert queue.take(EVALUATIONS_QUEUE, "competing", [EVALUATION_ROLLOUT_KIND]) is None
            queue.finish(EVALUATIONS_QUEUE, small.id, "refused", {"score": RolloutScore(0.0).to_json()})
            evaluations.results.settle("s", evaluation_id)
            # No rollout changes when the wait ends: the results thread settles at that time by itself. The polls go on
            # during the wait, so that a take before its end fails here.
            again = queue.take(EVALUATIONS_QUEUE, "placed", [EVALUATION_ROLLOUT_KIND])
            while again is None:
                assert time.time() < wait_ends + WAIT_SECONDS, "the refused rollout does not come back"
                await asyncio.sleep(0.05)
                again = queue.take(EVALUATIONS_QUEUE, "placed", [EVALUATION_ROLLOUT_KIND])
            assert time.time() >= wait_ends
            assert (again.id, again.attempt_count, again.stopped_attempt_count) == (
                large.id,
                deferrals + 1,
                deferrals,
            )
            assert again.deferred_attempt_count == deferrals, "the wait keeps its deferral count"
            queue.finish(EVALUATIONS_QUEUE, again.id, "placed", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["mean_score"]) == ("finished", 0.5)

    asyncio.run(run())


def test_a_cancel_that_races_a_park_ends_the_parked_rollout_as_cancelled(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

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
    dispatcher_stack,
    tmp_path: Path,
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # Both rollouts find no capacity and wait, then a cancel ends them.
            for _ in range(2):
                worker.defer(await taken(queue, "refused"), "waiting for sandbox capacity: full")
            evaluations.cancel("s", evaluation_id)
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/resume", headers=AUTH)).status == 202
            # The limit queues one at once; the other waits for it, and both start their waits from the first.
            first = await taken(queue, "refused")
            assert first.deferred_attempt_count == 0
            queue.finish(EVALUATIONS_QUEUE, first.id, "refused", {"score": RolloutScore(1.0).to_json()})
            second = await taken(queue, "refused")
            assert second.id != first.id and second.deferred_attempt_count == 0

    asyncio.run(run())


def test_a_retry_after_a_cancel_that_found_a_parked_rollout_ends_as_cancelled(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="w")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            artifact_id = await created(client, tmp_path, "add", "sort")
            body = {"artifact_id": artifact_id, "harness": {"name": "terminus-2"}, "max_concurrent_rollouts": 1}
            evaluation_id = evaluations.start("s", body).evaluation_id
            # The first rollout fails; the second finds no capacity and waits. Then a client cancels.
            first = await taken(queue)
            queue.fail(EVALUATIONS_QUEUE, first.id, "w", "boom", retryable=False)
            second = await taken(queue)
            worker.defer(second, "waiting for sandbox capacity: full")
            cancelled = evaluations.cancel("s", evaluation_id)
            assert (cancelled.error, cancelled.stop_reason) == (CANCELLED_ERROR, "cancelled")
            parked = queue.read(EVALUATIONS_QUEUE, second.id)
            assert (parked.error, parked.metadata[RETRY_WAIT_METADATA]) == (CANCELLED_ERROR, False)
            # A retry runs the failed rollout; the evaluation ends again as the cancel ended it.
            route = f"/reef/scenarios/s/evaluations/{evaluation_id}"
            assert (await client.post(f"{route}/retry", headers=AUTH)).status == 202
            again = await taken(queue)
            assert again.id == first.id
            queue.finish(EVALUATIONS_QUEUE, again.id, "w", {"score": RolloutScore(1.0).to_json()})
            ended = await finished(client, evaluation_id)
            assert (ended["state"], ended["error"]) == ("failed", CANCELLED_ERROR)

    asyncio.run(run())


def test_a_cancel_and_a_resume_right_after_a_park_leave_the_resumed_rollout_queued(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    worker = EvaluationRolloutWorker(
        queue, LocalCandidateEndpoints(dispatcher.lifecycle.candidates), worker_id="refused"
    )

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
                evaluations.run_again("s", evaluation_id, "resume")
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


def test_rollouts_refused_for_capacity_never_exceed_the_limit_with_concurrent_workers(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue
    endpoints = LocalCandidateEndpoints(dispatcher.lifecycle.candidates)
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


@pytest.mark.parametrize("fixed_selection", [False, True])
def test_a_retry_keeps_max_concurrent_rollouts_and_queues_the_others_as_rollouts_end(
    dispatcher_stack, tmp_path: Path, fixed_selection: bool
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def taken_under_the_limit() -> WorkItem:
        item = await taken(queue)
        assert sum(not other.final for other in queue.items(EVALUATIONS_QUEUE, scenario="s")) <= 2
        return item

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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
                evaluations = assemble_evaluations(dispatcher)
                evaluations.run_again("s", accepted["evaluation_id"], "retry", expected_attempts=expected)
                before = queue.items(EVALUATIONS_QUEUE, scenario="s")
                evaluations.run_again("s", accepted["evaluation_id"], "retry", expected_attempts=expected)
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

"""Retries of an artifact evaluation's rollouts, and the work items that it keeps or loses."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.evaluations.progress import ROLLOUTS_LOST_ERROR
from reef.control.evaluations.reruns.retries import RetrySelectionConflictError
from reef.control.workers import work_retention
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    rollout_item_id,
)
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.scenario.evaluations import EvaluationStateConflictError
from tests.support.artifact_evaluations import AUTH, TOKEN, ArtifactRuntime, created, finished, taken
from tests.support.runtime_stubs import served_weights_live
from tests.support.trajectory_uploads import dispatcher_for


def test_a_retry_runs_the_rollouts_without_a_score_again_and_ends_the_evaluation_again(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        # No worker runs: the test takes each rollout and ends it.
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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


def test_a_retry_with_timed_out_runs_the_timed_out_rollouts_again_and_replaces_their_scores(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        server = TestServer(create_app(dispatcher, tokens=TOKEN))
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


def test_retry_expected_attempts_keeps_peers_and_does_not_repeat_later_failures(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    queue = dispatcher.coordination.work_queue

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
            retried = evaluations.run_again("s", evaluation_id, "retry", expected_attempts=expected)
            assert retried.evaluation_id == evaluation_id
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            attempt = queue.take(EVALUATIONS_QUEUE, "replacement", [EVALUATION_ROLLOUT_KIND])
            assert attempt.id == failed.id
            queue.fail(EVALUATIONS_QUEUE, attempt.id, "replacement", "failed again", retryable=False)
            queue.fail(EVALUATIONS_QUEUE, peer.id, "peer", "a later failure", retryable=False)
            before = queue.items(EVALUATIONS_QUEUE, scenario="s")
            evaluations.run_again("s", evaluation_id, "retry", expected_attempts=expected)
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before
            with pytest.raises(ValueError):
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={"other-evaluation:0:0": 1})
            assert queue.items(EVALUATIONS_QUEUE, scenario="s") == before

    asyncio.run(run())


def test_retry_refuses_a_pruned_attempt_before_changing_a_running_evaluation(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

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
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={never_added: 1})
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
                evaluations.run_again(
                    "s", evaluation_id, "retry", {"max_concurrent_rollouts": 2}, expected_attempts=expected
                )
            # Bad selections stay plain value errors: an ID out of the evaluation's range, a count above the stored
            # count, and a count of 0 for a rollout that the queue does not hold.
            for selection in (
                {rollout_item_id(evaluation_id, 0, 1): 1},
                {peer.id: peer.attempt_count + 1},
                {first.id: 0},
            ):
                with pytest.raises(ValueError) as refusal:
                    evaluations.run_again("s", evaluation_id, "retry", expected_attempts=selection)
                assert not isinstance(refusal.value, EvaluationStateConflictError)
            assert evaluation_reads.get("s", evaluation_id) == before
            assert queue.read(EVALUATIONS_QUEUE, first.id) is None
            assert queue.read(EVALUATIONS_QUEUE, peer.id) == peer
            # A scored attempt is not a failed one.
            queue.finish(EVALUATIONS_QUEUE, peer.id, "peer", {"score": 1.0})
            with pytest.raises(ValueError) as refusal:
                evaluations.run_again("s", evaluation_id, "retry", expected_attempts={peer.id: peer.attempt_count})
            assert not isinstance(refusal.value, EvaluationStateConflictError)

    asyncio.run(run())


def test_a_running_evaluation_fails_and_runs_no_rollout_again_when_the_queue_lost_one(
    dispatcher_stack, tmp_path: Path
) -> None:
    # A lost scored rollout: see test_retry_after_a_failure_stop_leaves_unstarted_rollouts_for_resume.
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            # The test settles by itself: the results thread can end the evaluation before the peer finishes.
            evaluations.results.close()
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


def test_a_rollout_that_the_queue_loss_ended_has_no_cause_of_its_earlier_attempt(
    dispatcher_stack, tmp_path: Path
) -> None:
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime())))
    evaluations = assemble_evaluations(dispatcher)
    evaluation_reads = evaluations.reads
    queue = dispatcher.coordination.work_queue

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
            assert (row["error"], row["outcome"], row["cause"]) == (ROLLOUTS_LOST_ERROR, "unscored", "harness_error")
            with dispatcher.lifecycle.access.locked("s") as current:
                progress = current.store.evaluations.ended_progress([evaluation_id])[evaluation_id][1]
            assert progress is not None and progress["failed_by_cause"] == {"harness_error": 1}

    asyncio.run(run())


# Fixes: 689242c48
@settings(max_examples=3, deadline=None)
@given(st.integers(30, 400), st.integers(1000, 7200))
@example(100, 3600)
def test_retention_keeps_the_items_of_an_evaluation_until_the_retention_after_its_end(retention, skew) -> None:
    with (
        TemporaryDirectory() as directory,
        ExitStack() as dispatcher_stack,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        tmp_path = Path(directory)
        dispatcher = dispatcher_stack.enter_context(
            dispatcher_for(tmp_path, live=served_weights_live(ArtifactRuntime()))
        )
        evaluations = assemble_evaluations(dispatcher)
        evaluation_reads = evaluations.reads
        queue = dispatcher.coordination.work_queue
        sweeper = dispatcher.lifecycle.sweeper
        sweeper.retention_seconds = float(retention)

        def sweep_at(now: float) -> set[str]:
            # The queue's clock is ahead of this process's clock, which gives an evaluation its end.
            with monkeypatch.context() as patched:
                patched.setattr(work_retention, "time", SimpleNamespace(time=lambda: now))
                # Only the sweep sees that time: a worker would find its lease expired.
                sweeping = threading.get_ident()
                patched.setattr(
                    queue.database,
                    "current_time",
                    lambda: now + skew if threading.get_ident() == sweeping else time.time(),
                )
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
                assert sweep_at(ended.finished_at + retention / 2) == {first.id, peer.id}
                assert sweep_at(ended.finished_at + retention * 1.5) == set()

        asyncio.run(run())


# Fixes: a29af32bb
@settings(max_examples=4, deadline=None)
@given(st.integers(1, 4))
def test_the_original_evaluation_cap_is_still_enforced_after_retry(limit):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        dispatcher = dispatcher_for(root, live=served_weights_live(ArtifactRuntime()))
        queue = dispatcher.coordination.work_queue

        async def run():
            async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
                artifact = await created(client, root, "add", "sort")
                body = {
                    "artifact_id": artifact,
                    "harness": {"name": "terminus-2"},
                    "rollouts_per_task": 2,
                    "max_concurrent_rollouts": limit,
                }
                response = await client.post("/reef/scenarios/s/evaluations", headers=AUTH, json=body)
                evaluation = (await response.json())["evaluation_id"]
                for attempt in range(2):
                    if attempt:
                        retried = await client.post(f"/reef/scenarios/s/evaluations/{evaluation}/retry", headers=AUTH)
                        assert retried.status == 202
                    for _ in range(4):
                        item = await taken(queue)
                        assert 1 <= sum(not row.final for row in queue.items(EVALUATIONS_QUEUE, scenario="s")) <= limit
                        queue.fail(EVALUATIONS_QUEUE, item.id, "w", "unavailable", retryable=False)
                    assert (await finished(client, evaluation))["progress"]["failed"] == 4

        try:
            asyncio.run(run())
        finally:
            dispatcher.close()

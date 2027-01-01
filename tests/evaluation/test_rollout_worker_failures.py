"""Evaluation rollout worker provider refusal, stop, and cancellation tests."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from reef_client.serve import CapturedTurn
from tests.support.coordination import memory_coordination
from tests.support.provider_streams import STREAMS, folded
from tests.support.rollout_worker import (
    ACCESS_ERROR,
    ANSWER,
    ATIF,
    BUSY,
    DEADLINE_BEHAVIORS,
    IN_FLIGHT,
    MODERATED_403,
    PAYMENT,
    PAYMENT_ERROR,
    RATE,
    RATE_LIMITED_ERROR,
    WRAPPED_402,
    CallingLab,
    DeadlineBuilder,
    NoSandboxLab,
    OpenEndpoints,
    OwnedEndpoints,
    OwnerBuilder,
    RecordedBuilder,
    RecordingPreparer,
    ServedWorker,
    ServingRefusedWorker,
    TemplateBuilds,
    UnreachableEndpoints,
    candidate_artifacts,
    e2b_rollout,
    finished_template,
    judge_call,
    kept_codes,
    provider_rollouts,
    rollout,
    scripted_provider,
    timed_turn,
)

from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    agent_calls_kept,
    template_item_id,
)
from reef.core.work.queue import NewWork
from reef.evaluation.service import artifact_endpoint
from reef.evaluation.service.calls import ModelCallRefusal, PendingCalls, RolloutCalls, verifier_output
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker, run_while_held
from reef.execution.workers import ItemFailedError, WorkerStoppedError
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


@pytest.mark.integration
@pytest.mark.parametrize(
    ("replies", "error"),
    [
        # A later answer does not clear a refusal that reached the agent.
        ([ANSWER, WRAPPED_402, ANSWER], PAYMENT_ERROR),
        # A key revoked during the rollout: the agent stops on the 401.
        ([ANSWER, (401, {"error": {"message": "invalid key"}}, {})], ACCESS_ERROR.format(status=401)),
        # A 403 that names no spending cap refuses access.
        ([ANSWER, (403, {"error": {"message": "Forbidden"}}, {}), ANSWER], ACCESS_ERROR.format(status=403)),
    ],
)
def test_a_refusal_that_reached_the_agent_fails_the_rollout_once_whatever_calls_follow(tmp_path, replies, error):
    lab = CallingLab(len(replies), reward=0.0)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The provider got each call once: the endpoint sends no refusal of payment or access again.
    assert lab.statuses == [status for status, _, _ in replies] and len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result, item.error) == ("failed", 1, None, error)
    cause = "provider_credit" if error == PAYMENT_ERROR else "provider_access"
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": cause}


@pytest.mark.integration
def test_a_rate_limit_that_the_endpoint_sent_again_to_an_answer_keeps_the_score(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    busy = (429, {"error": {"message": "busy"}}, {"Retry-After": "0"})
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([ANSWER, busy, ANSWER]) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    # The agent never saw the 429, so the verifier's 0 is a score of the model.
    assert lab.statuses == [200, 200] and len(bodies) == 3
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, RolloutScore.from_json(item.result["score"]).value) == ("finished", 0.0)


@pytest.mark.integration
@pytest.mark.parametrize("answered_later", [True, False])
def test_a_later_answer_clears_a_rate_limit_that_reached_the_agent(tmp_path, monkeypatch, answered_later):
    # The agent sends a rate-limited call again on its own, so a later answer means that it lost no step.
    replies = [ANSWER, *BUSY, ANSWER] if answered_later else [ANSWER, *BUSY]
    statuses = [200, 429, 200] if answered_later else [200, 429]
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    lab = CallingLab(len(statuses), reward=0.0)
    with scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    assert lab.statuses == statuses and len(bodies) == len(replies)
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    if answered_later:
        assert (item.state, RolloutScore.from_json(item.result["score"]).value) == ("finished", 0.0)
    else:
        assert (item.state, item.attempt_count, item.result) == ("failed", 1, None)
        assert RATE_LIMITED_ERROR.fullmatch(item.error) is not None
        assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "provider_throttled"}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("replies", "tool_calls", "fails_after_refusal", "expected_state", "expected_error"),
    [
        # Earlier main-loop turn succeeded, next main-loop turn hit 402, then trailing 200 OK title call.
        ([ANSWER, WRAPPED_402, ANSWER], [True, True, False], False, "failed", PAYMENT_ERROR),
        # Auxiliary title call failed with 402 after a clean tool-bearing main loop (no trial error): kept.
        ([ANSWER, ANSWER, WRAPPED_402], [True, True, False], False, "finished", None),
        # Required tool-less step refused after a tool-bearing 200, failing the trial with result.error: rollout fails.
        ([ANSWER, WRAPPED_402], [True, False], True, "failed", PAYMENT_ERROR),
    ],
)
def test_auxiliary_calls_without_tools_do_not_mask_or_trigger_provider_refusal_failures(
    tmp_path, replies, tool_calls, fails_after_refusal, expected_state, expected_error
):
    lab = CallingLab(
        len(replies),
        reward=1.0 if expected_state == "finished" else 0.0,
        fails_after_refusal=fails_after_refusal,
        tool_calls=tool_calls,
    )
    with scripted_provider(replies) as (url, _):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count) == (expected_state, 1)
    # Each exit of the attempt writes its count of agent calls before the item ends, and the store keeps them all.
    assert item.metadata[AGENT_CALLS_METADATA] == {"1": len(replies)}
    worker.pending_calls.wait_at_most(0)
    assert artifacts.add_evaluation_call.call_count == len(replies)
    assert agent_calls_kept(item, {1: len(replies)}) and not agent_calls_kept(item, {1: len(replies) - 1})
    if expected_state == "finished":
        assert item.error is None
        assert RolloutScore.from_json(item.result["score"]).value == 1.0
        return
    assert item.result is None
    assert item.error == expected_error


@pytest.mark.integration
@pytest.mark.parametrize(
    ("turns", "refused", "expected_answered"),
    [
        # The agent sent each 429 again on its own, and a later main-loop call answered: 1 of 4, 4 of 9, 7 of 10.
        ([(200, True), (429, True), (200, True), (200, True)], None, 3),
        (
            [
                (429, True),
                (429, True),
                (200, True),
                (200, True),
                (429, True),
                (200, True),
                (429, True),
                (200, True),
                (200, True),
            ],
            None,
            5,
        ),
        (
            [
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (429, True),
                (200, True),
                (200, True),
                (429, True),
                (200, True),
            ],
            None,
            3,
        ),
        # A trailing 200 OK auxiliary call (no tools or empty tools list) does not clear a 402 on the main loop.
        ([(402, True), (200, False)], (ModelCallRefusal(PAYMENT, 402, None), 1), 0),
        ([(200, True), (402, True), (200, False)], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        ([(200, True), (402, True), (200, [])], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        # A refused auxiliary call does not fail a main loop that the provider answered.
        ([(402, False), (200, True), (200, True)], None, 2),
        # A 429 with no later main-loop answer counts, also after an auxiliary answer.
        ([(200, True), (429, True)], (ModelCallRefusal(RATE, 429, None), 1), 1),
        ([(429, True), (200, False)], (ModelCallRefusal(RATE, 429, None), 1), 0),
        # An answer clears the 429s before it, but no payment refusal.
        ([(402, True), (429, True), (200, True)], (ModelCallRefusal(PAYMENT, 402, None), 1), 1),
        ([(429, True), (402, True), (429, True)], (ModelCallRefusal(RATE, 429, None), 3), 0),
    ],
)
def test_rollout_calls_count_lasting_refusals_and_unanswered_rate_limits_and_ignore_auxiliary_calls(
    turns, refused, expected_answered
):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for index, (status, with_tools) in enumerate(turns):
        calls.call_captured(timed_turn(status, 1000.0 + index, 0.2, with_tools=with_tools))
    calls.close()
    expected_refusal = None if refused is None else refused[0].reason(refused[1])
    assert (calls.refusal(trial_failed=False), calls.answered) == (expected_refusal, expected_answered)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("turns", "refused"),
    [
        # A failed trial counts a refused last auxiliary call.
        ([(200, True), (402, False)], (ModelCallRefusal(PAYMENT, 402, None), 1)),
        ([(200, True), (429, False)], (ModelCallRefusal(RATE, 429, None), 1)),
        # It does not count a refused auxiliary call that another call followed.
        ([(402, False), (200, True), (429, False), (200, True)], None),
        ([(402, False), (429, True), (200, True)], None),
        ([(200, False), (200, True)], None),
    ],
)
def test_a_failed_trial_counts_a_refused_last_call_when_no_tool_bearing_refusal_counts(turns, refused):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for index, (status, with_tools) in enumerate(turns):
        calls.call_captured(timed_turn(status, 1000.0 + index, 0.2, with_tools=with_tools))
    calls.close()
    assert calls.refusal(trial_failed=True) == (None if refused is None else refused[0].reason(refused[1]))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("turns", "failure"),
    [
        # No failed call, and a refusal of a provider's limit is no failure of the service.
        ([(200, 0, 10), (429, 10, 1), (200, 11, 10)], None),
        # A short failure in a long run of calls leaves the score: 10 s of 1000 s.
        ([(200, 0, 500), (502, 500, 10), (200, 510, 490)], None),
        # So do a few short failures: 30 s of 1000 s.
        ([(200, 0, 300), (502, 300, 10), (200, 310, 300), (503, 610, 10), (500, 620, 10), (200, 630, 370)], None),
        # A call that waited out the request timeout took much of the time: 300 s of 1000 s.
        (
            [(200, 0, 400), (502, 400, 300), (200, 700, 300)],
            (
                "the inference service failed 1 of 3 model calls, which took 300 s of 1000 s of model calls; "
                "the rollout has no score"
            ),
        ),
        # The agent stopped on a failed call, however short it was.
        (
            [(200, 0, 990), (503, 990, 1)],
            (
                "the inference service failed 1 of 2 model calls, the last one among them, which took 1 s of 991 s of "
                "model calls; the rollout has no score"
            ),
        ),
    ],
)
def test_rollout_calls_name_a_service_failure_that_took_the_last_call_or_much_of_the_time(turns, failure):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    for status, started_at, duration_s in turns:
        calls.call_captured(timed_turn(status, 1000.0 + started_at, duration_s))
    calls.close()
    assert calls.service_failure() == failure


@pytest.mark.integration
@pytest.mark.parametrize("late_status", [200, 429, 502])
def test_a_call_that_ends_after_its_trial_ended_changes_no_count_of_the_trial(late_status: int) -> None:
    # A stream that the end of the rollout cut lands in the capture after the worker closed the calls.
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    calls.call_captured(timed_turn(200, 1000.0, 10.0))
    calls.close()
    calls.call_captured(timed_turn(late_status, 1011.0, 1.0))
    counts = (calls.next_index, calls.submitted, calls.answered, calls.service_failure(), calls.refusal(True))
    assert counts == (1, 1, 1, None, None)


@pytest.mark.integration
def test_the_close_of_the_calls_waits_for_a_call_that_is_being_counted(monkeypatch) -> None:
    endpoints = UnreachableEndpoints()
    calls = RolloutCalls(endpoints, rollout(), 1, PendingCalls())
    submit = calls.writer.submit
    in_submit, release = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def held_submit(*args):
        in_submit.set()
        assert release.wait(5)
        return submit(*args)

    def capture() -> None:
        try:
            calls.call_captured(timed_turn(200, 1000.0, 1.0))
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(calls.writer, "submit", held_submit)
    capturing = threading.Thread(target=capture)
    capturing.start()
    assert in_submit.wait(5)
    submitted_at_close: list[int] = []
    close_called = threading.Event()

    def close() -> None:
        close_called.set()
        calls.close()
        submitted_at_close.append(calls.submitted)

    closing = threading.Thread(target=close)
    closing.start()
    assert close_called.wait(5)
    closing.join(0.2)
    close_waited = closing.is_alive()
    release.set()
    closing.join(5)
    capturing.join(5)
    calls.writer.shutdown(wait=True)
    assert (close_waited, submitted_at_close, errors) == (True, [1], [])
    assert [call.summary.index for call in endpoints.calls] == [0]


@pytest.mark.integration
def test_a_call_whose_writer_thread_does_not_start_is_kept_once_with_its_own_index(monkeypatch) -> None:
    endpoints = UnreachableEndpoints()
    pending = PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 1, pending)
    queued: list[tuple] = []

    def queued_without_thread(*args):
        # The executor queues the call, and then the start of its thread fails.
        queued.append(args)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(calls.writer, "submit", queued_without_thread)
    calls.call_captured(timed_turn(200, 1000.0, 1.0))
    assert ([call.summary.index for call in endpoints.calls], pending.count) == ([0], 0)
    # A thread that starts later runs the queued call, which is already kept.
    [(keep, *arguments)] = queued
    keep(*arguments)
    monkeypatch.undo()
    calls.call_captured(timed_turn(200, 1002.0, 1.0))
    calls.close()
    calls.writer.shutdown(wait=True)
    assert [call.summary.index for call in endpoints.calls] == [0, 1]
    assert (calls.submitted, pending.count) == (2, 0)


@pytest.mark.integration
@pytest.mark.parametrize(("route", "ending"), list(STREAMS))
def test_a_stream_that_ends_before_its_terminal_event_is_a_failed_call_of_the_service(route, ending):
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), 1, PendingCalls())
    request = {"messages": [], "stream": True, "tools": [{"type": "function", "function": {"name": "bash"}}]}
    calls.call_captured(timed_turn(200, 1000.0, 10.0, with_tools=True))
    calls.call_captured(
        CapturedTurn("", route, 200, request, folded(STREAMS[route, ending]), None, True, 1.0, at=1011.0)
    )
    calls.close()
    if ending == "complete":
        assert (calls.answered, calls.service_failure()) == (2, None)
    else:
        assert calls.answered == 1
        assert calls.service_failure() == (
            "the inference service failed 1 of 2 model calls, the last one among them, which took 1 s of 11 s of "
            "model calls; the rollout has no score"
        )


@pytest.mark.integration
def test_a_rollout_whose_inference_service_failed_its_last_call_gets_no_score_and_runs_again(tmp_path, monkeypatch):
    # The endpoint sends a call again after a 502; a short wait keeps those tries fast.
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)
    # The trial ends without an agent error, and its verifier writes 0, as a verifier does for work never done.
    lab = CallingLab(2, reward=0.0, fails_after_refusal=False)
    broken = (502, {"error": {"message": "the engine stopped"}}, {})
    with scripted_provider([ANSWER, broken]) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        # The attempt failed with no score, and the rollout waits for another attempt.
        assert lab.statuses == [200, 502]
        assert (item.state, item.attempt_count, item.result) == ("queued", 1, None)
        assert "the inference service failed 1 of 2 model calls, the last one among them" in (item.error or "")
        while worker.run_once():
            pass
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The service stayed down, so the rollout ends with no score once its attempts are used.
    assert (item.state, item.attempt_count, item.result) == ("failed", 3, None)
    assert lab.runs == 3


@pytest.mark.integration
@pytest.mark.parametrize("reward", [None, float("nan"), float("inf")], ids=["none", "nan", "inf"])
def test_a_trial_whose_verifier_gave_no_finite_reward_fails_as_a_failed_verifier_and_never_scores_0(tmp_path, reward):
    # The agent called the model and the trial ended with no error, but the verifier wrote no finite reward.
    lab = CallingLab(1, reward=reward)
    with scripted_provider([ANSWER]) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    rewards = {} if reward is None else {"reward": reward}
    # A failed verifier counts with no retry (CAUSE_ACTIONS).
    assert (item.state, item.attempt_count, item.result) == ("failed", 1, None)
    assert item.error == f"the verifier gave no finite reward: {rewards}"
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "verifier_failed"}


@pytest.mark.integration
def test_an_oversized_integer_reward_does_not_break_the_verifier_failure_diagnostic(tmp_path):
    class OversizedRewardLab(CallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
            return replace(row, rewards={"reward": 10**5000})

    lab = OversizedRewardLab(1, reward=1.0)
    with scripted_provider([ANSWER]) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result) == ("failed", 1, None)
    assert item.error == "the verifier gave no finite reward: {'reward': <int too large to format>}"
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "verifier_failed"}


@pytest.mark.integration
def test_a_verifier_without_a_primary_reward_fails_as_verifier_failed_without_retry(tmp_path):
    class MultiRewardLab(CallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
            return replace(row, rewards={"correctness": 1.0, "style": 1.0})

    lab = MultiRewardLab(1, reward=1.0)
    with scripted_provider([ANSWER]) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, item.result) == ("failed", 1, None)
    assert item.error == "the verifier wrote correctness, style and no reward entry"
    assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "verifier_failed"}
    assert lab.runs == 1


@pytest.mark.integration
def test_a_rate_limited_call_is_sent_again_in_the_same_sandbox_and_the_rollout_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    busy = (429, {"error": {"message": "No deployments available for selected model"}}, {"Retry-After": "0"})
    # An answer whose body has an error code is still an answer.
    answer = (200, {**ANSWER[1], "error": {"code": "payment_required"}}, {})
    lab = CallingLab(1, reward=1.0)
    with scripted_provider([busy, (*IN_FLIGHT[:2], {"Retry-After": "0"}), answer]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, RolloutScore.from_json(item.result["score"]).value) == ("finished", 1, 1.0)
    # One sandbox: the provider got the same call three times, and the agent and the call log saw one answer.
    assert lab.runs == 1 and len(bodies) == 3 and bodies[0] == bodies[1] == bodies[2]
    assert lab.statuses == [200] and kept_codes(worker, artifacts) == [(200, "payment_required")]


@pytest.mark.integration
def test_a_rate_limit_longer_than_a_call_can_wait_fails_the_rollout_once_and_sends_nothing_early(tmp_path):
    busy = (429, {"error": {"message": "concurrency limit"}}, {"Retry-After": "600"})
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([busy]) as (url, bodies):
        queue, (first, second), worker, _ = provider_rollouts(tmp_path, url, lab, repeats=2)
        started = time.monotonic()
        assert worker.run_once()
        # The agent got the refusal at once, and its second call reached no provider: the route waits 600 s.
        assert lab.statuses == [429, 429] and len(bodies) == 1 and time.monotonic() - started < 30
        failed = queue.read(EVALUATIONS_QUEUE, first.item_id())
        assert (failed.state, failed.attempt_count, lab.runs) == ("failed", 1, 1)
        reason = RATE_LIMITED_ERROR.fullmatch(failed.error)
        assert reason is not None and 590 <= int(reason.group(1)) <= 600
        # The worker takes the next rollout at once, and it sends nothing to the provider before the wait ends.
        assert queue.read(EVALUATIONS_QUEUE, second.item_id()).state == "queued"
        assert worker.run_once()
    assert queue.read(EVALUATIONS_QUEUE, second.item_id()).state == "failed" and len(bodies) == 1
    assert queue.read(EVALUATIONS_QUEUE, first.item_id()).state == "failed", "no automatic retry"


@pytest.mark.integration
@pytest.mark.parametrize("spending_cap", [True, False])
def test_a_403_fails_the_rollout_once_as_a_spending_cap_or_a_refusal_of_access(tmp_path, spending_cap):
    metadata = {"metadata": {"limit_source": "openrouter_workspace_budget"}} if spending_cap else {}
    lab = CallingLab(1, reward=0.0)
    with scripted_provider([(403, {"error": {"code": 403, "message": "Forbidden", **metadata}}, {})]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert lab.statuses == [403] and len(bodies) == 1
    assert (item.state, item.attempt_count) == ("failed", 1)
    if spending_cap:
        assert item.error == (
            "the model provider refused 1 of the rollout's model calls, the last one with HTTP 403 "
            "(payment_required). Check the provider's spending cap, or wait until it resets, before retrying."
        )
        assert kept_codes(worker, artifacts) == [(403, "payment_required")]
        return
    # Any other 403 refuses access, so another sandbox would meet the same refusal.
    assert (item.error, kept_codes(worker, artifacts)) == (ACCESS_ERROR.format(status=403), [(403, "access_denied")])


@pytest.mark.integration
def test_a_moderation_403_refuses_no_access_and_fails_only_the_attempt(tmp_path):
    lab = CallingLab(1, reward=0.0)
    with scripted_provider([(403, MODERATED_403, {})]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    # The provider refused the content, not the key: the queue runs the rollout again, as after any failed attempt.
    assert lab.statuses == [403] and len(bodies) == 1
    assert (item.state, item.attempt_count, kept_codes(worker, artifacts)) == ("queued", 1, [(403, None)])


@pytest.mark.integration
def test_the_verifier_output_keeps_valid_calls_and_trajectories_and_skips_the_rest(tmp_path, monkeypatch):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    lines = [
        judge_call(label="judge:fidelity"),
        "",
        "[1, 2]",
        judge_call(started_at="noon"),
        judge_call(path=7),
        judge_call(label=""),
        judge_call(status=503, response={"error": "busy"}),
        judge_call(),
    ]
    (judge / "calls.jsonl").write_text("\n".join(lines))
    (judge / "trajectory-b.json").write_text(json.dumps(ATIF))
    (judge / "trajectory-a.json").write_text('{"schema_version": "ATIF-v1.4"}')
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(ATIF))
    (judge / "trajectory-c.json").symlink_to(outside)
    monkeypatch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_CALLS", 2)

    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 2)

    assert [
        (call.summary.index, call.summary.status, call.summary.label, call.summary.prompt_tokens) for call in calls
    ] == [(0, 200, "judge:fidelity", 7), (1, 503, None, None)]
    assert {call.summary.caller for call in calls} == {"verifier"}
    assert [(trajectory.index, trajectory.name) for trajectory in trajectories] == [(0, "trajectory-b.json")]
    # Four bad lines, one call over the limit, a file that is no ATIF document and a symbolic link.
    assert skipped == 7
    assert verifier_output(None, rollout(), 1) == ([], [], 0)
    assert verifier_output(tmp_path / "missing", rollout(), 1) == ([], [], 0)


@pytest.mark.integration
def test_the_verifier_output_skips_json_that_python_cannot_read_or_convert(tmp_path):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    nested = "[" * 100_000
    (judge / "calls.jsonl").write_text("\n".join([nested, judge_call(started_at=10**400), judge_call()]))
    (judge / "trajectory.json").write_text(nested)
    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 1)
    assert (len(calls), trajectories, skipped) == (1, [], 3)


@pytest.mark.integration
def test_the_verifier_output_skips_a_file_over_the_byte_limit(tmp_path, monkeypatch):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    (judge / "calls.jsonl").write_text(judge_call())
    (judge / "trajectory.json").write_text(json.dumps(ATIF))
    monkeypatch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_BYTES", len(judge_call()) + 10)
    calls, trajectories, skipped = verifier_output(tmp_path, rollout(), 1)
    assert (len(calls), trajectories, skipped) == (1, [], 1)


@pytest.mark.integration
def test_a_verifier_output_that_cannot_be_kept_is_logged_and_changes_nothing(tmp_path, caplog):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)
    (judge / "calls.jsonl").write_text("\n".join([judge_call(), "{}", judge_call()]))
    endpoints = UnreachableEndpoints(refused_index=0)
    worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    worker.records.keep_verifier_output(rollout(), 1, tmp_path)
    assert [call.summary.index for call in endpoints.calls] == [1]
    assert "skipped 1 verifier lines or files of rollout evaluation_rollout:e1:00002:00000" in caplog.text
    assert "could not keep verifier call 0 of rollout evaluation_rollout:e1:00002:00000" in caplog.text


@pytest.mark.integration
@pytest.mark.parametrize(("event", "error"), [("lease_lost", WorkLeaseLostError), ("stopped", WorkerStoppedError)])
def test_a_running_trial_is_cancelled_once_the_worker_loses_the_rollout_or_stops(monkeypatch, event, error):
    monkeypatch.setattr("reef.evaluation.service.worker.LEASE_CHECK_S", 0.01)
    events = {"lease_lost": threading.Event(), "stopped": threading.Event()}
    cancelled = False

    async def endless_trial():
        nonlocal cancelled
        events[event].set()
        try:
            await asyncio.get_running_loop().create_future()
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def check_cancellation() -> None:
        async with asyncio.timeout(10):
            with pytest.raises(error):
                await run_while_held(endless_trial(), events["lease_lost"], events["stopped"])
        # Checked before the loop ends, because the end of the loop cancels every task that still runs.
        assert cancelled

    asyncio.run(check_cancellation())


@pytest.mark.integration
@pytest.mark.parametrize("lease_lost", [False, True])
def test_work_that_ended_before_the_stop_keeps_its_result_unless_the_lease_is_lost(lease_lost):
    lost, stopped = threading.Event(), threading.Event()
    stopped.set()
    if lease_lost:
        lost.set()

    async def held() -> str:
        ended = asyncio.get_running_loop().create_future()
        ended.set_result("scored")
        return await run_while_held(ended, lost, stopped)

    if lease_lost:
        with pytest.raises(WorkLeaseLostError):
            asyncio.run(held())
    else:
        assert asyncio.run(held()) == "scored"


@pytest.mark.integration
def test_a_template_item_waits_again_for_a_template_that_found_no_free_builder(monkeypatch, tmp_path):
    pytest.importorskip("e2b")
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_FIRST_RETRY_S", 0.01)
    builds = TemplateBuilds(TimeoutError("the template was waiting after 600 s"), None)
    monkeypatch.setattr("reef.execution.sandbox.e2b.trial.build_task_template", builds)
    queue = memory_coordination().work_queue
    endpoints = OpenEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert builds.paths == [endpoints.task_directory(value)] * 2


@pytest.mark.integration
def test_a_template_item_builds_from_the_stored_files_not_the_trials_view(monkeypatch, tmp_path):
    pytest.importorskip("e2b")

    class ViewEndpoints(OpenEndpoints):
        def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            raise AssertionError("the trials' view waits until the task's template build is done")

        def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            return self.task_directory(rollout), rollout.task_digest

    builds = TemplateBuilds(None)
    monkeypatch.setattr("reef.execution.sandbox.e2b.trial.build_task_template", builds)
    queue = memory_coordination().work_queue
    endpoints = ViewEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    assert builds.paths == [endpoints.task_directory(value)]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        (TimeoutError("the template was waiting after 600 s"), "the template of task 'add' was not ready after 0 s"),
        (ReefError("template build of add failed"), "template build of add failed"),
    ],
)
def test_a_template_item_fails_as_retryable_when_its_template_is_not_ready(monkeypatch, tmp_path, outcome, message):
    pytest.importorskip("e2b")
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.3)
    monkeypatch.setattr("reef.execution.sandbox.e2b.trial.build_task_template", TemplateBuilds(outcome))
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, OpenEndpoints(tmp_path / "tasks"), DockerfileTemplateBuilder(), worker_id="w")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and message in str(item.error)


@pytest.mark.integration
@pytest.mark.parametrize("behavior", DEADLINE_BEHAVIORS)
def test_a_template_attempt_stops_at_its_deadline(monkeypatch, tmp_path, behavior):
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.3)
    builder = DeadlineBuilder(behavior)
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, OpenEndpoints(tmp_path), builder, worker_id="w")
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert (item.state, item.attempt_count, builder.calls) == ("queued", 1, [value.task_name])
    assert "was not ready" in str(item.error)
    assert builder.cancelled.is_set() == (behavior != "busy")


@pytest.mark.integration
def test_an_expired_task_lookup_starts_no_template_build(tmp_path, monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.02)
    endpoints = OpenEndpoints(tmp_path)
    resolve = endpoints.task_version

    def slow_lookup(rollout):
        time.sleep(0.05)
        return resolve(rollout)

    monkeypatch.setattr(endpoints, "task_version", slow_lookup)
    queue = memory_coordination().work_queue
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = RecordedBuilder()
    worker = TaskTemplateWorker(queue, endpoints, builder, worker_id="w")
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert item.state == "queued" and "was not ready" in str(item.error)
    assert builder.builds == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("queued_owner", "record_owner", "error"),
    [
        # An item that an older Reef queued names no owner: the record's owner counts.
        (None, "workspace-7", None),
        ("workspace-7", "workspace-7", None),
        # A scenario of the same name with another owner, or none, gets no template of this evaluation.
        ("workspace-7", "workspace-9", "has the owner 'workspace-9' now, not 'workspace-7'"),
        ("workspace-7", None, "has no owner now, not 'workspace-7'"),
    ],
)
def test_a_template_item_builds_for_the_owner_of_the_scenarios_record_and_never_for_another(
    tmp_path, queued_owner, record_owner, error
):
    queue = memory_coordination().work_queue
    # The scenario's name is a slug that says nothing of its owner.
    value = replace(e2b_rollout(), scenario="eval-run-3f9a", owner=queued_owner)
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = OwnerBuilder()
    worker = TaskTemplateWorker(queue, OwnedEndpoints(tmp_path / "tasks", record_owner), builder, worker_id="w")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    if error is None:
        assert item.state == "finished"
        assert builder.builds == [(record_owner, "eval-run-3f9a", "add")]
        return
    assert (item.state, item.attempt_count, builder.builds) == ("failed", 1, [])
    assert error in str(item.error)


@pytest.mark.integration
def test_a_pinned_rollout_refuses_a_mismatched_resolution(tmp_path):
    class WrongVersionEndpoints(OwnedEndpoints):
        def task_version(self, rollout):
            return self.task_directory(rollout), "0" * 64

    endpoints = WrongVersionEndpoints(tmp_path, "workspace-7")
    worker = EvaluationRolloutWorker(memory_coordination().work_queue, endpoints, worker_id="w")
    value = replace(rollout(), task_digest="1" * 64)
    with pytest.raises(ItemFailedError, match="returned different files"):
        worker.score(value, threading.Event(), 1)


@pytest.mark.integration
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("resolver", ["base", "explicit"])
def test_template_and_trial_resolve_the_same_local_task(tmp_path, pinned, resolver):
    current, explicit, admitted = (tmp_path / name for name in ("current", "explicit", "admitted"))
    for directory in (current, explicit, admitted):
        directory.mkdir()
        (directory / "task.toml").write_text("")

    class Endpoints(LocalCandidateEndpoints):
        """Local endpoints whose trial opens without an inference server."""

        open = OpenEndpoints.open

    class ExplicitVersionEndpoints(Endpoints):
        """Endpoints that resolve unpinned versions to their own directory and known digest."""

        def task_version(self, rollout):
            if rollout.task_digest is None:
                return explicit, explicit_digest
            return super().task_version(rollout)

        def stored_task_version(self, rollout):
            if rollout.task_digest is None:
                return explicit, explicit_digest
            return super().stored_task_version(rollout)

    class Builder(RecordedBuilder):
        """A builder that records the directory and digest passed to preparation."""

        async def build_for_version(self, owner, scenario, task_name, task_directory, *, task_digest):
            prepared.append((task_directory, task_digest))

    class Lab(NoSandboxLab):
        """A lab that checks the trial uses the prepared directory, then simulates no sandbox."""

        async def run(self, task_path, agent, *, key, tags, overrides):
            [expected] = prepared
            assert Path(task_path) == expected[0]
            return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)

    artifacts = candidate_artifacts()
    artifacts.task_owner.return_value = None
    current_digest, admitted_digest, explicit_digest = "0" * 64, "1" * 64, "2" * 64
    artifacts.candidate_task_version.return_value = (current, current_digest)
    artifacts.candidate_task_for_digest.return_value = admitted
    endpoints = {"base": Endpoints, "explicit": ExplicitVersionEndpoints}[resolver](artifacts)
    value = replace(e2b_rollout(), task_digest=admitted_digest if pinned else None)
    queue = memory_coordination().work_queue
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    prepared = []
    assert TaskTemplateWorker(queue, endpoints, Builder(), worker_id="template").run_once()
    assert queue.read(EVALUATIONS_QUEUE, item_id).state == "finished"
    if pinned:
        assert prepared == [(admitted, admitted_digest)]
    elif resolver == "base":
        assert prepared == [(current, current_digest)]
    else:
        assert prepared == [(explicit, explicit_digest)]
    worker = ServedWorker(queue, endpoints, worker_id="rollout", lab=Lab(tmp_path / "trials"))
    with pytest.raises(ReefError, match="the rollout reached no model: the sandbox did not start"):
        worker.score(replace(value, requires_prepared_templates=True), threading.Event(), 1)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("template_error", "reason"),
    [
        ("the registry holds no image of task add", "the registry holds no image of task add"),
        (None, "the queue no longer holds its template item"),
    ],
)
def test_a_rollout_that_requires_prepared_templates_runs_no_trial_without_them(tmp_path, template_error, reason):
    queue = SQLWorkQueue(SQLiteCoordinationDatabase(None), max_attempts={EVALUATIONS_QUEUE: 3})
    value = replace(e2b_rollout(), requires_prepared_templates=True)
    if template_error is not None:
        finished_template(queue, value, template_error)
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
    # No candidate is served and the lab runs no trial, which would write under ``trials``.
    lab = NoSandboxLab(tmp_path / "trials")
    preparer = RecordingPreparer()
    worker = ServingRefusedWorker(
        queue, UnreachableEndpoints(), worker_id="evaluation-1", lab=lab, rollout_preparer=preparer
    )
    assert worker.run_once() is True
    failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (failed.state, failed.attempt_count) == ("failed", 1)
    assert failed.error == f"the templates of task 'add' were not prepared: {reason}"
    assert not (tmp_path / "trials").exists()
    assert preparer.events == [], "an attempt that cannot run opens no preparation"


@pytest.mark.property
def test_rollout_attempt_message_validates_invariants_and_round_trips() -> None:
    from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE
    from reef.core.work.evaluation import (
        MAX_ATTEMPT_ERROR_LENGTH,
        RolloutAttempt,
        compact_attempt_error,
        parse_rollout_attempts,
    )
    from reef.protocol.base import MessageError
    from reef.protocol.evaluation.scores import RolloutScore

    finished_attempt = RolloutAttempt(
        "finished", score=RolloutScore(0.75), trial_exception="AgentTimeoutError", started_at=10.0, ended_at=12.5
    )
    assert RolloutAttempt.from_json(finished_attempt.to_json()) == finished_attempt
    failed_attempt_record = RolloutAttempt(
        "failed",
        error="sandbox failed",
        cause="sandbox_start_failed",
        score=RolloutScore.failed(),
        started_at=15.0,
        ended_at=20.0,
    )
    assert RolloutAttempt.from_json(failed_attempt_record.to_json()) == failed_attempt_record
    deferred_attempt = RolloutAttempt(
        "deferred", error="waiting for sandbox capacity: full", started_at=28.0, ended_at=30.0
    )
    assert RolloutAttempt.from_json(deferred_attempt.to_json()) == deferred_attempt
    # Unknown future failure causes normalize to OTHER_FAILURE_CAUSE on read.
    future_cause = RolloutAttempt.from_json({"outcome": "failed", "cause": "future_cause_name"})
    assert future_cause.cause == OTHER_FAILURE_CAUSE

    for bad in (
        {"outcome": "finished"},
        {"outcome": "finished", "score": 1.0, "error": "unexpected"},
        {"outcome": "finished", "score": "failed"},
        {"outcome": "failed", "score": 0.5},
        {"outcome": "deferred", "cause": "sandbox_start_failed"},
        {"outcome": "deferred", "score": 1.0},
        {"outcome": "stopped", "trial_exception": "AgentTimeoutError"},
        {"outcome": "deferred", "started_at": "bad"},
        {"outcome": "deferred", "started_at": True},
        {"outcome": "bogus"},
    ):
        with pytest.raises(MessageError):
            RolloutAttempt.from_json(bad)

    assert compact_attempt_error("  \n ") is None
    assert compact_attempt_error("") is None
    assert compact_attempt_error(None) is None
    assert compact_attempt_error("  caf\udce9 \n") == "caf\\udce9"
    assert compact_attempt_error("a\0b") == "a\\x00b"
    assert compact_attempt_error("  \x00\udce9  ") == "\\x00\\udce9"
    long_error = compact_attempt_error("x" * (MAX_ATTEMPT_ERROR_LENGTH + 50))
    assert long_error is not None and len(long_error) == MAX_ATTEMPT_ERROR_LENGTH and long_error.endswith("...")
    long_escaped = compact_attempt_error("x" * (MAX_ATTEMPT_ERROR_LENGTH - 5) + "\udce9\x00" + "y" * 20)
    assert long_escaped is not None and len(long_escaped) == MAX_ATTEMPT_ERROR_LENGTH and long_escaped.endswith("...")
    assert long_escaped.encode("utf-8") and "\x00" not in long_escaped

    parsed = parse_rollout_attempts({"1": deferred_attempt.to_json(), "2": finished_attempt.to_json()}, max_attempt=2)
    assert parsed == {1: deferred_attempt, 2: finished_attempt}
    with pytest.raises(ValueError, match="existing attempt"):
        parse_rollout_attempts({"3": deferred_attempt.to_json()}, max_attempt=2)
    with pytest.raises(ValueError, match="canonical decimal"):
        parse_rollout_attempts({"01": deferred_attempt.to_json()}, max_attempt=2)


@pytest.mark.integration
def test_rollout_worker_records_attempt_outcomes_in_metadata(tmp_path: Path) -> None:
    from tests.support.rollout_worker import SandboxErrorLab

    from reef.core.work.evaluation import (
        ATTEMPTS_METADATA,
        CAPACITY_WAIT_ERROR,
        RETRY_WAIT_METADATA,
        rollout_attempts,
        sandbox_requeue_metadata,
    )

    queue = memory_coordination().work_queue
    value = rollout()
    queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))

    # 1. Capacity deferral keeps the detailed capacity reason in ATTEMPTS_METADATA while item.error stays CAPACITY_WAIT_ERROR.
    capacity_lab = SandboxErrorLab(tmp_path / "t1", "SandboxCapacityError", "no node has 12 vCPUs free")
    worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w1", lab=capacity_lab)
    assert worker.run_once()
    parked = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert parked is not None and parked.error == CAPACITY_WAIT_ERROR
    assert parked.started_at is None and parked.attempt_started_at is not None
    recorded = rollout_attempts(parked)
    assert list(recorded) == [1]
    assert recorded[1].outcome == "deferred"
    assert recorded[1].error == "waiting for sandbox capacity: no node has 12 vCPUs free"
    assert recorded[1].started_at == parked.attempt_started_at and recorded[1].ended_at is not None

    # 2. Retryable failure records error and cause alongside attempt 1.
    queue.retry(EVALUATIONS_QUEUE, value.item_id(), keep_deferrals=True, metadata={RETRY_WAIT_METADATA: False})
    timeout_lab = SandboxErrorLab(tmp_path / "t2", "EnvironmentStartTimeoutError", "container start timed out")
    worker2 = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w2", lab=timeout_lab)
    assert worker2.run_once()
    failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert failed is not None
    recorded = rollout_attempts(failed)
    assert list(recorded) == [1, 2]
    assert (recorded[2].outcome, recorded[2].cause) == ("failed", "sandbox_start_failed")
    assert "container start timed out" in (recorded[2].error or "")

    # 3. Worker stop records stopped outcome.
    held = queue.take(EVALUATIONS_QUEUE, "w3", [EVALUATION_ROLLOUT_KIND])
    assert held is not None and held.attempt_count == 3
    worker3 = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w3")
    worker3.give_back_stopped(held)
    stopped = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert stopped is not None
    recorded = rollout_attempts(stopped)
    assert (recorded[3].outcome, recorded[3].error) == ("stopped", "the worker stopped")

    # 4. Sandbox handoff records handed_back outcome with the handoff reason.
    held4 = queue.take(EVALUATIONS_QUEUE, "w4", [EVALUATION_ROLLOUT_KIND])
    assert held4 is not None and held4.attempt_count == 4
    worker4 = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w4")
    worker4.give_back_handed_back(
        held4, "the sandbox service moved the sandboxes of the attempt", sandbox_requeue_metadata(held4)
    )
    handed = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert handed is not None and ATTEMPTS_METADATA in handed.metadata
    recorded = rollout_attempts(handed)
    assert [(num, rec.outcome) for num, rec in recorded.items()] == [
        (1, "deferred"),
        (2, "failed"),
        (3, "stopped"),
        (4, "handed_back"),
    ]
    assert recorded[4].error == "the sandbox service moved the sandboxes of the attempt"
    assert all(rec.started_at is not None and rec.ended_at is not None for rec in recorded.values())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("raw_error", "expected"),
    [
        ("  caf\udce9 \n", "caf\\udce9"),
        ("a\x00b", "a\\x00b"),
    ],
)
def test_rollout_worker_sanitizes_surrogate_errors_in_item_and_attempts_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, raw_error: str, expected: str
) -> None:
    from collections.abc import Mapping
    from contextlib import closing

    from reef.core.work.evaluation import (
        ATTEMPTS_METADATA,
        CAPACITY_WAIT_ERROR,
        RETRY_WAIT_METADATA,
        rollout_attempts,
        sandbox_requeue_metadata,
    )

    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={EVALUATIONS_QUEUE: 3})
        value = rollout()
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w1")

        # 1. defer keeps CAPACITY_WAIT_ERROR on item.error and persists sanitized detail in ATTEMPTS_METADATA.
        held1 = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
        assert held1 is not None and held1.attempt_count == 1
        worker.defer(held1, raw_error)
        parked = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert parked is not None and parked.error == CAPACITY_WAIT_ERROR

        # 2. give_back_handed_back sanitizes logged reason, item.error and ATTEMPTS_METADATA.
        queue.retry(EVALUATIONS_QUEUE, value.item_id(), keep_deferrals=True, metadata={RETRY_WAIT_METADATA: False})
        held2 = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
        assert held2 is not None and held2.attempt_count == 2
        with caplog.at_level("INFO", logger="reef.execution.workers"):
            worker.give_back_handed_back(held2, raw_error, sandbox_requeue_metadata(held2))
        handed = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert handed is not None and handed.error == expected
        assert expected in caplog.text and raw_error not in caplog.text

        # 3. fail sanitizes both item.error and ATTEMPTS_METADATA.
        held3 = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
        assert held3 is not None and held3.attempt_count == 3
        worker.fail(held3, raw_error, retryable=False)
        failed = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert failed is not None and failed.state == "failed" and failed.error == expected

        raw_attempts = failed.metadata[ATTEMPTS_METADATA]
        assert isinstance(raw_attempts, Mapping)
        for attempt_key in ("1", "2", "3"):
            entry = raw_attempts[attempt_key]
            assert isinstance(entry, Mapping)
            assert entry["error"] == expected
        recorded = rollout_attempts(failed)
        assert [(num, rec.outcome, rec.error) for num, rec in recorded.items()] == [
            (1, "deferred", expected),
            (2, "handed_back", expected),
            (3, "failed", expected),
        ]


@pytest.mark.integration
@pytest.mark.parametrize("raw_reason", ["   \n ", ""])
def test_rollout_worker_hand_back_replaces_blank_reason_consistently(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, raw_reason: str
) -> None:
    from collections.abc import Mapping
    from contextlib import closing

    from reef.core.work.evaluation import ATTEMPTS_METADATA, rollout_attempts, sandbox_requeue_metadata

    expected = "the worker handed the attempt back"
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={EVALUATIONS_QUEUE: 3})
        value = rollout()
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w1")
        held = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
        assert held is not None and held.attempt_count == 1
        with caplog.at_level("INFO", logger="reef.execution.workers"):
            worker.give_back_handed_back(held, raw_reason, sandbox_requeue_metadata(held))
        handed = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert handed is not None and handed.error == expected
        raw_attempts = handed.metadata[ATTEMPTS_METADATA]
        assert isinstance(raw_attempts, Mapping)
        entry = raw_attempts["1"]
        assert isinstance(entry, Mapping)
        assert entry["error"] == expected
        assert rollout_attempts(handed)[1].error == expected
        assert expected in caplog.text

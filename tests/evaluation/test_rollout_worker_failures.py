"""Evaluation rollout worker provider refusal, stop, and cancellation tests."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import cycle, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.serve import CapturedTurn
from reef_client.sse import SSEAccumulator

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
from reef.evaluation.service.lease import run_while_held
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import ItemFailedError, WorkerStoppedError
from reef.protocol.base import ReefError
from reef.protocol.evaluation.scores import RolloutScore
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.coordination import memory_coordination
from tests.support.provider_streams import STREAMS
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


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    status=st.sampled_from([401, 402, 403]),
    tools=st.lists(st.booleans(), min_size=1, max_size=6),
    position=st.integers(0, 5),
    required=st.booleans(),
)
@example(402, [False] * 3, 1, True)
@example(401, [False, False], 1, True)
@example(403, [False] * 3, 1, True)
@example(402, [True, True, False], 1, False)
@example(402, [True, True, False], 2, False)
@example(402, [True, False], 1, True)
def test_only_an_auxiliary_refusal_can_leave_a_successful_trial_scored(status, tools, position, required):
    index = position % len(tools)
    replies = [ANSWER] * len(tools)
    message = "invalid key" if status == 401 else "Forbidden"
    replies[index] = WRAPPED_402 if status == 402 else (status, {"error": {"message": message}}, {})
    required_last = required and index == len(tools) - 1
    fails = not any(tools) or tools[index] or required_last
    lab = CallingLab(len(replies), reward=0.0 if fails else 1.0, fails_after_refusal=required, tool_calls=tools)
    with TemporaryDirectory() as root, scripted_provider(replies) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(Path(root), url, lab)
        assert worker.run_once()
        assert not worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert lab.statuses == [code for code, _, _ in replies] and len(bodies) == len(replies)
        assert item.attempt_count == lab.runs == 1
        assert item.metadata[AGENT_CALLS_METADATA] == {"1": len(replies)}
        assert worker.pending_calls.wait_at_most(0, timeout_seconds=30)
        assert artifacts.add_evaluation_call.call_count == len(replies)
        assert agent_calls_kept(item, {1: len(replies)}) and not agent_calls_kept(item, {1: len(replies) - 1})
        if fails:
            cause = "provider_credit" if status == 402 else "provider_access"
            assert item.state == "failed" and item.result is None
            assert item.error == (PAYMENT_ERROR if status == 402 else ACCESS_ERROR.format(status=status))
            assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": cause}
        else:
            assert item.state == "finished" and item.error is None
            assert RolloutScore.from_json(item.result["score"]).value == 1.0


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(busy=st.integers(1, len(BUSY)), answered_later=st.booleans(), prefix=st.integers(0, 2))
@example(1, True, 1)
@example(len(BUSY), True, 1)
@example(len(BUSY), False, 1)
def test_retry_budget_controls_which_rate_limits_reach_the_agent_and_affect_scoring(busy, answered_later, prefix):
    # Within the endpoint's retry budget an answer still belongs to the same request.
    answered_later = answered_later or busy < len(BUSY)
    replies = [ANSWER] * prefix + BUSY[:busy] + ([ANSWER] if answered_later else [])
    visible = [200] * prefix + ([429] if busy == len(BUSY) else []) + ([200] if answered_later else [])
    lab = CallingLab(len(visible), reward=0.0)
    with (
        TemporaryDirectory() as root,
        scripted_provider(replies) as (url, bodies),
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
        queue, (value,), worker, artifacts = provider_rollouts(Path(root), url, lab)
        assert worker.run_once()
        assert lab.statuses == visible and len(bodies) == len(replies)
        assert all(body == bodies[prefix] for body in bodies[prefix : prefix + busy])
        assert [status for status, _ in kept_codes(worker, artifacts)] == visible
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert item.attempt_count == lab.runs == 1
        if answered_later:
            assert (item.state, RolloutScore.from_json(item.result["score"]).value) == ("finished", 0.0)
        else:
            assert item.state == "failed" and item.result is None
            assert RATE_LIMITED_ERROR.fullmatch(item.error)
            assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "provider_throttled"}


@pytest.mark.property
def test_rollout_refusals_depend_on_the_last_answer_and_the_tool_bearing_subsequence():
    # Derive the count from the completed history independently of the observer's incremental counters.
    def expected(turns, trial_failed):
        main = [status for status, tools in turns if tools] or [status for status, _ in turns]
        outstanding = [
            status
            for index, status in enumerate(main)
            if status == 402 or (status == 429 and 200 not in main[index + 1 :])
        ]
        if trial_failed and not outstanding and turns[-1][0] in (402, 429):
            outstanding = [turns[-1][0]]
        reason = None
        if outstanding:
            last = outstanding[-1]
            reason = ModelCallRefusal(PAYMENT if last == 402 else RATE, last, None).reason(len(outstanding))
        return reason, main.count(200)

    def check(turns):
        endpoints = UnreachableEndpoints()
        pending = PendingCalls()
        calls = RolloutCalls(endpoints, rollout(), 1, pending)
        try:
            for index, (status, tools) in enumerate(turns):
                calls.call_captured(timed_turn(status, 1000.0 + index, 0.2, with_tools=tools))
        finally:
            calls.close()
        assert pending.wait_at_most(0, timeout_seconds=30)
        assert len(endpoints.calls) == len(turns)
        for failed in (False, True):
            assert (calls.refusal(trial_failed=failed), calls.answered) == expected(turns, failed), (turns, failed)

    for turns in product(product((200, 402, 429), (False, True)), repeat=3):
        check(turns)
    check([(200, True), (402, True), (200, [])])
    check([(402, False), (200, True), (429, False), (200, True)])
    for burst in (1, 4, 7):
        check([(429, True)] * burst + [(200, True), (429, True), (200, True)])


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from([200, 402, 429, 500, 502, 503]), st.integers(0, 1000), st.integers(1, 500)),
        min_size=1,
        max_size=12,
    )
)
@example([(200, 0, 10)])
@example([(200, 0, 10), (429, 10, 1), (200, 11, 10)])
@example([(200, 0, 500), (502, 500, 10), (200, 510, 490)])
@example([(200, 0, 300), (502, 300, 10), (200, 310, 300), (503, 610, 10), (500, 620, 10), (200, 630, 370)])
@example([(200, 0, 400), (502, 400, 300), (200, 700, 300)])
@example([(200, 0, 990), (503, 990, 1)])
@example([(502, 0, 49), (200, 999, 1)])
@example([(502, 0, 50), (200, 999, 1)])
@example([(502, 490, 50), (200, 0, 1000)])
def test_failure_result_matches_every_prefix_including_gaps_and_overlaps(turns):
    endpoints = UnreachableEndpoints()
    pending = PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 1, pending)
    try:
        for index, (status, start, duration) in enumerate(turns):
            calls.call_captured(timed_turn(status, 1000.0 + start, duration))
            expected = expected_service_failure(turns[: index + 1])
            assert calls.service_failure() == expected
            assert calls.answered == sum(code == 200 for code, _, _ in turns[: index + 1])
    finally:
        calls.close()
    assert calls.service_failure() == expected
    answered = sum(status == 200 for status, _, _ in turns)
    assert calls.answered == answered
    refusal = calls.refusal(True)
    # A response captured after close cannot change the verdict or enter the stored history.
    for status in (200, 429, 502):
        calls.call_captured(timed_turn(status, 3000.0, 1.0))
        assert (calls.next_index, calls.submitted, calls.answered) == (len(turns), len(turns), answered)
        assert (calls.service_failure(), calls.refusal(True)) == (expected, refusal)
    assert pending.wait_at_most(0, timeout_seconds=30)
    assert [call.summary.index for call in endpoints.calls] == list(range(len(turns)))


def expected_service_failure(turns):
    # Compare with the whole wall-clock interval, including gaps and overlapping calls.
    span = max(start + duration for _, start, duration in turns) - min(start for _, start, _ in turns)
    failures = [duration for status, _, duration in turns if status >= 500]
    failed_last = turns[-1][0] >= 500
    expected = None
    if failed_last or 20 * sum(failures) >= span:
        last = ", the last one among them" if failed_last else ""
        expected = (
            f"the inference service failed {len(failures)} of {len(turns)} model calls{last}, which "
            f"took {sum(failures)} s of {span} s of model calls; the rollout has no score"
        )

    return expected


@pytest.mark.integration
@pytest.mark.parametrize("prefix", [0, 3])
def test_close_includes_the_inflight_call_and_rejects_every_later_submission(monkeypatch, prefix) -> None:
    endpoints = UnreachableEndpoints()
    calls = RolloutCalls(endpoints, rollout(), 1, PendingCalls())
    for index in range(prefix):
        calls.call_captured(timed_turn(200, 980.0 + index, 1.0))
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
    calls.call_captured(timed_turn(502, 1002.0, 1.0))
    calls.close()
    calls.writer.shutdown(wait=True)
    assert (close_waited, submitted_at_close, errors) == (True, [prefix + 1], [])
    assert [call.summary.index for call in endpoints.calls] == list(range(prefix + 1))
    assert calls.answered == calls.submitted == prefix + 1 and calls.service_failure() is None


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(failures=st.integers(1, 8), reverse=st.booleans(), replays=st.integers(1, 3))
@example(1, False, 1)
def test_delayed_writer_replays_cannot_duplicate_synchronous_fallbacks(failures, reverse, replays):
    endpoints = UnreachableEndpoints()
    pending = PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 1, pending)
    queued: list[tuple] = []

    def queued_without_thread(*args):
        # The executor queues the call, and then the start of its thread fails.
        queued.append(args)
        raise RuntimeError("can't start new thread")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calls.writer, "submit", queued_without_thread)
        for index in range(failures):
            calls.call_captured(timed_turn(200, 1000.0 + index, 1.0))
            assert pending.count == 0
            assert [call.summary.index for call in endpoints.calls] == list(range(index + 1))
    assert len(queued) == failures
    for _ in range(replays):
        for keep, *args in reversed(queued) if reverse else queued:
            keep(*args)
    calls.call_captured(timed_turn(200, 1010.0, 1.0))
    calls.close()
    calls.writer.shutdown(wait=True)
    assert [call.summary.index for call in endpoints.calls] == list(range(failures + 1))
    assert (calls.submitted, pending.count) == (failures + 1, 0)


@pytest.mark.property
@pytest.mark.parametrize(("route", "ending"), list(STREAMS))
@settings(max_examples=6, deadline=None)
@given(widths=st.lists(st.integers(1, 256), min_size=1, max_size=8))
@example(widths=[1])
@example(widths=[4096])
def test_stream_completion_and_retry_decisions_are_independent_of_chunk_boundaries(route, ending, widths):

    wire = STREAMS[route, ending]
    whole = SSEAccumulator()
    whole.feed(wire)
    whole.finish()
    reader = SSEAccumulator()
    offset = 0
    for width in cycle(widths):
        reader.feed(wire[offset : offset + width])
        offset += width
        if offset >= len(wire):
            break
    reader.finish()
    assert reader.completion == whole.completion

    endpoints = UnreachableEndpoints()
    pending = PendingCalls()
    calls = RolloutCalls(endpoints, rollout(), 1, pending)
    request = {"messages": [], "stream": True, "tools": [{"type": "function", "function": {"name": "bash"}}]}
    try:
        calls.call_captured(timed_turn(200, 1000.0, 10.0, with_tools=True))
        calls.call_captured(CapturedTurn("", route, 200, request, reader.completion, None, True, 1.0, at=1011.0))
        if ending == "complete":
            assert (calls.answered, calls.service_failure()) == (2, None)
        else:
            assert calls.answered == 1
            assert calls.service_failure() == (
                "the inference service failed 1 of 2 model calls, the last one among them, which took 1 s of 11 s of "
                "model calls; the rollout has no score"
            )
        # A later success brings the time lost to a cut stream below five percent.
        calls.call_captured(timed_turn(200, 1011.0, 10.0, with_tools=True))
    finally:
        calls.close()
    assert calls.service_failure() is None
    assert calls.answered == (3 if ending == "complete" else 2)
    assert pending.wait_at_most(0, timeout_seconds=30)
    assert [call.summary.index for call in endpoints.calls] == [0, 1, 2]


@pytest.mark.integration
@pytest.mark.parametrize("recovery_attempt", [2, 3, None])
def test_only_provider_recovery_before_retry_exhaustion_can_turn_an_outage_into_a_score(
    tmp_path, monkeypatch, recovery_attempt
):
    # The endpoint sends a call again after a 502; a short wait keeps those tries fast.
    monkeypatch.setattr(artifact_endpoint, "TRANSIENT_FIRST_WAIT_SECONDS", 0.01)
    # The trial ends without an agent error, and its verifier writes 0, as a verifier does for work never done.
    lab = CallingLab(2, reward=0.0, fails_after_refusal=False)
    broken = (502, {"error": {"message": "the engine stopped"}}, {})
    replies = [ANSWER, broken]
    with scripted_provider(replies) as (url, _):
        queue, (value,), worker, _ = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        # The attempt failed with no score, and the rollout waits for another attempt.
        assert lab.statuses == [200, 502]
        assert (item.state, item.attempt_count, item.result) == ("queued", 1, None)
        assert "the inference service failed 1 of 2 model calls, the last one among them" in (item.error or "")

        for attempt in (2, 3):
            if attempt == recovery_attempt:
                replies[-1] = ANSWER
            assert worker.run_once()
            item = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert item.attempt_count == lab.runs == attempt
            if attempt == recovery_attempt:
                assert item.state == "finished" and RolloutScore.from_json(item.result["score"]).value == 0.0
                break
            assert item.result is None and item.state == ("failed" if attempt == 3 else "queued")
        assert not worker.run_once()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    kind=st.sampled_from(["missing", "nonfinite", "oversized", "ambiguous", "valid"]),
    score=st.floats(0, 1),
    invalid=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
@example("missing", 0.0, float("inf"))
@example("nonfinite", 1.0, float("nan"))
@example("nonfinite", 0.0, float("inf"))
@example("oversized", 1.0, float("inf"))
@example("ambiguous", 1.0, float("inf"))
@example("valid", 0.0, float("inf"))
def test_invalid_verifier_outputs_fail_once_while_finite_zero_is_a_real_score(kind, score, invalid):
    class RewardLab(CallingLab):
        async def run(self, task_path, agent, *, key, tags, overrides):
            row = await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)
            if kind == "oversized":
                return replace(row, rewards={"reward": 10**5000})
            if kind == "ambiguous":
                return replace(row, rewards={"correctness": score, "style": score})
            return row

    reward = None if kind == "missing" else invalid if kind == "nonfinite" else score
    lab = RewardLab(1, reward=reward)
    with TemporaryDirectory() as root, scripted_provider([ANSWER]) as (url, bodies):
        queue, (value,), worker, _ = provider_rollouts(Path(root), url, lab)
        assert worker.run_once() and not worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert item.attempt_count == lab.runs == len(bodies) == 1
        if kind == "valid":
            assert item.state == "finished" and item.error is None
            assert RolloutScore.from_json(item.result["score"]).value == score
            return
        assert item.state == "failed" and item.result is None
        assert item.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": "verifier_failed"}
        if kind == "oversized":
            assert item.error == "the verifier gave no finite reward: {'reward': <int too large to format>}"
        elif kind == "ambiguous":
            assert item.error == "the verifier wrote correctness, style and no reward entry"
        else:
            rewards = {} if reward is None else {"reward": reward}
            assert item.error == f"the verifier gave no finite reward: {rewards}"


@pytest.mark.integration
@pytest.mark.parametrize("order", [(0,), (1,), (0, 1), (1, 0)])
def test_transient_failures_are_invisible_to_the_agent_and_its_call_history(tmp_path, monkeypatch, order):
    monkeypatch.setattr(artifact_endpoint, "RATE_LIMIT_FIRST_WAIT_SECONDS", 0.01)
    busy = (429, {"error": {"message": "No deployments available for selected model"}}, {"Retry-After": "0"})
    # An answer whose body has an error code is still an answer.
    answer = (200, {**ANSWER[1], "error": {"code": "payment_required"}}, {})
    lab = CallingLab(1, reward=1.0)
    failures = [busy, (*IN_FLIGHT[:2], {"Retry-After": "0"})]
    with scripted_provider([*(failures[i] for i in order), answer]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, value.item_id())
    assert (item.state, item.attempt_count, RolloutScore.from_json(item.result["score"]).value) == ("finished", 1, 1.0)
    assert lab.runs == 1 and len(bodies) == len(order) + 1 and all(b == bodies[0] for b in bodies)
    assert lab.statuses == [200] and kept_codes(worker, artifacts) == [(200, "payment_required")]


@pytest.mark.integration
@pytest.mark.parametrize("wait", [600, 900])
def test_backoff_applies_to_all_following_rollouts_on_the_same_route(tmp_path, wait):
    busy = (429, {"error": {"message": "concurrency limit"}}, {"Retry-After": str(wait)})
    lab = CallingLab(2, reward=0.0)
    with scripted_provider([busy]) as (url, bodies):
        queue, (first, *following), worker, _ = provider_rollouts(tmp_path, url, lab, repeats=4)
        started = time.monotonic()
        assert worker.run_once()
        # The agent got the refusal at once, and its second call reached no provider: the route is cooling down.
        assert lab.statuses == [429, 429] and len(bodies) == 1 and time.monotonic() - started < 30
        failed = queue.read(EVALUATIONS_QUEUE, first.item_id())
        assert (failed.state, failed.attempt_count, lab.runs) == ("failed", 1, 1)
        reason = RATE_LIMITED_ERROR.fullmatch(failed.error)
        assert reason is not None and wait - 10 <= int(reason.group(1)) <= wait

        for value in following:
            assert queue.read(EVALUATIONS_QUEUE, value.item_id()).state == "queued"
            assert worker.run_once()
            item = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert item.state == "failed" and item.attempt_count == 1
            assert len(bodies) == 1
        assert not worker.run_once()
        assert queue.read(EVALUATIONS_QUEUE, first.item_id()) == failed


@pytest.mark.integration
@pytest.mark.parametrize("reason", ["budget", "access", "moderation"])
def test_only_a_moderation_403_gets_a_new_attempt_after_the_provider_recovers(tmp_path, reason):
    metadata = {"metadata": {"limit_source": "openrouter_workspace_budget"}} if reason == "budget" else {}
    refusal = MODERATED_403 if reason == "moderation" else {"error": {"code": 403, "message": "Forbidden", **metadata}}
    lab = CallingLab(1, reward=0.0)
    with scripted_provider([(403, refusal, {}), ANSWER]) as (url, bodies):
        queue, (value,), worker, artifacts = provider_rollouts(tmp_path, url, lab)
        assert worker.run_once()
        item = queue.read(EVALUATIONS_QUEUE, value.item_id())
        assert lab.statuses == [403] and len(bodies) == item.attempt_count == 1
        if reason == "moderation":
            assert item.state == "queued" and kept_codes(worker, artifacts) == [(403, None)]
            assert worker.run_once()
            scored = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert scored.state == "finished" and scored.attempt_count == 2
            assert RolloutScore.from_json(scored.result["score"]).value == 0.0
            assert lab.statuses == [403, 200] and len(bodies) == 2
            return
        assert item.state == "failed" and not worker.run_once()
        assert len(bodies) == lab.runs == 1
    if reason == "budget":
        assert item.error == (
            "the model provider refused 1 of the rollout's model calls, the last one with HTTP 403 "
            "(payment_required). Check the provider's spending cap, or wait until it resets, before retrying."
        )
        assert kept_codes(worker, artifacts) == [(403, "payment_required")]
        return
    # Any other 403 refuses access, so another sandbox would meet the same refusal.
    assert (item.error, kept_codes(worker, artifacts)) == (ACCESS_ERROR.format(status=403), [(403, "access_denied")])


@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(
    kinds=st.lists(st.sampled_from(["ok", "busy", "label", "missing", "number", "empty", "blank"]), max_size=12),
    limit=st.integers(1, 6),
    space=st.sampled_from(["over", "exact", "short"]),
)
@example(["label", "blank", "missing", "time", "number", "empty", "busy", "ok"], 2, "over")
@example(["nested", "huge", "ok"], 3, "exact")
@example(["ok"], 2, "short")
def test_verifier_keeps_the_valid_prefix_and_respects_a_shared_byte_budget(kinds, limit, space):
    lines = {
        "ok": judge_call(),
        "label": judge_call(label="judge:fidelity"),
        "busy": judge_call(status=503, response={"error": "busy"}),
        "blank": "",
        "missing": "[1, 2]",
        "time": judge_call(started_at="noon"),
        "number": judge_call(path=7),
        "empty": judge_call(label=""),
        "nested": "[" * 100_000,
        "huge": judge_call(started_at=10**400),
    }
    good = {"ok": (200, None, 7), "label": (200, "judge:fidelity", 7), "busy": (503, None, None)}
    expected = [good[kind] for kind in kinds if kind in good][:limit]
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        trial = Path(root)
        assert verifier_output(None, rollout(), 1) == ([], [], 0)
        assert verifier_output(trial, rollout(), 1) == ([], [], 0)
        judge = trial / "verifier" / "judge"
        judge.mkdir(parents=True)
        calls_file = judge / "calls.jsonl"
        calls_file.write_text("\n".join(lines[kind] for kind in kinds))
        bad, valid = judge / "trajectory-a.json", judge / "trajectory-b.json"
        bad.write_text(lines["nested"] if "nested" in kinds else '{"schema_version": "ATIF-v1.4"}')
        valid.write_text(json.dumps(ATIF))
        outside = trial / "outside.json"
        outside.write_bytes(valid.read_bytes())
        (judge / "trajectory-c.json").symlink_to(outside)
        budget = sum(path.stat().st_size for path in (calls_file, bad, valid))
        patch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_CALLS", limit)
        patch.setattr(
            "reef.evaluation.service.calls.MAX_VERIFIER_BYTES", budget + {"short": -1, "exact": 0, "over": 1024}[space]
        )
        calls, trajectories, skipped = verifier_output(trial, rollout(), 2)
        assert [
            (c.summary.index, c.summary.status, c.summary.label, c.summary.prompt_tokens, c.summary.caller)
            for c in calls
        ] == [(i, *summary, "verifier") for i, summary in enumerate(expected)]
        assert [(t.index, t.name) for t in trajectories] == ([] if space == "short" else [(0, valid.name)])
        assert skipped == len(kinds) - kinds.count("blank") - len(expected) + 2 + int(space == "short")


@pytest.mark.property
def test_each_failed_verifier_write_leaves_every_other_index_intact(tmp_path, caplog):
    judge = tmp_path / "verifier" / "judge"
    judge.mkdir(parents=True)

    for count in range(2, 6):
        (judge / "calls.jsonl").write_text("\n".join([judge_call(), "{}", *[judge_call()] * (count - 1)]))
        for rejected in range(count):
            caplog.clear()
            endpoints = UnreachableEndpoints(refused_index=rejected)
            worker = ServedWorker(memory_coordination().work_queue, endpoints, worker_id="w")
            worker.records.keep_verifier_output(rollout(), 1, tmp_path)
            assert [call.summary.index for call in endpoints.calls] == [i for i in range(count) if i != rejected]
            assert "skipped 1 verifier lines or files of rollout evaluation_rollout:e1:00002:00000" in caplog.text
            assert (
                f"could not keep verifier call {rejected} of rollout evaluation_rollout:e1:00002:00000" in caplog.text
            )


@pytest.mark.property
def test_lease_loss_wins_over_shutdown_and_only_unfinished_work_is_cancelled(monkeypatch):
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)

    async def check(ended, lost, stopped):
        lease, shutdown = threading.Event(), threading.Event()
        cleanup = []

        def signal():
            if lost:
                lease.set()
            if stopped:
                shutdown.set()

        async def trial():
            signal()
            try:
                await asyncio.get_running_loop().create_future()
            finally:
                cleanup.append("cancelled")

        if ended:
            work = asyncio.get_running_loop().create_future()
            work.set_result("scored")
            signal()
        else:
            work = asyncio.create_task(trial())
        async with asyncio.timeout(10):
            if ended and not lost:
                assert await run_while_held(work, lease, shutdown) == "scored"
            else:
                with pytest.raises(WorkLeaseLostError if lost else WorkerStoppedError):
                    await run_while_held(work, lease, shutdown)
        assert work.done() and work.cancelled() is not ended
        assert cleanup == ([] if ended else ["cancelled"])

    async def all_schedules():
        for ended, lost, stopped in product((False, True), repeat=3):
            if ended or lost or stopped:
                await check(ended, lost, stopped)

    asyncio.run(all_schedules())


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.integers(1, 4))
@example(1)
def test_a_cancel_during_the_stop_of_a_trial_neither_cuts_its_cleanup_nor_gets_lost(cancels):
    async def run():
        stopped, cleaning, release = threading.Event(), asyncio.Event(), asyncio.Event()
        cleaned = []

        async def trial():
            stopped.set()
            try:
                await asyncio.sleep(60)
            finally:
                cleaning.set()
                await release.wait()
                cleaned.append(True)

        caller = asyncio.create_task(run_while_held(trial(), threading.Event(), stopped))
        async with asyncio.timeout(10):
            await cleaning.wait()
            for _ in range(cancels):
                caller.cancel()
                await asyncio.sleep(0)
            release.set()
            (outcome,) = await asyncio.gather(caller, return_exceptions=True)
        return outcome, cleaned

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
        outcome, cleaned = asyncio.run(run())
    assert isinstance(outcome, asyncio.CancelledError)
    assert cleaned == [True]


@pytest.mark.integration
@pytest.mark.parametrize("initial", ["ready", "busy", "timeout", "failure"])
def test_template_retry_reuses_stored_files_until_the_queue_commits_one_success(monkeypatch, tmp_path, initial):
    pytest.importorskip("e2b")
    monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_FIRST_RETRY_S", 0.01)

    class ViewEndpoints(OpenEndpoints):
        def task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            raise AssertionError("the trials' view waits until the task's template build is done")

        def stored_task_version(self, rollout: EvaluationRollout) -> tuple[Path, str | None]:
            return self.task_directory(rollout), rollout.task_digest

    timeout = TimeoutError("the template was waiting after 600 s")
    failure = ReefError("template build of add failed")
    outcomes = {"ready": [], "busy": [timeout], "timeout": [timeout], "failure": [failure]}[initial]
    builds = TemplateBuilds(*outcomes, None)
    monkeypatch.setattr("reef.execution.sandbox.e2b.trial.build_task_template", builds)
    queue = memory_coordination().work_queue
    endpoints = ViewEndpoints(tmp_path / "tasks")
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, "s", TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="w")

    with monkeypatch.context() as patch:
        if initial == "timeout":
            patch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.3)
            patch.setattr("reef.evaluation.service.template_worker.TEMPLATE_FIRST_RETRY_S", 1)
        assert worker.run_once()
    expected_attempts = 1
    if initial in ("timeout", "failure"):
        item = queue.read(EVALUATIONS_QUEUE, item_id)
        expected = "the template of task 'add' was not ready after 0 s" if initial == "timeout" else str(failure)
        assert item.state == "queued" and expected in str(item.error)
        assert item.attempt_count == 1
        replacement = TaskTemplateWorker(queue, endpoints, DockerfileTemplateBuilder(), worker_id="other")
        assert replacement.run_once()
        expected_attempts += 1
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert (item.state, item.attempt_count) == ("finished", expected_attempts)
    assert not worker.run_once()
    assert builds.paths == [endpoints.task_directory(value)] * (len(outcomes) + 1)


def hold_time_until(patch: pytest.MonkeyPatch, queue: SQLWorkQueue, started: Callable[[], object]) -> None:
    """Keep the clocks of ``queue`` and of the template worker at this moment until ``started`` gives a true value.

    However long a busy machine takes to come to the build, a short deadline has not passed before it."""
    held, held_time = time.monotonic(), time.time()
    clock = SimpleNamespace(monotonic=lambda: time.monotonic() if started() else held)
    patch.setattr("reef.evaluation.service.template_worker.time", clock)
    patch.setattr(queue.database, "current_time", lambda: time.time() if started() else held_time)


@pytest.mark.integration
@pytest.mark.parametrize("behavior", [*DEADLINE_BEHAVIORS, "expired lookup"])
def test_template_deadline_covers_lookup_and_build_and_fences_late_results(monkeypatch, tmp_path, behavior):
    endpoints = OpenEndpoints(tmp_path)
    resolve = endpoints.task_version

    def slow_lookup(rollout):
        time.sleep(0.05)
        return resolve(rollout)

    if behavior == "expired lookup":
        monkeypatch.setattr(endpoints, "task_version", slow_lookup)
        monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.02)
        builder = RecordedBuilder()
    else:
        monkeypatch.setattr("reef.evaluation.service.template_worker.TEMPLATE_WAIT_S", 0.3)
        builder = DeadlineBuilder(behavior)
    queue = memory_coordination().work_queue
    if behavior != "expired lookup":
        hold_time_until(monkeypatch, queue, lambda: builder.calls)
    value = e2b_rollout()
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    worker = TaskTemplateWorker(queue, endpoints, builder, worker_id="w")
    assert worker.run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)

    assert (item.state, item.attempt_count) == ("queued", 1)
    assert "was not ready" in str(item.error)
    if behavior == "expired lookup":
        assert not builder.builds
    else:
        assert builder.calls == [value.task_name]
        assert builder.cancelled.is_set() == (behavior != "busy")
    recovered = RecordedBuilder()
    assert TaskTemplateWorker(queue, OpenEndpoints(tmp_path), recovered, worker_id="fresh").run_once()
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert (item.state, item.attempt_count) == ("finished", 2)
    assert len(recovered.builds) == 1 and not worker.run_once()


@pytest.mark.property
def test_template_builds_are_bound_to_the_current_owner_and_legacy_requests_require_no_queued_owner(tmp_path):
    owners = (None, "workspace-7", "workspace-9")
    for queued, current in product(owners, repeat=2):
        detail = f"has the owner '{current}' now" if current else "has no owner now"
        error = None if queued in (None, current) else f"{detail}, not '{queued}'"
        check_build_owner(tmp_path / f"{queued}-{current}", queued, current, error)


def check_build_owner(tmp_path, queued_owner, record_owner, error):
    queue = memory_coordination().work_queue
    # The scenario's name is a slug that says nothing of its owner.
    value = replace(e2b_rollout(), scenario="eval-run-3f9a", owner=queued_owner)
    item_id = template_item_id(value.evaluation_id, value.task_index)
    queue.append(NewWork(EVALUATIONS_QUEUE, item_id, value.scenario, TASK_TEMPLATE_KIND, value.to_json()))
    builder = OwnerBuilder()
    worker = TaskTemplateWorker(queue, OwnedEndpoints(tmp_path / "tasks", record_owner), builder, worker_id="w")
    assert worker.run_once() is True
    item = queue.read(EVALUATIONS_QUEUE, item_id)
    assert not worker.run_once()
    if error is None:
        assert item.state == "finished"
        assert builder.builds == [(record_owner, "eval-run-3f9a", "add")]
        return
    assert (item.state, item.attempt_count, builder.builds) == ("failed", 1, [])
    assert error in str(item.error)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(digests=st.lists(st.binary(min_size=32, max_size=32), min_size=3, max_size=3, unique=True))
@example([bytes(32), bytes.fromhex("11" * 32), bytes.fromhex("22" * 32)])
def test_template_and_trial_agree_on_the_selected_version_and_reject_mismatches(digests):
    with TemporaryDirectory() as root:
        for pinned, resolver in product((False, True), ("base", "explicit")):
            check_task_version(Path(root) / f"{pinned}-{resolver}", pinned, resolver, digests)


def check_task_version(tmp_path, pinned, resolver, digests):
    tmp_path.mkdir()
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
    current_digest, admitted_digest, explicit_digest = (value.hex() for value in digests)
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

    if pinned:

        class WrongVersionEndpoints(OwnedEndpoints):
            def task_version(self, rollout):
                return self.task_directory(rollout), current_digest

        wrong = EvaluationRolloutWorker(
            memory_coordination().work_queue, WrongVersionEndpoints(tmp_path, "workspace-7"), worker_id="w"
        )
        with pytest.raises(ItemFailedError, match="returned different files"):
            wrong.score(replace(rollout(), task_digest=admitted_digest), threading.Event(), 1)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("template_error", "reason"),
    [
        ("the registry holds no image of task add", "the registry holds no image of task add"),
        (None, "the queue no longer holds its template item"),
    ],
)
def test_missing_and_failed_templates_block_duplicate_delivery_before_sandbox_or_serving(
    tmp_path, template_error, reason
):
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

    restarted = ServingRefusedWorker(
        queue, UnreachableEndpoints(), worker_id="evaluation-2", lab=lab, rollout_preparer=preparer
    )
    assert not restarted.run_once()
    assert queue.read(EVALUATIONS_QUEUE, value.item_id()) == failed
    assert not preparer.events and not (tmp_path / "trials").exists()


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    score=st.floats(0, 1), history=st.lists(st.integers(0, 2), min_size=1, max_size=10), offset=st.integers(0, 100000)
)
@example(0.75, [2, 0], 0)
def test_attempt_histories_preserve_each_outcome_and_reject_unknown_indices(score, history, offset):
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
        "finished",
        score=RolloutScore(score),
        trial_exception="AgentTimeoutError",
        started_at=10.0 + offset,
        ended_at=12.5 + offset,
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

    records = (finished_attempt, failed_attempt_record, deferred_attempt)
    expected = {i: records[kind] for i, kind in enumerate(history, 1)}
    wire = json.loads(json.dumps({str(i): record.to_json() for i, record in expected.items()}))
    assert parse_rollout_attempts(wire, max_attempt=len(history)) == expected
    with pytest.raises(ValueError, match="existing attempt"):
        parse_rollout_attempts({**wire, str(len(history) + 1): deferred_attempt.to_json()}, max_attempt=len(history))
    with pytest.raises(ValueError, match="canonical decimal"):
        parse_rollout_attempts({**wire, "01": deferred_attempt.to_json()}, max_attempt=len(history))


@pytest.mark.integration
def test_reopened_queue_preserves_attempt_clocks_and_causes_across_four_workers(tmp_path: Path) -> None:
    from contextlib import closing

    from reef.core.work.evaluation import (
        ATTEMPTS_METADATA,
        CAPACITY_WAIT_ERROR,
        RETRY_WAIT_METADATA,
        rollout_attempts,
        sandbox_requeue_metadata,
    )
    from tests.support.rollout_worker import SandboxErrorLab

    path = tmp_path / "coordination"
    with closing(SQLiteCoordinationDatabase(path)) as database:
        queue = SQLWorkQueue(database, max_attempts={EVALUATIONS_QUEUE: 8})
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

    with closing(SQLiteCoordinationDatabase(path)) as reopened:
        persisted = SQLWorkQueue(reopened, max_attempts={EVALUATIONS_QUEUE: 8}).read(
            EVALUATIONS_QUEUE, value.item_id()
        )
        assert persisted == handed
        assert rollout_attempts(persisted) == recorded
        assert recorded[2].cause == "sandbox_start_failed"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("raw_error", "expected"),
    [
        ("  caf\udce9 \n", "caf\\udce9"),
        ("a\x00b", "a\\x00b"),
    ],
)
def test_defer_handoff_and_failure_escape_errors_consistently_across_database_reopen(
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

    path = tmp_path / "coordination"
    with closing(SQLiteCoordinationDatabase(path)) as database:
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

    with closing(SQLiteCoordinationDatabase(path)) as reopened:
        persisted = SQLWorkQueue(reopened, max_attempts={EVALUATIONS_QUEUE: 3}).read(
            EVALUATIONS_QUEUE, value.item_id()
        )
        assert persisted is not None
        assert persisted.error == expected and rollout_attempts(persisted) == recorded
        assert raw_error not in json.dumps(persisted.metadata, ensure_ascii=False)


@pytest.mark.property
def test_each_blank_handoff_records_the_fallback_in_the_queue_attempt_history_and_log(tmp_path, caplog):
    from collections.abc import Mapping
    from contextlib import closing

    from reef.core.work.evaluation import ATTEMPTS_METADATA, rollout_attempts, sandbox_requeue_metadata

    expected = "the worker handed the attempt back"
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={EVALUATIONS_QUEUE: 6})
        value = rollout()
        queue.append(NewWork(EVALUATIONS_QUEUE, value.item_id(), "s", EVALUATION_ROLLOUT_KIND, value.to_json()))
        worker = ServedWorker(queue, OpenEndpoints(tmp_path / "tasks"), worker_id="w1")

        for attempt, raw_reason in enumerate(("   \n ", "", "\t", "\r \n", "\u2003"), 1):
            caplog.clear()
            held = queue.take(EVALUATIONS_QUEUE, "w1", [EVALUATION_ROLLOUT_KIND])
            assert held is not None and held.attempt_count == attempt
            with caplog.at_level("INFO", logger="reef.execution.workers"):
                worker.give_back_handed_back(held, raw_reason, sandbox_requeue_metadata(held))
            handed = queue.read(EVALUATIONS_QUEUE, value.item_id())
            assert handed is not None and handed.error == expected
            raw_attempts = handed.metadata[ATTEMPTS_METADATA]
            assert isinstance(raw_attempts, Mapping)
            entry = raw_attempts[str(attempt)]
            assert isinstance(entry, Mapping)
            assert entry["error"] == expected
            history = rollout_attempts(handed)
            assert list(history) == list(range(1, attempt + 1))
            assert all(record.error == expected and record.outcome == "handed_back" for record in history.values())
            assert expected in caplog.text

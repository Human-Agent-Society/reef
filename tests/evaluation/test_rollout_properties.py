"""Model the call history of one rollout and check the score recorded for its attempt."""

import errno
import json
import math
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from harbor.models.trial.error_policy import ERROR_POLICIES
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.scores import CAUSE_ACTIONS, OTHER_FAILURE_CAUSE, TRIAL_EXCEPTION_CAUSES
from reef.core.work.evaluation import (
    ATTEMPTS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    EvaluationRollout,
    RolloutResult,
    parse_rollout_attempts,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.calls import PendingCalls, RolloutCalls, verifier_output
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.rollout_results import attempt_metadata, trial_result
from reef.execution.workers import ItemAttemptFailedError, ItemDeferredError, ItemFailedError
from reef.harness.harbor.rollouts import TaskRolloutRunner, missing_reward_error, rollout_reward
from reef.protocol.samples.generator import TaskRollout
from tests.support.rollout_worker import UnreachableEndpoints, candidate_artifacts, rollout, timed_turn

STATUS = st.sampled_from([200, 402, 421, 429, 500, 503])
CALL = st.tuples(STATUS, st.booleans(), st.integers(1, 100))


def is_lost(status: int) -> bool:
    """Whether ``status`` is a failure of the inference service: 421 says that the engine no longer holds the model."""
    return status >= 500 or status == 421


# Fixes: 961e23d1a, 4d0a2b544, a3356a569, 4b30b4aae
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(CALL, min_size=1, max_size=15), st.booleans(), STATUS)
@example([(402, True, 1), (200, True, 1), (200, False, 1)], False, 200)
@example([(429, True, 1), (200, False, 1)], False, 200)
@example([(429, True, 1), (402, True, 1)], False, 200)
@example([(402, True, 1), (429, True, 1), (200, True, 1)], False, 200)
@example([(500, True, 1), (200, True, 19)], False, 200)
@example([(200, True, 1), (421, True, 1)], False, 200)
@example([(200, True, 1), (402, False, 1)], True, 500)
def test_only_completed_calls_before_close_count_for_the_score(history, failed, late_status):
    """Model lasting refusals, rate-limit recovery, service downtime, and late arrivals independently."""
    endpoints = UnreachableEndpoints()
    calls = RolloutCalls(endpoints, rollout(), 1, PendingCalls())
    elapsed = 0
    try:
        for status, tools, duration in history:
            turn = timed_turn(status, elapsed, duration, with_tools=tools)
            calls.call_captured(replace(turn, response={**(turn.response or {}), "training": {"tokens": [elapsed]}}))
            elapsed += duration
    finally:
        calls.close()
    calls.call_captured(timed_turn(late_status, elapsed, 1, with_tools=True))
    assert calls.pending.wait_at_most(0, timeout_seconds=5)
    assert [c.summary.index for c in endpoints.calls] == list(range(len(history)))
    assert calls.submitted == calls.next_index == len(history)

    main = [s for s, tools, _ in history if tools] or [s for s, _, _ in history]
    assert calls.answered == main.count(200)
    last_answer = max((i for i, status in enumerate(main) if status == 200), default=-1)
    refusals = [s for i, s in enumerate(main) if s == 402 or (s == 429 and i > last_answer)]
    if failed and not refusals and history[-1][0] in (402, 429):
        refusals.append(history[-1][0])
    failure = calls.refusal_and_cause(trial_failed=failed)
    if refusals:
        assert failure is not None
        causes = {402: "provider_credit", 429: "provider_throttled"}
        assert failure[1] == causes[refusals[-1]]
        assert f"last one with HTTP {refusals[-1]}" in failure[0]
        assert f"refused {len(refusals)} of" in failure[0]
    else:
        assert failure is None
    lost = sum(duration for status, _, duration in history if is_lost(status))
    assert (calls.service_failure() is not None) == (is_lost(history[-1][0]) or lost * 20 >= elapsed)
    started = 0
    for call, (status, tools, duration) in zip(endpoints.calls, history, strict=True):
        row = call.to_json()
        assert (row["caller"], row["started_at"], row["duration_s"], row["status"]) == (
            "agent",
            started,
            duration,
            status,
        )
        assert bool(row["request"].get("tools")) == tools
        assert "training" not in row["response"]
        started += duration
    # Provider failures take precedence over any reward that the verifier recorded.
    with TemporaryDirectory() as work:
        runner = TaskRolloutRunner(reef_url="http://localhost", scenario="s", model="m", work_dir=Path(work))
        result = TaskRollout(
            Path("task"), "task", "r", 1.0, {"reward": 1.0}, "error" if failed else "", (), 0, (), None
        )
        cause = (
            causes[refusals[-1]]
            if refusals
            else "provider_unavailable"
            if is_lost(history[-1][0]) or lost * 20 >= elapsed
            else "harness_error"
            if 200 not in main
            else None
        )
        if cause:
            with pytest.raises(ItemAttemptFailedError) as caught:
                trial_result(1, runner, result, calls, None)
            assert caught.value.metadata[FAILURE_CAUSE_METADATA] == {"attempt": 1, "cause": cause}
        else:
            assert trial_result(1, runner, result, calls, None).score.value == 1.0


INVALID = st.sampled_from([None, True, "0", float("inf"), float("nan")]) | st.integers(309, 5000).map(
    lambda power: 10**power
)


# Fixes: a9ff8f3e9, 7b19dcc52, b9905855d, 18b3c6f60
@pytest.mark.property
@settings(deadline=None, max_examples=50)
@given(
    st.one_of(
        st.just({}),
        st.just({"tests": 1, "passed": 1}),
        st.fixed_dictionaries({"reward": INVALID | st.floats(allow_nan=False, allow_infinity=False)}),
        st.fixed_dictionaries({"reward": st.floats(allow_nan=False, allow_infinity=False), "cost": INVALID}),
    ),
    st.booleans(),
    st.integers(1, 10),
)
@example({"reward": 10**5000}, True, 1)
@example({"reward": 1.0, "cost": 10**309}, True, 1)
@example({"reward": 0.0}, True, 2)
@example({"reward": 1.0}, False, 3)
def test_no_model_or_no_verifier_reward_cannot_score_zero(rewards, answered, attempt):
    """Failure metadata distinguishes retryable missing calls from terminal verifier failures."""
    value = rewards.get("reward")
    valid = isinstance(value, float) and math.isfinite(value)
    reward = rollout_reward(rewards)
    assert reward == (value if valid else None)
    error = missing_reward_error(rewards) or ""
    result = TaskRollout(Path("task"), "task", "r", reward, rewards, error, (), 0, (), None)
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), attempt, PendingCalls())
    try:
        if answered:
            calls.call_captured(timed_turn(200, 1, 1))
    finally:
        calls.close()
    with TemporaryDirectory() as work:
        runner = TaskRolloutRunner(reef_url="http://localhost", scenario="s", model="m", work_dir=Path(work))
        if answered and valid:
            scored = trial_result(attempt, runner, result, calls, None)
            assert scored.score.value == value
            assert scored.rewards == {"reward": value}
            assert RolloutResult.from_json(json.loads(json.dumps(scored.to_json(), allow_nan=False))) == scored
        else:
            with pytest.raises(ItemAttemptFailedError) as caught:
                trial_result(attempt, runner, result, calls, None)
            cause = "verifier_failed" if answered else "harness_error"
            assert caught.value.metadata[FAILURE_CAUSE_METADATA] == {"attempt": attempt, "cause": cause}
            assert isinstance(caught.value.error, ItemFailedError) == answered
            if not answered:
                assert "reached no model" in str(caught.value)
        # A retry with a valid reward and one answer can always be scored, including after a missed call.
        retry = RolloutCalls(UnreachableEndpoints(), rollout(), attempt + 1, PendingCalls())
        try:
            retry.call_captured(timed_turn(200, 3, 1))
        finally:
            retry.close()
        recovered = trial_result(
            attempt + 1,
            runner,
            replace(result, reward=0.0, rewards={"reward": 0.0, "other": 1.0}, error=""),
            retry,
            None,
        )
        assert recovered.score.value == 0.0 and recovered.rewards == {"reward": 0.0, "other": 1.0}


# Fixes: 543140972
@pytest.mark.property
@given(st.lists(st.text(alphabet="ab\n\r\u2028\u2029\x85", max_size=25), min_size=1, max_size=10))
@example(["a\u2028b", "\x85", "\u2029"])
def test_json_lines_of_judge_calls_preserve_unicode_separators_in_strings(messages):
    """A physical newline alone ends a JSON record. Ignore malformed rows without losing neighboring calls."""
    with TemporaryDirectory() as work:
        directory = Path(work) / "verifier/judge"
        directory.mkdir(parents=True)
        rows = [
            json.dumps({"request": {"text": text}, "duration_s": 0, "started_at": i}, ensure_ascii=False)
            for i, text in enumerate(messages)
        ]
        (directory / "calls.jsonl").write_text("\ninvalid\n".join(rows), encoding="utf-8")
        calls, _, skipped = verifier_output(Path(work), rollout(), 1)
        # The same bytes exactly fit the budget, but an extra byte rejects the complete file.
        with pytest.MonkeyPatch.context() as patch:
            size = (directory / "calls.jsonl").stat().st_size
            patch.setattr("reef.evaluation.service.calls.MAX_VERIFIER_BYTES", size)
            assert verifier_output(Path(work), rollout(), 1) == (calls, [], skipped)
            with (directory / "calls.jsonl").open("ab") as f:
                f.write(b"\n")
            assert verifier_output(Path(work), rollout(), 2) == ([], [], 1)

    assert skipped == len(messages) - 1
    assert [call.request["text"] for call in calls] == messages
    assert [call.summary.index for call in calls] == list(range(len(messages)))
    for i, call in enumerate(calls):
        row = call.to_json()
        assert (row["caller"], row["attempt"], row["started_at"], row["request"]) == (
            "verifier",
            1,
            i,
            {"text": messages[i]},
        )


# Fixes: c85700a6e
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz 0123456789", min_size=1), st.integers(1, 10))
def test_a_terminal_failed_score_keeps_the_verifier_failure_reason(error, attempt):
    """A model answered before the verifier failed. Preserve the specific diagnostic beside the failed score."""
    result = TaskRollout(Path("task"), "task", "r", None, {}, error, (), 0, (), None)
    calls = RolloutCalls(UnreachableEndpoints(), rollout(), attempt, PendingCalls())
    try:
        calls.call_captured(timed_turn(200, 1, 1))
    finally:
        calls.close()
    with TemporaryDirectory() as work:
        runner = TaskRolloutRunner(reef_url="http://localhost", scenario="s", model="m", work_dir=Path(work))
        result = replace(result, extra_instructions=(f"attempt-{attempt}",))
        failure = trial_result(attempt, runner, result, calls, "VerifierTimeoutError")
        partial = trial_result(
            attempt, runner, replace(result, reward=0.25, rewards={"reward": 0.25}), calls, "AgentTimeoutError"
        )
    assert failure.score.is_failed
    assert failure.error == error
    assert failure.trial_exception == "VerifierTimeoutError"
    for outcome in (failure, partial):
        assert RolloutResult.from_json(json.loads(json.dumps(outcome.to_json()))) == outcome
        assert outcome.extra_instructions == (f"attempt-{attempt}",) and outcome.truncated_calls == 0
    assert partial.trial_exception == "AgentTimeoutError" and partial.score.value == 0.25 and partial.error is None


@pytest.mark.property
@given(st.sampled_from(sorted(ERROR_POLICIES)))
@example("RewardFileEmptyError")
@example("VerifierOutputParseError")
def test_a_reward_file_that_harbor_cannot_read_is_a_failed_verifier_and_not_run_again(name):
    """Harbor's own table says which errors a verifier's output causes. The same output fails again."""
    policy = ERROR_POLICIES[name]
    from_verifier = name.startswith(("RewardFile", "Verifier"))
    action = CAUSE_ACTIONS[TRIAL_EXCEPTION_CAUSES.get(name, OTHER_FAILURE_CAUSE)]
    assert (TRIAL_EXCEPTION_CAUSES.get(name) == "verifier_failed") == from_verifier
    assert not from_verifier or (action == "count" and not policy.should_retry and not policy.has_valid_reward)


# Fixes: bbc001ffe, 23336d677, 0c2fef6d7
@pytest.mark.property
@settings(deadline=None)
@given(st.text("abc", min_size=1, max_size=15), st.booleans(), st.booleans(), st.integers(0, 100))
@example("add", False, False, 1)
@example("add", True, True, 0)
def test_each_worker_holds_its_local_copy_of_the_task_until_the_trial_exits(name, pinned, failed, repeat):
    digest = "f" * 64
    value = replace(rollout(repeat), task_name=name, task_digest=digest if pinned else None)
    payload = value.to_json()
    assert "task_path" not in payload
    for worker in ("first", "second"):
        directory = Path(worker) / name
        artifacts = candidate_artifacts()
        artifacts.candidate_task_for_digest.return_value = directory
        artifacts.candidate_task_version.return_value = (directory, digest)
        held = []

        @contextmanager
        def hold(path, active=held):
            active.append(path)
            try:
                yield
            finally:
                assert active.pop() == path

        artifacts.hold_task.side_effect = hold
        endpoints = LocalCandidateEndpoints(artifacts)
        with (
            pytest.raises(RuntimeError, match="trial failed") if failed else nullcontext(),
            endpoints.held_task_version(EvaluationRollout.from_json(payload)) as resolved,
        ):
            assert resolved == (directory, digest)
            assert held == [directory]
            if failed:
                raise RuntimeError("trial failed")
        assert not held
        if pinned:
            artifacts.candidate_task_for_digest.assert_called_once_with("s", name, digest, stored=False)
        else:
            artifacts.candidate_task_version.assert_called_once_with("s", name, stored=False)
        resolver = artifacts.candidate_task_for_digest if pinned else artifacts.candidate_task_version
        resolver.side_effect = OSError(errno.ENOSPC, "cache full")
        with pytest.raises(ItemDeferredError, match="waiting for task file space"), endpoints.held_task_version(value):
            pytest.fail("a deferred trial cannot start")
        artifacts.hold_task.assert_called_once_with(directory)
        resolver.side_effect = None
        with endpoints.held_task_version(value) as recovered:
            assert recovered == (directory, digest) and held == [directory]
        assert not held


@pytest.mark.property
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["deferred", "failed", "handed_back", "stopped"]),
            st.integers(-1, 1),
            st.sampled_from(["provider_credit", "sandbox_start_failed", "unknown"]),
        ),
        min_size=1,
        max_size=8,
    )
)
@example(
    [("failed", 0, "provider_credit"), ("failed", -1, "provider_credit"), ("handed_back", 0, "sandbox_start_failed")]
)
def test_only_a_current_failure_gives_the_attempt_a_cause(history):
    item = WorkItem(EVALUATIONS_QUEUE, "rollout", "s", EVALUATION_ROLLOUT_KIND, {})
    for number, (outcome, offset, cause) in enumerate(history, 1):
        item = replace(item, attempt_count=number)
        change = {FAILURE_CAUSE_METADATA: {"attempt": number + offset, "cause": cause}}
        updated = attempt_metadata(item, outcome, "reason", float(number), change)
        assert ATTEMPTS_METADATA not in change
        assert updated[FAILURE_CAUSE_METADATA] == change[FAILURE_CAUSE_METADATA]
        item = replace(item, metadata=updated)

    records = parse_rollout_attempts(item.metadata[ATTEMPTS_METADATA])
    assert list(records) == list(range(1, len(history) + 1))
    for number, (outcome, offset, cause) in enumerate(history, 1):
        expected = None
        if outcome == "failed":
            expected = cause if offset == 0 and cause != "unknown" else OTHER_FAILURE_CAUSE
        assert (records[number].outcome, records[number].cause, records[number].ended_at) == (
            outcome,
            expected,
            number,
        )

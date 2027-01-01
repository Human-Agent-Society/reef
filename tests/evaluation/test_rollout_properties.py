"""Model the call history of one rollout and check the score recorded for its attempt."""

import json
import math
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.rollout_worker import UnreachableEndpoints, candidate_artifacts, rollout, timed_turn

from reef.core.work.evaluation import FAILURE_CAUSE_METADATA, EvaluationRollout
from reef.evaluation.service.calls import PendingCalls, RolloutCalls, verifier_output
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.rollout_results import trial_result
from reef.execution.workers import ItemAttemptFailedError, ItemFailedError
from reef.harness.harbor.rollouts import TaskRolloutRunner, missing_reward_error, rollout_reward
from reef.protocol.samples.generator import TaskRollout

pytestmark = pytest.mark.unit
STATUS = st.sampled_from([200, 402, 429, 500, 503])
CALL = st.tuples(STATUS, st.booleans(), st.integers(1, 100))


# Fixes: 961e23d1a, 4d0a2b544, a3356a569, 4b30b4aae
@settings(deadline=None)
@given(st.lists(CALL, min_size=1, max_size=15), st.booleans(), STATUS)
@example([(402, True, 1), (200, True, 1), (200, False, 1)], False, 200)
@example([(429, True, 1), (200, False, 1)], False, 200)
@example([(429, True, 1), (402, True, 1)], False, 200)
@example([(402, True, 1), (429, True, 1), (200, True, 1)], False, 200)
@example([(500, True, 1), (200, True, 19)], False, 200)
@example([(200, True, 1), (402, False, 1)], True, 500)
def test_only_completed_calls_before_close_count_for_the_score(history, failed, late_status):
    """Model lasting refusals, rate-limit recovery, service downtime, and late arrivals independently."""
    endpoints = UnreachableEndpoints()
    calls = RolloutCalls(endpoints, rollout(), 1, PendingCalls())
    elapsed = 0
    try:
        for status, tools, duration in history:
            calls.call_captured(timed_turn(status, elapsed, duration, with_tools=tools))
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
    lost = sum(duration for status, _, duration in history if status >= 500)
    assert (calls.service_failure() is not None) == (history[-1][0] >= 500 or lost * 20 >= elapsed)


INVALID = st.sampled_from([None, True, "0", float("inf"), float("nan")]) | st.integers(309, 5000).map(
    lambda power: 10**power
)


# Fixes: a9ff8f3e9, 7b19dcc52, b9905855d, 18b3c6f60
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
        else:
            with pytest.raises(ItemAttemptFailedError) as caught:
                trial_result(attempt, runner, result, calls, None)
            cause = "verifier_failed" if answered else "harness_error"
            assert caught.value.metadata[FAILURE_CAUSE_METADATA] == {"attempt": attempt, "cause": cause}
            assert isinstance(caught.value.error, ItemFailedError) == answered
            if not answered:
                assert "reached no model" in str(caught.value)


# Fixes: 543140972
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
    assert skipped == len(messages) - 1
    assert [call.request["text"] for call in calls] == messages
    assert [call.summary.index for call in calls] == list(range(len(messages)))


# Fixes: c85700a6e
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
        failure = trial_result(attempt, runner, result, calls, "VerifierTimeoutError")
    assert failure.score.is_failed
    assert failure.error == error
    assert failure.trial_exception == "VerifierTimeoutError"


# Fixes: bbc001ffe, 23336d677, 0c2fef6d7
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

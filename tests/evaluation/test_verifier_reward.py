"""The shipped scorer for task directory runs: the Harbor verifier's reward from the verifier row."""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.evaluation.harness.scoring import TaskScorer, VerifierFailedError, VerifierRewardScorer, verifier_reward
from reef.harness.runs.run import TaskResult

TASK = "/tasks/openenv-00012-003-deduction"


def task_run(*events: dict[str, object], exit_code: int = 0) -> TaskResult:
    return TaskResult(exit_code=exit_code, stdout="", stderr="", trajectory=tuple(events), residue=())


def verifier(rewards, **fields):
    return {"type": "verifier", "task": TASK, "rewards": rewards, **fields}


@pytest.fixture(scope="module")
def scorer() -> TaskScorer:
    scorer = TaskScorer.from_setting("reef.plugins.evaluation:VerifierRewardScorer", setting="evaluation.scorer")
    assert isinstance(scorer, VerifierRewardScorer)
    return scorer


@pytest.mark.property
@given(st.integers(-(10**9), 10**9) | st.floats(allow_nan=False, allow_infinity=False), st.integers(0, 8))
@example(0, 0)
@example(0.25, 3)
@example(0.7, 1)
def test_configured_scorer_reads_current_and_legacy_verifier_rows(scorer, value, steps):
    # A stored summary can be stale. When present, the verifier's mapping is authoritative.
    for row in (
        {"type": "verifier", "task": TASK, "reward": value},
        verifier({"accuracy": value}, reward=None),
        verifier({"reward": value, "tests_total": 10, "tests_passed": 7}, reward=None),
    ):
        result = task_run(*([{"type": "step"}] * steps), row, {"type": "step"})
        assert scorer.score(TASK, result) == value


@pytest.mark.property
@given(st.integers(1, 255), st.integers(2, 10))
def test_an_interrupted_run_scores_zero_only_when_the_verifier_did_not_run(code, count):
    row = verifier({"reward": 1.0})
    assert verifier_reward(TASK, task_run(exit_code=code)) == 0.0
    with pytest.raises(ValueError, match=r"expected one verifier record.*found 0"):
        verifier_reward(TASK, task_run({"type": "step"}))
    with pytest.raises(ValueError, match=f"expected one verifier record.*found {count}"):
        verifier_reward(TASK, task_run(*([row] * count), exit_code=code))


@pytest.mark.integration
def test_the_configured_scorer_rejects_a_mismatched_task_or_ambiguous_reward(scorer):
    row = verifier({"reward": 1.0})
    with pytest.raises(ValueError, match="names '/tasks/other'"):
        scorer.score(TASK, task_run({**row, "task": "/tasks/other"}))
    with pytest.raises(ValueError, match=r"wrote \['tests_passed', 'tests_total'\] and no"):
        scorer.score(TASK, task_run(verifier({"tests_total": 10, "tests_passed": 7})))


@pytest.mark.property
@given(st.integers(0, 255), st.text("abc", min_size=1, max_size=10))
@example(0, "timeout")
@example(1, "failed")
def test_a_failed_verifier_never_becomes_a_scored_run(exit_code, error):
    for row in (
        verifier({}, failed=True),
        {"type": "verifier", "task": TASK},
        verifier({"reward": None}),
        verifier({"accuracy": None}),
    ):
        with pytest.raises(VerifierFailedError, match=r"wrote no reward$"):
            verifier_reward(TASK, task_run(row, exit_code=exit_code))
    failed = verifier({"reward": 1}, failed=True, error=error)
    with pytest.raises(VerifierFailedError, match=f"wrote no reward: {error}$"):
        verifier_reward(TASK, task_run(failed, exit_code=exit_code))


@pytest.mark.property
@given(st.booleans() | st.text(max_size=32) | st.sampled_from([float("nan"), float("inf"), -float("inf")]))
@example(True)
@example("1")
@example(float("nan"))
@example(float("inf"))
def test_a_non_numeric_or_non_finite_verifier_value_is_a_failure(value):
    with pytest.raises(VerifierFailedError, match="must be a finite number") as caught:
        verifier_reward(TASK, task_run(verifier({"reward": value})))
    assert str(caught.value).endswith(repr(value))

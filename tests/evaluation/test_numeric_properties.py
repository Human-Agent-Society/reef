"""Number validation across evaluation settings, partial decisions and verifier results."""

import json
from fractions import Fraction

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.harness.evaluator import EvaluationContext
from reef.evaluation.harness.policy import ComparePolicy, FloorPolicy
from reef.evaluation.harness.scoring import VerifierFailedError, verifier_reward
from reef.harness.runs.run import TaskResult

pytestmark = pytest.mark.unit


def context(timeout):
    return EvaluationContext("model", (), "adapter", None, None, "{}", "scorer", timeout, False)


def scored(row):
    result = TaskResult(
        exit_code=0, stdout="", stderr="", trajectory=({"type": "verifier", "task": "add", **row},), residue=()
    )
    return verifier_reward("add", result)


@pytest.mark.parametrize(
    ("validate", "error", "field"),
    [
        (EvaluatedActivation, ValueError, "min_mean_score"),
        (lambda n: EvaluatedActivation.from_config({"min_mean_score": n}), PluginConfigError, "min_mean_score"),
        (lambda n: EvaluatedActivation(0).decided_outcome(3, [None, n]), ValueError, "observed score"),
        (lambda n: EvaluatedActivation(0).decided_outcome(2, [], score_bounds=(n, 1)), ValueError, "score_bounds"),
        (lambda n: EvaluatedActivation(0).decided_outcome(2, [], score_bounds=(0, n)), ValueError, "score_bounds"),
        (context, ValueError, "task_timeout_s"),
        (lambda n: ComparePolicy(None, min_margin=n), ValueError, "min_margin"),
        (lambda n: FloorPolicy(None, floor_score=n), ValueError, "floor_score"),
        (lambda n: scored({"reward": n}), VerifierFailedError, "finite number"),
        (lambda n: scored({"rewards": {"reward": n, "other": 1}}), VerifierFailedError, "finite number"),
        (lambda n: scored({"rewards": {"accuracy": n}}), VerifierFailedError, "finite number"),
    ],
    ids=["threshold", "config", "observed", "low", "high", "timeout", "margin", "floor", "legacy", "primary", "sole"],
)
@given(exponent=st.integers(309, 500), sign=st.sampled_from((-1, 1)))
@example(exponent=309, sign=1)
@example(exponent=309, sign=-1)
def test_oversized_json_integers_follow_each_evaluation_error_contract(validate, error, field, exponent, sign):
    value = json.loads(f"{'-' if sign < 0 else ''}1" + "0" * exponent)
    with pytest.raises(error, match=field):
        validate(value)


@given(st.integers(1, 10**308))
@example(10**308)
@example(1)
def test_large_finite_integers_keep_their_scores_and_thresholds(value):
    threshold = EvaluatedActivation.from_config({"min_mean_score": value})
    assert threshold.min_mean_score == float(value)
    assert threshold.decided_outcome(1, [value], score_bounds=(0, float(value))) == "pass"
    assert context(value).task_timeout_s == value
    assert scored({"rewards": {"reward": value}}) == float(value)
    assert ComparePolicy(None, min_margin=value).min_margin == float(value)
    assert FloorPolicy(None, floor_score=value).floor_score == float(value)


@given(st.fractions(min_value=Fraction(1, 1000), max_value=100))
def test_compare_and_floor_policies_still_accept_positive_real_margins(value):
    assert ComparePolicy(None, min_margin=value).min_margin == float(value)
    assert FloorPolicy(None, floor_score=value).floor_score == float(value)


@given(st.integers(54, 1500), st.sampled_from((0.0, 0.14, 0.3, 0.5, 1.0)))
@example(1024, 0.5)
def test_counts_beyond_float_precision_never_decide_when_all_wins_and_all_losses_are_possible(bits, share):
    total = 1 << bits
    # Both continuations supply a score for every rollout. One reaches 1, the other 0.
    assert EvaluatedActivation(0.5, share).decided_outcome(total, []) is None
    assert EvaluatedActivation(2, share).decided_outcome(total, []) == "fail"

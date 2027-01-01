"""Number validation across evaluation settings, partial decisions and verifier results."""

import json
import math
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
from reef.protocol.evaluation.scores import PairedMeans, RolloutScore, RolloutScores
from reef.protocol.evaluation.selection import VersionScores

pytestmark = pytest.mark.property


def context(timeout):
    return EvaluationContext("model", (), "adapter", None, None, "{}", "scorer", timeout, False)


def scored(row):
    result = TaskResult(
        exit_code=0, stdout="", stderr="", trajectory=({"type": "verifier", "task": "add", **row},), residue=()
    )
    return verifier_reward("add", result)


@given(st.one_of(st.integers(2**1024, 2**2048), st.integers(309, 500).map(lambda exponent: 10**exponent)))
@example(10**309)
@example(2**1024)
def test_every_numeric_entrypoint_rejects_both_signs_of_an_overflowing_json_integer(magnitude):
    checks = (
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
        (RolloutScore.from_json, ValueError, "finite number"),
        (lambda n: PairedMeans(n, 0.0, 1, 0), ValueError, "finite numbers"),
        (lambda n: PairedMeans(0.0, n, 1, 0), ValueError, "finite numbers"),
    )
    for value in json.loads(json.dumps([magnitude, -magnitude])):
        for validate, error, field in checks:
            with pytest.raises(error, match=field):
                validate(value)


def version(value):
    return RolloutScores.by_task(["task"], [RolloutScore.scored(value)])


@given(st.integers(1, 10**308) | st.fractions(min_value=Fraction(1, 1000), max_value=100))
@example(10**308)
@example(1)
@example(Fraction(1, 10))
def test_verifier_rewards_reach_the_floor_but_must_strictly_beat_the_comparison_margin(value):
    number = float(value)
    if isinstance(value, int):
        threshold = EvaluatedActivation.from_config({"min_mean_score": value})
        assert threshold.min_mean_score == number
        assert context(value).task_timeout_s == value
        for body in ({"reward": value}, {"rewards": {"reward": value, "other": 1}}, {"rewards": {"accuracy": value}}):
            reward = scored(body)
            assert reward == number
            assert threshold.decided_outcome(1, [reward], score_bounds=(0, number)) == "pass"
    compare = ComparePolicy(None, statistic="mean", min_margin=value)
    floor = FloorPolicy(None, floor_score=value)
    assert compare.min_margin == floor.floor_score == number
    for candidate in (math.nextafter(number, 0), number, math.nextafter(number, math.inf)):
        scores = VersionScores(version(candidate), version(0))
        assert floor.accepts(scores) == (candidate >= number)
        assert compare.accepts(scores) == (candidate > number)


@given(
    st.integers(54, 1500),
    st.sampled_from((0.0, 0.14, 0.3, 0.5, 1.0)),
    st.lists(st.sampled_from((0.0, 1.0)), max_size=20),
)
@example(1024, 0.5, [])
def test_huge_rollout_counts_preserve_all_possible_decisions_after_short_prefixes(bits, share, observed):
    total = 1 << bits
    # Even after these scores, the remaining rollouts can still decide a pass or a failure.
    assert EvaluatedActivation(0.5, share).decided_outcome(total, observed) is None
    assert EvaluatedActivation(2, share).decided_outcome(total, observed) == "fail"
    assert EvaluatedActivation(1.0, share).decided_outcome(total, observed, score_bounds=None) is None

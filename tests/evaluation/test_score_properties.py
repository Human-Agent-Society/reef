"""Independent oracles for scoring, pairing, and early activation on CPU."""

import math
import statistics
import sys

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.evaluation.collection import EvaluationCollection
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.harness.policy import ComparePolicy, compare_scores
from reef.protocol.evaluation.scores import PairedMeans, RolloutScore, RolloutScores, mean_benchmark_score, mean_score
from reef.protocol.evaluation.selection import VersionScores

pytestmark = pytest.mark.unit

LIMIT = sys.float_info.max
FINITE = st.one_of(st.sampled_from([-LIMIT, LIMIT, 0.0]), st.floats(allow_nan=False, allow_infinity=False))


def scores(values):
    return RolloutScores.by_task(["task"], [RolloutScore(value) for value in values])


@given(st.integers(2**1024, 2**2048))
@example(10**309)
def test_unrepresentable_json_integers_are_invalid_scores(magnitude):
    for value in (magnitude, -magnitude):
        with pytest.raises(ValueError, match="finite number"):
            RolloutScore.from_json(value)
        with pytest.raises(ValueError, match="finite numbers"):
            PairedMeans(value, 0.0, 1, 0)


# Fixes: dad5d4a3e
@given(st.lists(FINITE, min_size=1, max_size=20))
@example([LIMIT, LIMIT, -LIMIT])
@example([-LIMIT, -LIMIT])
def test_finite_means_survive_any_partial_sum(values):
    """A mean may round twice (sum, division), but must stay finite and independent of order."""
    expected = statistics.mean(values)
    actual = mean_score(scores(values).rollouts())
    assert math.isfinite(actual)
    assert abs(actual - expected) <= 2 * math.ulp(expected)
    assert mean_benchmark_score(reversed(values)) == actual
    assert mean_benchmark_score([*values, None]) is None
    assert mean_score(scores([*values, None]).rollouts()) == actual


# Fixes: b3d10b4fd
@given(st.lists(st.tuples(st.none() | st.integers(-20, 20), st.none() | st.integers(-20, 20)), min_size=2, max_size=8))
@example([(None, None), (1, 2)])
@example([(1, None), (None, 2), (None, None)])
def test_benchmark_average_requires_at_least_one_score_from_every_benchmark(rows):
    """Overlapping benchmarks count their shared task once each, even if the larger benchmark has a score."""
    tasks = tuple(str(i) for i in range(len(rows)))
    groups = (("small", tasks[:1]), ("all", tasks))
    result = RolloutScores(tuple((task, tuple(map(RolloutScore, row))) for task, row in zip(tasks, rows, strict=True)))
    small = [value for value in rows[0] if value is not None]
    all_scores = [value for row in rows for value in row if value is not None]
    benchmark = EvaluationCollection("c", "benchmark", groups)
    task = EvaluationCollection("c", "task", groups)
    overall = statistics.mean(all_scores) if all_scores else None
    assert task.mean_score(result) == overall
    assert benchmark.mean_score(result) == ((statistics.mean(small) + overall) / 2 if small else None)
    assert [row["mean_score"] for row in benchmark.benchmark_scores(result)] == [
        statistics.mean(small) if small else None,
        overall,
    ]


# Fixes: 7d17aa610, 4bfca5ff3
@given(
    st.lists(st.tuples(st.none() | st.integers(-100, 100), st.none() | st.integers(-100, 100)), min_size=1),
    st.floats(0, 1),
)
@example([(99, None), (0, 1)], 0.5)
@example([(None, 4), (0, None)], 0.0)
def test_selection_uses_only_pairs_scored_on_both_sides(rows, share):
    """An unmatched high score cannot win either statistic or meet a paired coverage requirement."""
    candidate = scores([left for left, _ in rows])
    current = scores([right for _, right in rows])
    versions = VersionScores(candidate, current)
    pairs = [(a, b) for a, b in rows if a is not None and b is not None]
    wins = sum(a > b for a, b in pairs)
    losses = sum(a < b for a, b in pairs)
    dropped = len(rows) - len(pairs)
    assert compare_scores(candidate, current).counts() == (wins, losses, len(pairs) - wins - losses, dropped)
    paired = versions.paired_means()
    assert (paired.paired, paired.dropped) == (len(pairs), dropped)
    assert paired.candidate_mean == (statistics.mean(a for a, _ in pairs) if pairs else None)
    assert paired.current_mean == (statistics.mean(b for _, b in pairs) if pairs else None)
    enough = len(pairs) / len(rows) >= share
    for statistic, margin in (("mean", sum(a - b for a, b in pairs)), ("wins", wins - losses)):
        policy = ComparePolicy(None, statistic=statistic, min_scored_share=share)
        assert policy.accepts(versions) == (enough and margin > 0)


# Fixes: dad5d4a3e
@given(st.lists(FINITE | st.none(), min_size=1, max_size=15), FINITE, st.floats(0, 1))
@example([LIMIT, LIMIT, -LIMIT, None], LIMIT / 3, 0.75)
@example([None, None], 0.0, 0.0)
def test_early_stop_agrees_with_finishing_the_remaining_rollouts(values, threshold, share):
    """Every decisive prefix must agree with final activation under the declared score bounds."""
    rule = EvaluatedActivation(threshold, share)
    final = "pass" if rule.accepts(VersionScores(scores(values))) else "fail"
    observed = [v for v in values if v is not None] or [0.0]
    bounds = min(observed), max(observed)
    for end in range(len(values)):
        assert rule.decided_outcome(len(values), values[:end], score_bounds=bounds) in (None, final)
    assert rule.decided_outcome(len(values), values, score_bounds=bounds) == final

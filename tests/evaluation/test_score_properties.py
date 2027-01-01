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
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores, mean_benchmark_score, mean_score
from reef.protocol.evaluation.selection import VersionScores

pytestmark = pytest.mark.property

LIMIT = sys.float_info.max
FINITE = st.one_of(st.sampled_from([-LIMIT, LIMIT, 0.0]), st.floats(allow_nan=False, allow_infinity=False))


def scores(values):
    return RolloutScores.by_task(["task"], [RolloutScore(value) for value in values])


# Fixes: dad5d4a3e
@given(st.lists(FINITE, min_size=1, max_size=20))
@example([LIMIT, LIMIT, -LIMIT])
@example([-LIMIT, -LIMIT])
def test_finite_means_survive_reordering_and_score_serialization(values):
    """A mean may round twice (sum, division), but must stay finite and independent of order."""
    expected = statistics.mean(values)
    restored = RolloutScores.from_json(scores(values).to_json())
    assert [row.value for row in restored.rollouts()] == values
    actual = mean_score(restored.rollouts())
    assert math.isfinite(actual)
    assert abs(actual - expected) <= 2 * math.ulp(expected)
    for order in (values[::-1], sorted(values), values[1:] + values[:1]):
        assert mean_benchmark_score(order) == mean_score(scores(order).rollouts()) == actual
    assert mean_benchmark_score([*values, None]) is None
    assert mean_score(scores([*values, None]).rollouts()) == actual


# Fixes: b3d10b4fd
@given(st.lists(st.tuples(st.none() | st.integers(-20, 20), st.none() | st.integers(-20, 20)), min_size=2, max_size=8))
@example([(None, None), (1, 2)])
@example([(1, None), (None, 2), (None, None)])
def test_benchmark_weighting_counts_shared_tasks_once_in_each_group(rows):
    """Overlapping benchmarks count their shared task once each, even if the larger benchmark has a score."""
    tasks = tuple(str(i) for i in range(len(rows)))
    result = RolloutScores(tuple((task, tuple(map(RolloutScore, row))) for task, row in zip(tasks, rows, strict=True)))
    all_scores = [value for row in rows for value in row if value is not None]
    overall = statistics.mean(all_scores) if all_scores else None
    for end in range(1, len(tasks) + 1):
        groups = (("small", tasks[:end]), ("all", tasks))
        small = [v for row in rows[:end] for v in row if v is not None]
        means = [statistics.mean(small) if small else None, overall]
        assert EvaluationCollection("c", "task", groups).mean_score(result) == overall
        for ordered, expected in ((groups, means), (groups[::-1], means[::-1])):
            collection = EvaluationCollection("c", "benchmark", ordered)
            assert [row["mean_score"] for row in collection.benchmark_scores(result)] == expected
            assert collection.mean_score(result) == (sum(means) / 2 if small else None)


# Fixes: 7d17aa610, 4bfca5ff3
@given(
    st.lists(st.tuples(st.none() | st.integers(-100, 100), st.none() | st.integers(-100, 100)), min_size=1),
    st.floats(0, 1),
)
@example([(99, None), (0, 1)], 0.5)
@example([(None, 4), (0, None)], 0.0)
def test_swapping_versions_reverses_wins_but_preserves_pair_coverage(rows, share):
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
        reversed_scores = VersionScores(current, candidate)
        assert policy.accepts(reversed_scores) == (enough and margin < 0)
        # Replacing each missing side with a second failure cannot affect either decision.
        complete = [(a, b) if a is not None and b is not None else (None, None) for a, b in rows]
        masked = VersionScores(scores([a for a, _ in complete]), scores([b for _, b in complete]))
        assert policy.accepts(masked) == policy.accepts(versions)


# Fixes: dad5d4a3e
@given(st.lists(FINITE | st.none(), min_size=1, max_size=15), FINITE, st.floats(0, 1))
@example([LIMIT, LIMIT, -LIMIT, None], LIMIT / 3, 0.75)
@example([None, None], 0.0, 0.0)
def test_early_stop_agrees_with_every_extreme_continuation_of_a_decisive_prefix(values, threshold, share):
    """Every decisive prefix must agree with final activation under the declared score bounds."""
    rule = EvaluatedActivation(threshold, share)
    final = "pass" if rule.accepts(VersionScores(scores(values))) else "fail"
    observed = [v for v in values if v is not None] or [0.0]
    bounds = min(observed), max(observed)
    for end in range(len(values)):
        prefix = values[:end]
        decision = rule.decided_outcome(len(values), prefix, score_bounds=bounds)
        assert decision in (None, final)
        if decision:
            for value in (*bounds, None):
                completed = prefix + [value] * (len(values) - end)
                assert rule.accepts(VersionScores(scores(completed))) == (decision == "pass")
    assert rule.decided_outcome(len(values), values, score_bounds=bounds) == final

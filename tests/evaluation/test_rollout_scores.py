"""Rollout requests and scores: the policy of a rollout, its score or its failure, and the policies that read them."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import permutations, product
from sys import float_info

import pytest

from reef.core.evaluation.policy import PolicyHarness, PolicyModel, RolloutRequest
from reef.protocol.evaluation.scores import PairedMeans, RolloutScore, RolloutScores, mean_benchmark_score, mean_score

FAILED = RolloutScore.failed()


def scores(*tasks: tuple[RolloutScore, ...]) -> RolloutScores:
    return RolloutScores(tuple((f"t{index}", runs) for index, runs in enumerate(tasks)))


@pytest.mark.property
def test_a_rollout_score_is_a_finite_number_or_failed() -> None:
    assert RolloutScore.scored(1).value == 1.0
    assert not RolloutScore.scored(0.0).is_failed
    assert FAILED.value is None and FAILED.is_failed
    for value in (math.nan, math.inf, True, "1"):
        with pytest.raises(ValueError, match="finite number"):
            RolloutScore(value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite value"):
        RolloutScore.scored(None)  # type: ignore[arg-type]
    for score in (FAILED, *map(RolloutScore.scored, (-float_info.max, -1, 0, float_info.min, 0.5, float_info.max))):
        assert RolloutScore.from_json(score.to_json()) == score
    assert FAILED.to_json() == "failed"
    for value in (None, "no_answer", "not_run"):
        with pytest.raises(ValueError, match="a number or 'failed'"):
            RolloutScore.from_json(value)


@pytest.mark.property
def test_rollout_scores_hold_the_same_number_of_rollouts_for_every_task() -> None:
    for runs in product((FAILED, RolloutScore.scored(0.0), RolloutScore.scored(1.0)), repeat=4):
        grid = scores(runs[:2], runs[2:])
        restored = RolloutScores.from_json(grid.to_json())
        assert restored == RolloutScores.by_task(["t0", "t1"], runs) == grid
        assert tuple(restored.rollouts()) == runs
        values = [run.value for run in runs if run.value is not None]
        assert restored.failed_count() == 4 - len(values)
        assert mean_score(restored.rollouts()) == (sum(values) / len(values) if values else None)
    assert mean_benchmark_score([]) is None

    value = scores((RolloutScore.scored(1.0), RolloutScore.scored(0.0)), (FAILED, RolloutScore.scored(0.0)))
    assert value.count == 2 and value.failed_count() == 1
    assert value.to_json() == [
        {"task": "t0", "scores": [1.0, 0.0]},
        {"task": "t1", "scores": ["failed", 0.0]},
    ]
    assert RolloutScores.from_json(value.to_json()) == value
    assert RolloutScores.by_task(["t0", "t1"], value.rollouts()) == value
    with pytest.raises(ValueError, match="same number of rollouts"):
        scores((RolloutScore.scored(1.0),), (RolloutScore.scored(1.0), RolloutScore.scored(1.0)))
    with pytest.raises(ValueError, match="one or more tasks"):
        RolloutScores(())
    with pytest.raises(ValueError, match="divide evenly"):
        RolloutScores.by_task(["t0", "t1"], (RolloutScore.scored(1.0),))


@pytest.mark.property
@pytest.mark.parametrize("large", [float_info.max, -float_info.max])
def test_finite_rollouts_have_a_mean_in_every_order(large: float) -> None:
    for values in ((large, large), (large, large, -large, -large), (large, large, -large, -large, 0.5)):
        expected = float(sum(map(Fraction, values), Fraction()) / len(values))
        for order in set(permutations(values)):
            rollouts = tuple(map(RolloutScore.scored, order))
            assert mean_score(iter((*rollouts, FAILED))) == expected
            assert mean_benchmark_score(iter(order)) == expected
            assert mean_benchmark_score((*order, None)) is None


@pytest.mark.property
def test_cancelling_scores_keep_the_rounding_of_an_ordinary_total() -> None:
    limit = 1e308
    alternating = (limit, -limit, limit, -limit, 0.1, 0.2)
    grouped = (limit, limit, -limit, -limit, 0.1, 0.2)
    # Dividing the exact sum before rounding would put just one order below this threshold.
    expected = math.fsum(alternating) / len(alternating)
    for values in (alternating, grouped):
        assert mean_score(map(RolloutScore.scored, values)) == expected
        assert mean_benchmark_score(values) == expected


@pytest.mark.property
def test_paired_means_keep_only_complete_pairs_when_the_sum_overflows() -> None:
    large = RolloutScore.scored(1e308)
    zero = RolloutScore.scored(0.0)
    for order in permutations(((large, zero), (large, zero), (zero, FAILED))):
        candidate = scores(tuple(a for a, _ in order))
        current = scores(tuple(b for _, b in order))
        assert PairedMeans.of(candidate, current) == PairedMeans(1e308, 0.0, paired=2, dropped=1)
        assert PairedMeans.of(current, candidate) == PairedMeans(0.0, 1e308, paired=2, dropped=1)


@pytest.mark.property
def test_a_policy_is_a_harness_with_at_most_one_plugin_and_a_model_with_at_most_one_adapter() -> None:
    for harness, model in product(
        (PolicyHarness("terminus-2"), PolicyHarness("pi", {"pi-agent/AGENTS.md": "hint"})),
        (None, PolicyModel("qwen"), PolicyModel("qwen", "tinker://run/sampler")),
    ):
        decoded_harness = PolicyHarness.from_json(harness.to_json())
        decoded_model = None if model is None else PolicyModel.from_json(model.to_json())
        assert RolloutRequest(decoded_harness, decoded_model, "task") == RolloutRequest(harness, model, "task")
    assert PolicyHarness("terminus-2").kind == "harness"
    assert PolicyHarness("pi", {"pi-agent/AGENTS.md": "hint"}).kind == "harness"
    assert PolicyModel("qwen").kind == "model" and PolicyModel("qwen", "tinker://run/sampler").kind == "model_adapter"
    for build, message in (
        (lambda: PolicyHarness(""), "base harness"),
        (lambda: PolicyHarness("pi", {"": "text"}), "file paths"),
        (lambda: PolicyModel(""), "names the model"),
        (lambda: PolicyModel("qwen", ""), "non-empty location"),
        (lambda: RolloutRequest(PolicyHarness("pi"), PolicyModel("qwen"), ""), "non-empty task"),
    ):
        with pytest.raises(ValueError, match=message):
            build()

"""TTT-Discover's adaptive-entropic advantages (``reef.train.entropic_advantages``), which the built-in ``tttd``
algorithm of each backend computes."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from tests.support.trajectories import recorded_trajectory

from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import adaptive_entropic_advantages, comparison_set_advantages


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        (
            [1.0, 2.0, 3.0, 4.0],
            [-0.9696331024169922, -0.8666980266571045, -0.338700532913208, 8.865418434143066],
        ),
        (
            [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0],
            [
                -0.8313751220703125,
                -0.7453605532646179,
                -0.8313751220703125,
                -0.7453605532646179,
                -0.6131024360656738,
                -0.4065307378768921,
                0.47480976581573486,
                8.595550537109375,
            ],
        ),
    ],
)
def test_adaptive_entropic_advantages_match_pinned_reference(rewards, expected) -> None:
    advantages, beta = adaptive_entropic_advantages(rewards)

    # Pinned from the original float32 torch implementation; the pure-math
    # port uses float64 so values match well within this tolerance.
    assert advantages == pytest.approx(expected, rel=1e-6, abs=1e-7)
    assert math.isfinite(beta)


@pytest.mark.unit
def test_adaptive_entropic_advantages_refuse_a_group_of_two() -> None:
    # The KL of two rollouts never reaches log(2), so the winner's advantage approaches 1 / epsilon = 1e12.
    with pytest.raises(ValueError, match="at least three"):
        adaptive_entropic_advantages([1.0, 0.0])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([1.0, 0.0, 0.0], [16.257184585763422, -0.8904540844965134, -0.8904540844965134]),
        ([1.0, 1.0, 0.0, 0.0], [2.0, 2.0, -1.0, -1.0]),
        ([1.0, 1.0, 1.0, 0.0], [0.5, 0.5, 0.5, -1.0]),
    ],
)
def test_adaptive_entropic_advantages_are_bounded_for_three_rollouts_and_ties(rewards, expected) -> None:
    advantages, _ = adaptive_entropic_advantages(rewards)

    assert advantages == pytest.approx(expected, rel=1e-9, abs=1e-9)


def job_of(*groups: list[float]) -> JobData:
    """A job with one comparison set for each list of rewards."""
    return JobData(
        "job",
        tuple(
            replace(recorded_trajectory(f"{number}-{place}", {}, reward), group_id=f"group-{number}")
            for number, rewards in enumerate(groups)
            for place, reward in enumerate(rewards)
        ),
    )


@pytest.mark.unit
def test_a_set_that_lost_rollouts_gets_no_advantage_and_the_others_train() -> None:
    advantages, metrics = comparison_set_advantages(job_of([1.0, 0.0], [1.0, 0.0, 0.0], [1.0]))

    assert advantages == (0.0, 0.0, *adaptive_entropic_advantages([1.0, 0.0, 0.0])[0], 0.0)
    assert [beta > 0 for beta in metrics["adaptive_betas"]] == [False, True, False]
    assert metrics["small_groups"] == 2


@pytest.mark.unit
def test_a_job_whose_sets_are_all_too_small_says_so() -> None:
    with pytest.raises(ValueError, match=r"no comparison set of the job has 3 rollouts .* the sets have \[2, 1\]"):
        comparison_set_advantages(job_of([1.0, 0.0], [1.0]))


@pytest.mark.unit
@pytest.mark.parametrize("power", [0, 48, 60, 66, 256, 1023])
@pytest.mark.parametrize("scores", [(1, 0, 0), (0, -1, -1), (1, 0, -1), (0, 1, -1, 0, 1)])
def test_a_change_of_reward_units_preserves_the_kl_and_each_advantage(scores: tuple[int, ...], power: int) -> None:
    """Each distribution can reach log(2) below the expansion bound, even in the original units."""
    values = [float(score) for score in scores]
    expected, base = adaptive_entropic_advantages(values)
    scaled = [math.ldexp(score, power) for score in values]
    actual, beta = adaptive_entropic_advantages(scaled)
    gap = math.ldexp(beta, power)
    assert gap == pytest.approx(base, rel=1e-10)
    assert actual == pytest.approx(expected, rel=1e-10, abs=1e-12)
    # Compute the divergence in the original units to avoid overflowing the span of the scaled rewards.
    weights = [math.exp(gap * (score - max(values))) for score in values]
    probabilities = [weight / math.fsum(weights) for weight in weights]
    kl = math.fsum(p * math.log(len(values) * p) for p in probabilities if p)
    assert kl == pytest.approx(math.log(2), abs=1e-12)

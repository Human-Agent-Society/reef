"""TTT-Discover's adaptive-entropic advantages (``reef.train.entropic_advantages``), which the built-in ``tttd``
algorithm of each backend computes."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.support.trajectories import recorded_trajectory

from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import adaptive_entropic_advantages, comparison_set_advantages
from reef.train.objectives import attempt_reward, group_attempts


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


def segmented_attempt(
    name: str, reward: float | None, count: int, *, group: str = "group"
) -> tuple[TrajectorySample, ...]:
    """One attempt split into ``count`` consecutive segment samples (unsegmented when ``count == 1``)."""
    base = replace(recorded_trajectory(name, {}, reward), group_id=group)
    if count == 1:
        return (base,)
    return tuple(base.with_training(segment={"index": index, "count": count}) for index in range(count))


@pytest.mark.unit
def test_group_attempts_groups_consecutive_segments_and_keeps_unsegmented_samples() -> None:
    first = segmented_attempt("a", 1.0, 3)
    second = segmented_attempt("b", 0.0, 1)
    third = segmented_attempt("c", 0.5, 2)
    assert group_attempts(()) == ()
    assert group_attempts((*first, *second, *third)) == (first, second, third)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("segments", "message"),
    [
        ([{"index": 1, "count": 2}], "start at segment index 0"),
        ([{"index": 0, "count": 3}, {"index": 1, "count": 3}], "declares 3 segments"),
        ([{"index": 0, "count": 2}, {"index": 0, "count": 2}], "expected segment 1 of 2"),
        ([{"index": 0, "count": 2}, None], "expected segment 1 of 2"),
        ([{"index": 0, "count": 2}, {"index": 1, "count": 3}], "expected segment 1 of 2"),
        ([{"index": 0, "count": 1}], "count >= 2"),
        ([{"index": False, "count": 2}], "integer index and count"),
        ([{"index": 0, "count": 2, "extra": 1}], "keys 'index' and 'count'"),
        (["bad"], "must be a mapping"),
    ],
)
def test_group_attempts_refuses_malformed_segment_runs(segments, message: str) -> None:
    samples = []
    for idx, segment in enumerate(segments):
        sample = replace(recorded_trajectory(f"s{idx}", {}, 1.0), group_id="g")
        if segment is not None:
            sample = sample.with_training(segment=segment)
        samples.append(sample)
    with pytest.raises(ValueError, match=message):
        group_attempts(samples)


@pytest.mark.unit
def test_attempt_reward_checks_every_segment() -> None:
    int_seg = recorded_trajectory("a", {}, 1).with_training(segment={"index": 0, "count": 2})
    float_seg = recorded_trajectory("a", {}, 1.0).with_training(segment={"index": 1, "count": 2})
    assert attempt_reward((int_seg, float_seg)) == 1.0
    mismatched = recorded_trajectory("a", {}, 0.0).with_training(segment={"index": 1, "count": 2})
    with pytest.raises(ValueError, match="share the same reward"):
        attempt_reward((int_seg, mismatched))
    missing = recorded_trajectory("a", {}, None).with_training(segment={"index": 1, "count": 2})
    with pytest.raises(ValueError, match="finite reward"):
        attempt_reward((int_seg, missing))
    with pytest.raises(ValueError, match="at least one sample"):
        attempt_reward(())


@pytest.mark.unit
def test_group_attempts_refuses_segments_crossing_group_id() -> None:
    first = replace(recorded_trajectory("a", {}, 1.0), group_id="g1").with_training(segment={"index": 0, "count": 2})
    second = replace(recorded_trajectory("a", {}, 1.0), group_id="g2").with_training(segment={"index": 1, "count": 2})
    with pytest.raises(ValueError, match="same group_id"):
        group_attempts((first, second))


@pytest.mark.unit
def test_comparison_set_advantages_counts_multi_segment_attempt_once() -> None:
    samples = (
        *segmented_attempt("a", 1.0, 4, group="main"),
        *segmented_attempt("b", 0.5, 1, group="main"),
        *segmented_attempt("c", 0.0, 1, group="main"),
        *segmented_attempt("d", 0.0, 1, group="main"),
    )
    expected, expected_beta = adaptive_entropic_advantages([1.0, 0.5, 0.0, 0.0])
    advantages, metrics = comparison_set_advantages(JobData("segmented", samples))
    assert advantages == pytest.approx((expected[0],) * 4 + expected[1:])
    assert metrics["adaptive_betas"] == pytest.approx((expected_beta,))
    assert metrics["small_groups"] == 0
    assert metrics["constant_groups_retained"] == 0

    # A 3-segment attempt and a 1-segment attempt form only 2 attempts (< MIN_COMPARED_ROLLOUTS).
    pair = (*segmented_attempt("p0", 1.0, 3, group="pair"), *segmented_attempt("p1", 0.0, 1, group="pair"))
    with pytest.raises(ValueError, match=r"the sets have \[2\]"):
        comparison_set_advantages(JobData("pair-only", pair))
    advantages, metrics = comparison_set_advantages(JobData("pair-and-main", (*pair, *samples)))
    assert advantages == pytest.approx(
        (0.0, 0.0, 0.0, 0.0, expected[0], expected[0], expected[0], expected[0], *expected[1:])
    )
    assert metrics["adaptive_betas"] == pytest.approx((0.0, expected_beta))
    assert metrics["small_groups"] == 1


@pytest.mark.unit
def test_comparison_set_advantages_handles_single_and_constant_multi_segment_groups() -> None:
    single = segmented_attempt("solo", 1.0, 3, group="solo")
    with pytest.raises(ValueError, match=r"the sets have \[1\]"):
        comparison_set_advantages(JobData("solo-only", single))

    constant = (
        *segmented_attempt("c0", 1.0, 3, group="constant"),
        *segmented_attempt("c1", 1.0, 1, group="constant"),
        *segmented_attempt("c2", 1.0, 1, group="constant"),
    )
    expected_constant, expected_beta = adaptive_entropic_advantages([1.0, 1.0, 1.0])
    advantages, metrics = comparison_set_advantages(JobData("solo-and-constant", (*single, *constant)))
    assert advantages == (
        0.0,
        0.0,
        0.0,
        expected_constant[0],
        expected_constant[0],
        expected_constant[0],
        *expected_constant[1:],
    )
    assert metrics["adaptive_betas"] == (0.0, expected_beta)
    assert metrics["small_groups"] == 1
    assert metrics["constant_groups_retained"] == 1


# Fixes: 8f3c96e86
@pytest.mark.unit
@given(st.lists(st.tuples(st.integers(-5, 5), st.integers(1, 6)), min_size=1, max_size=8))
@example([(0, 1), (1, 4), (2, 2)])
@example([(0, 4), (1, 3)])
@example([(2, 4), (2, 1), (2, 2)])
def test_segment_counts_do_not_reweight_group_baselines_or_entropic_advantages(attempts):
    """Each reward contributes once to the baseline. Every segment receives its attempt's advantage."""
    from reef.train.tinker_backend.objectives.group_mean_baseline import GroupMeanBaselineAlgorithm

    samples = tuple(
        sample for i, (reward, count) in enumerate(attempts) for sample in segmented_attempt(f"a{i}", reward, count)
    )
    data = JobData("segmented", samples)
    rewards = [r for r, _ in attempts]

    def broadcast(values):
        return tuple(value for value, (_, count) in zip(values, attempts, strict=True) for _ in range(count))

    signal = GroupMeanBaselineAlgorithm().prepare_job(data, {"steps": 3})
    if len(set(rewards)) == 1:
        assert (signal.action, signal.next_algorithm_state) == ("skip", {"steps": 3})
    else:
        mean = sum(rewards) / len(rewards)
        assert signal.action == "train"
        assert signal.advantages == pytest.approx(broadcast([r - mean for r in rewards]))

    if len(attempts) < 3:
        with pytest.raises(ValueError, match="no comparison set"):
            comparison_set_advantages(data)
    else:
        expected, beta = adaptive_entropic_advantages(rewards)
        values, metrics = comparison_set_advantages(data)
        assert values == broadcast(expected)
        assert metrics["adaptive_betas"] == (beta,)

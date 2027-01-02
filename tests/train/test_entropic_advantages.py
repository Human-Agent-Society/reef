"""TTT-Discover's adaptive-entropic advantages (``reef.train.entropic_advantages``), which the built-in ``tttd``
algorithm of each backend computes."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import batched, chain, product

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData, group_attempts
from reef.train.entropic_advantages import adaptive_entropic_advantages, comparison_set_advantages
from reef.train.objectives import attempt_reward
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm
from reef.train.tinker_backend.preparation import prepare_tinker_job
from tests.support.chat_templates import CharTemplate
from tests.support.conversations import conversation
from tests.support.trajectories import recorded_trajectory


@pytest.mark.property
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
    reversed_advantages, reversed_beta = adaptive_entropic_advantages(rewards[::-1])
    assert reversed_advantages == pytest.approx(advantages[::-1])
    assert reversed_beta == pytest.approx(beta)


@pytest.mark.property
def test_adaptive_entropic_advantages_refuse_a_group_of_two() -> None:
    # The KL of two rollouts never reaches log(2), so the winner's advantage approaches 1 / epsilon = 1e12.
    for pair in product((-1.0, 0.0, 1.0), repeat=2):
        with pytest.raises(ValueError, match="at least three"):
            adaptive_entropic_advantages(list(pair))


@pytest.mark.property
@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([1.0, 0.0, 0.0], [16.257184585763422, -0.8904540844965134, -0.8904540844965134]),
        ([1.0, 1.0, 0.0, 0.0], [2.0, 2.0, -1.0, -1.0]),
        ([1.0, 1.0, 1.0, 0.0], [0.5, 0.5, 0.5, -1.0]),
    ],
)
def test_adaptive_entropic_advantages_are_bounded_for_three_rollouts_and_ties(rewards, expected) -> None:
    for offset in range(len(rewards)):
        rotated, _ = adaptive_entropic_advantages(rewards[offset:] + rewards[:offset])
        assert rotated == pytest.approx(expected[offset:] + expected[:offset], rel=1e-9, abs=1e-9)


def segmented_attempt(
    name: str, reward: float | None, count: int, *, group: str = "group"
) -> tuple[TrajectorySample, ...]:
    """One attempt split into ``count`` consecutive segment samples (unsegmented when ``count == 1``)."""
    base = replace(recorded_trajectory(name, {}, reward), group_id=group)
    if count == 1:
        return (base,)
    return tuple(base.with_training(segment={"index": index, "count": count}) for index in range(count))


@pytest.mark.property
def test_segments_recover_exact_attempts_and_reject_group_boundaries() -> None:
    assert group_attempts(()) == ()
    for a, b, c in product(range(1, 4), repeat=3):
        first = segmented_attempt("a", 1.0, a)
        second = segmented_attempt("b", 0.0, b)
        third = segmented_attempt("c", 0.5, c)
        assert group_attempts((*first, *second, *third)) == (first, second, third)
        for index in range(1, a):
            changed = replace(first[index], group_id="another")
            with pytest.raises(ValueError, match="same group_id"):
                group_attempts((*first[:index], changed, *first[index + 1 :]))


@pytest.mark.property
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
    # Corruption must be reported even when the decoder has already finished other attempts.
    for a, b in product(range(3), repeat=2):
        prefix = [segmented_attempt(name, 0.5, length) for name, length in (("a", a), ("b", b)) if length]
        valid = [sample for run in prefix for sample in run]
        if valid:
            assert group_attempts(valid) == tuple(prefix)
        with pytest.raises(ValueError, match=message):
            group_attempts([*valid, *samples])


@pytest.mark.property
def test_attempt_reward_checks_every_segment() -> None:
    for count in range(2, 6):
        attempt = segmented_attempt("a", 1.0, count)
        other = segmented_attempt("a", 0.0, count)
        assert attempt_reward(attempt) == 1.0
        for index in range(count):
            with pytest.raises(ValueError, match="share the same reward"):
                attempt_reward((*attempt[:index], other[index], *attempt[index + 1 :]))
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


@pytest.mark.integration
@given(a=st.integers(2, 8), b=st.integers(1, 8), c=st.integers(3, 8), d=st.integers(1, 8))
@example(a=3, b=1, c=3, d=1)
def test_small_groups_count_attempts_even_when_their_segments_could_fill_a_group(a, b, c, d) -> None:
    pair = (*segmented_attempt("a", 1.0, a, group="pair"), *segmented_attempt("b", 0.0, b, group="pair"))
    solo = segmented_attempt("c", 1.0, c, group="solo")
    for samples, sizes in ((pair, "[2]"), (solo, "[1]"), (pair + solo, "[2, 1]")):
        with pytest.raises(ValueError, match="no comparison set of the job has 3 rollouts") as refused:
            comparison_set_advantages(JobData("small", samples))
        assert f"the sets have {sizes}" in str(refused.value)

    # One new attempt enables only its own group. Segment counts cannot bias its normalization.
    third = segmented_attempt("d", 0.5, d, group="pair")
    actual, metrics = comparison_set_advantages(JobData("ready", pair + third + solo))
    (first, second, last), beta = adaptive_entropic_advantages([1.0, 0.0, 0.5])
    assert actual == pytest.approx((first,) * a + (second,) * b + (last,) * d + (0.0,) * c)
    assert metrics["adaptive_betas"] == pytest.approx((beta, 0.0))
    assert metrics["small_groups"] == 1


@pytest.mark.integration
@pytest.mark.parametrize("constant", [False, True], ids=["mixed", "constant"])
@pytest.mark.parametrize("drop_history", [False, True], ids=["whole", "segmented"])
def test_each_backend_preserves_attempt_advantages_through_rendering_and_optimizer_steps(constant, drop_history):
    # Compare each set in isolation to a job containing all sets, including two too small to train.
    # The template that drops earlier replies renders one separate segment per turn.
    groups = [
        ("pair", [1.0, 0.0], (3, 1)),
        ("main", [1.0, 0.5, 0.0, 0.0], (4, 1, 2, 3)),
        ("another", [0.0, 2.0, 1.0], (1, 2, 1)),
        ("solo", [1.0], (3,)),
    ]
    attempts, attempt_rows, betas = [], [], []
    for group, scores, turns in groups:
        rewards = [scores[0]] * len(scores) if constant else scores
        advantages, beta = adaptive_entropic_advantages(rewards) if len(scores) >= 3 else ((0.0,) * len(scores), 0.0)
        betas.append(beta)
        for index, (count, reward, advantage) in enumerate(zip(turns, rewards, advantages, strict=True)):
            calls = (conversation(f"{group}-{index}-{turn}", turn) for turn in range(1, 2 * count, 2))
            attempts.append(replace(make_trajectory(calls, reward), group_id=group))
            attempt_rows.append([advantage] * (count if drop_history else 1))
    expected = list(chain.from_iterable(attempt_rows))

    data, omitted = rendered_job_data(JobData("tttd", tuple(attempts)), CharTemplate(drop_history=drop_history))
    assert omitted == ()
    state = {"steps": 4}
    for size in (1, 3, len(expected)):
        slime = prepare_slime_job(data, "tttd", state, StepScheduling(), step_size=size)
        tinker = prepare_tinker_job(
            data, "tttd", state, StepScheduling(), batch_size=size, kl_coef=0.0, score_centering=None
        )
        assert slime.payload["loss"] == "tttd"
        assert type(tinker.loss) is TttdTinkerAlgorithm
        assert slime.payload["advantages"] == pytest.approx(expected)
        assert slime.payload["external_step_sizes"] == [len(step) for step in batched(expected, size)]
        # A step of Slime's external schedule counts rows. One of Tinker counts attempts and holds all their rows.
        for step, wanted in zip(tinker.steps, batched(attempt_rows, size), strict=True):
            assert [row.advantage for row in step] == pytest.approx(list(chain.from_iterable(wanted)))
        for prepared in (slime, tinker):
            assert prepared.next_algorithm_state == {"steps": 5}
            assert prepared.metrics["advantages"] == pytest.approx(expected)
            assert prepared.metrics["adaptive_betas"] == pytest.approx(betas)
            assert prepared.metrics["small_groups"] == 2
            assert prepared.metrics["constant_groups_retained"] == int(constant)
        assert state == {"steps": 4}


# Fixes: 8f3c96e86
@pytest.mark.property
@given(st.lists(st.tuples(st.integers(-5, 5), st.integers(1, 6)), min_size=1, max_size=8))
@example([(0, 1), (1, 4), (2, 2)])
@example([(0, 4), (1, 3)])
@example([(2, 4), (2, 1), (2, 2)])
def test_resegmenting_attempts_broadcasts_the_unsegmented_objective(attempts):
    """Each reward contributes once to the baseline. Every segment receives its attempt's advantage."""
    from reef.train.tinker_backend.objectives.group_mean_baseline import GroupMeanBaselineAlgorithm

    samples = tuple(
        sample for i, (reward, count) in enumerate(attempts) for sample in segmented_attempt(f"a{i}", reward, count)
    )
    data = JobData("segmented", samples)
    rewards = [r for r, _ in attempts]

    def broadcast(values):
        return tuple(value for value, (_, count) in zip(values, attempts, strict=True) for _ in range(count))

    collapsed = JobData("original", tuple(segmented_attempt(f"a{i}", r, 1)[0] for i, r in enumerate(rewards)))
    baseline = GroupMeanBaselineAlgorithm()
    signal = baseline.prepare_job(data, {"steps": 3})
    original = baseline.prepare_job(collapsed, {"steps": 3})
    assert signal.action == original.action and signal.next_algorithm_state == original.next_algorithm_state
    if len(set(rewards)) == 1:
        assert (signal.action, signal.next_algorithm_state) == ("skip", {"steps": 3})
    else:
        mean = sum(rewards) / len(rewards)
        assert signal.action == "train"
        assert signal.advantages == broadcast(original.advantages)
        assert signal.advantages == pytest.approx(broadcast([r - mean for r in rewards]))

    if len(attempts) < 3:
        with pytest.raises(ValueError, match="no comparison set"):
            comparison_set_advantages(data)
    else:
        expected, beta = adaptive_entropic_advantages(rewards)
        values, metrics = comparison_set_advantages(data)
        assert values == broadcast(expected)
        assert metrics["adaptive_betas"] == (beta,)
        raw, unsegmented_metrics = comparison_set_advantages(collapsed)
        assert values == broadcast(raw)
        assert metrics["adaptive_betas"] == unsegmented_metrics["adaptive_betas"]

"""Observable training contracts independent of the training backend."""

import json
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.support.trajectories import recorded_trajectory

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.samples.generator import TaskRollout
from reef.protocol.training.job_data import JobData
from reef.train.entropic_advantages import adaptive_entropic_advantages, comparison_set_advantages
from reef.train.learning_rate import (
    LearningRateSchedule,
    LearningRateScheduleState,
    resolve_learning_rate_schedule_state,
)
from reef.train.parameters import check_finite_number
from reef.train.task_rollouts import HarborSettings, RolloutSettings, training_rollout

pytestmark = pytest.mark.property


@given(st.integers(2**1024, 2**2048), st.integers(1, int(sys.float_info.max)), st.integers(1, 10**6))
@example(10**309, int(sys.float_info.max), 1)
@example(2**1024, int(sys.float_info.max), 2)
def test_training_fields_agree_on_both_sides_of_the_finite_float_boundary(magnitude, numerator, denominator):
    for sign in (1, -1):
        value = sign * magnitude
        assert trajectory_reward(recorded_trajectory("r", {}, sign * numerator)) == float(sign * numerator)
        with pytest.raises(ValueError, match="finite reward"):
            trajectory_reward(recorded_trajectory("r", {}, value))
        with pytest.raises(ValueError, match="coefficient must be"):
            check_finite_number("coefficient", value)
        with pytest.raises(ValueError, match="verifier_timeout_reward must be"):
            HarborSettings(verifier_timeout_reward=value)
        with pytest.raises(ValueError, match="step_deadline_seconds must be"):
            RolloutSettings(rollouts_per_task=2, step_deadline_seconds=value)
        for field in ("peak_learning_rate", "initial_learning_rate", "min_learning_rate"):
            with pytest.raises(ValueError, match=field + " must be"):
                replace(LearningRateSchedule("run", 1.0), **{field: value})
    accepted = LearningRateSchedule("run", numerator, initial_learning_rate=numerator, min_learning_rate=numerator)
    assert (
        accepted.initial_learning_rate == accepted.min_learning_rate == accepted.peak_learning_rate == float(numerator)
    )

    # Learning rates accept Real values. The wire parameters accept only JSON numbers.
    rate = Fraction(numerator, denominator)
    assert LearningRateSchedule("run", rate).peak_learning_rate == float(rate)
    with pytest.raises(ValueError, match="coefficient"):
        check_finite_number("coefficient", rate)
    check_finite_number("coefficient", numerator)
    rollout = RolloutSettings(rollouts_per_task=2, step_deadline_seconds=numerator, verifier_timeout_reward=-numerator)
    assert rollout.step_deadline_seconds == numerator
    assert rollout.verifier_timeout_reward == -numerator


# Fixes: 494f2abbe
@given(st.lists(st.integers(-15, 15), min_size=3, max_size=10, unique=True), st.integers(0, 1020))
@example([0, 1, -1], 1020)
@example([15, 0, -15], 1020)
@example([1, 0, 0], 48)
@example([0, -1, -1], 60)
@example([1, 0, -1], 66)
@example([0, 1, -1, 0, 1], 256)
@example([1, 0, -1], 1023)
@example([0, 1, -1, 0, 1], 1023)
def test_entropic_solution_tracks_units_and_sample_order(rewards, power):
    """The KL target is reachable when fewer than half the rewards tie for the maximum."""
    reference, beta = adaptive_entropic_advantages(rewards)
    scaled, adjusted = adaptive_entropic_advantages([math.ldexp(r, power) for r in rewards])
    assert scaled == pytest.approx(reference, rel=1e-10, abs=1e-12)
    # Recover the scaled solution in the original units. Subtracting the scaled extremes can overflow.
    recovered = math.ldexp(adjusted, power)
    assert recovered == pytest.approx(beta, rel=1e-10, abs=0)
    reverse, reverse_beta = adaptive_entropic_advantages(list(reversed(rewards)))
    assert reverse == pytest.approx(reference[::-1])
    assert reverse_beta == pytest.approx(beta)
    mass = [math.exp(recovered * (r - max(rewards))) for r in rewards]
    probabilities = [p / math.fsum(mass) for p in mass]
    kl = math.fsum(p * math.log(len(rewards) * p) for p in probabilities if p)
    assert kl == pytest.approx(math.log(2), abs=1e-12)


# Fixes: 8d0b0bbdb, 026122431
@given(st.lists(st.lists(st.integers(-10, 10), min_size=1, max_size=5), min_size=1, max_size=5))
@example([[1], [0, 1, 0], [1, 0]])
@example([[0, 1], [1]])
def test_comparison_groups_keep_their_signal_when_permuted_with_short_groups(groups):
    """Every complete group has exactly its standalone signal. A group below three has none."""
    data = JobData(
        "job",
        tuple(
            replace(recorded_trajectory(f"{i}-{j}", {}, reward), group_id=f"group-{i}")
            for i, group in enumerate(groups)
            for j, reward in enumerate(group)
        ),
    )
    short = sum(len(group) < 3 for group in groups)
    if short == len(groups):
        with pytest.raises(ValueError, match="no comparison set"):
            comparison_set_advantages(data)
        return
    values, metrics = comparison_set_advantages(data)
    assert metrics["small_groups"] == short
    assert metrics["constant_groups_retained"] == int(all(len(set(group)) == 1 for group in groups))
    offset = 0
    for group, beta in zip(groups, metrics["adaptive_betas"], strict=True):
        expected = adaptive_entropic_advantages(group) if len(group) >= 3 else ((0.0,) * len(group), 0.0)
        assert (values[offset : offset + len(group)], beta) == expected
        offset += len(group)
    assert offset == len(values)
    reverse, shuffled = comparison_set_advantages(replace(data, samples=data.samples[::-1]))
    assert reverse == pytest.approx(values[::-1])
    assert shuffled["adaptive_betas"] == pytest.approx(metrics["adaptive_betas"][::-1])


# Fixes: ec1b606e0, 492b3e5c4, 0d1e3131b, 63c24b2fb
@given(
    st.lists(
        st.sampled_from(
            [(200, True), (200, False), (401, False), (402, False), (403, False), (429, False), (502, False)]
        ),
        max_size=12,
    ),
    st.sampled_from([None, 0.0, -1.0, 1.0]),
    st.booleans(),
)
@example([(200, False), (200, True)], 1.0, True)
@example([(402, False), (200, True)], 0.0, False)
@example([(429, False), (200, True)], 0.0, False)
def test_only_transient_model_failures_recover_after_a_final_answer(calls, reward, aborted):
    """A recovered transient failure can train. A lasting refusal or engine abort invalidates the entire attempt."""
    statuses = tuple(status for status, _ in calls)
    answered = tuple(answer for _, answer in calls)
    named = {} if reward is None else {"reward": reward}
    result = TaskRollout(
        Path("t"),
        "t",
        "r",
        reward,
        dict(named),
        "",
        (),
        answered.count(False),
        (),
        None,
        model_call_statuses=statuses,
        model_calls_answered=answered,
        aborted_calls=int(aborted),
    )
    eligible = not aborted and not {401, 402}.intersection(statuses) and (not calls or answered[-1])
    trained = training_rollout(result)
    assert trained.reward == (reward if eligible else None)
    assert trained.rewards == named
    assert trained.is_infrastructure_failure == (reward is None or not eligible)
    assert training_rollout(trained) == trained
    retry = replace(result, model_call_statuses=(*statuses, 200), model_calls_answered=(*answered, True))
    recovered = training_rollout(retry)
    assert recovered.reward == (None if aborted or {401, 402}.intersection(statuses) else reward)
    assert recovered.rewards == named


@given(
    st.floats(0.0, exclude_min=True, allow_infinity=False),
    st.floats(0, 1),
    st.integers(0, 20),
    st.sampled_from(["linear", "cosine"]),
    st.integers(1, 20),
    st.lists(st.integers(0, 10), min_size=1, max_size=10),
)
@example(sys.float_info.max, 0.052, 1, "linear", 10, [0, 1, 10, 1])
@example(sys.float_info.max, 0.052, 0, "cosine", 10, [1, 0, 9, 1])
def test_rate_curve_survives_json_restarts_through_warmup_decay_and_floor(peak, fraction, warmup, style, decay, steps):
    low = peak * fraction
    schedule = LearningRateSchedule("run", peak, warmup, style, decay, low, low)
    steps = [*steps, max(0, warmup + decay + 2 - sum(steps))]
    rates = tuple(schedule.learning_rate(i) for i in range(sum(steps)))
    assert rates[0] == (low if warmup else peak)
    assert rates[warmup] == peak and rates[-2:] == (low, low)
    assert list(rates[: warmup + 1]) == sorted(rates[: warmup + 1])
    assert list(rates[warmup:]) == sorted(rates[warmup:], reverse=True)

    state = LearningRateScheduleState(schedule)
    assert state.learning_rates(sum(steps)) == rates
    actual = []
    for count in steps:
        actual.extend(state.learning_rates(count))
        state = LearningRateScheduleState.from_dict(
            json.loads(json.dumps(state.advanced(count).to_dict(), allow_nan=False))
        )
        assert resolve_learning_rate_schedule_state(state, schedule) == state
        assert resolve_learning_rate_schedule_state(state, None) == state
    assert tuple(actual) == rates
    assert state.completed_steps == sum(steps)
    assert resolve_learning_rate_schedule_state(state, replace(schedule, name="reset")).completed_steps == 0

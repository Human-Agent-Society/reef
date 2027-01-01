"""The parts of a job's schedule that the Slime and Tinker backends share (``reef.train.step_scheduling``)."""

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.train.step_scheduling import PlannedSchedule, StepScheduling, pack_rollouts, plan_rollout_steps


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"epochs": 0}, "epochs must be a positive int"),
        ({"shuffle": 1}, "shuffle must be a bool"),
        ({"remainder": "pad"}, "remainder must be"),
        ({"packing_length": 0}, "packing_length must be None or a positive int"),
        ({"packing_length": True}, "packing_length must be None or a positive int"),
    ],
)
def test_step_scheduling_validates_fields(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        StepScheduling(**kwargs)


@pytest.mark.unit
def test_pack_rollouts_fills_each_pack_best_fit_decreasing_and_keeps_source_order() -> None:
    # 12 exceeds the limit and is a pack of its own; 9 takes 1, 7 takes 2, and 6 takes 4.
    assert pack_rollouts([6, 9, 2, 7, 4, 1, 12], 10) == [[0, 4], [1, 5], [2, 3], [6]]
    assert pack_rollouts([], 10) == []


@pytest.mark.unit
def test_plan_rollout_steps_handles_remainder_and_shuffle() -> None:
    planned = plan_rollout_steps([0, 0, 1, 2], StepScheduling(epochs=2, remainder="partial"), step_size=2)
    assert isinstance(planned, PlannedSchedule)
    assert planned.ordered_groups == ((0, 1), (2,), (3,))
    assert planned.step_groups == ((0, 1), (2,), (0, 1), (2,))
    assert planned.tail_units == 1
    assert planned.dropped_rollouts == 0
    dropped = plan_rollout_steps([0, 1, 2], StepScheduling(remainder="drop"), step_size=2)
    assert dropped.step_groups == ((0, 1),)
    assert dropped.dropped_rollouts == 1
    with pytest.raises(ValueError, match="do not form complete optimizer steps"):
        plan_rollout_steps([0, 1, 2], StepScheduling(remainder="error"), step_size=2)


@pytest.mark.unit
@given(st.integers(1, 100), st.lists(st.integers(0, 200), max_size=60))
def test_packing_preserves_indices_and_only_oversized_singletons_exceed_capacity(limit, counts):
    packs = pack_rollouts(counts, limit)
    assert sorted(index for pack in packs for index in pack) == list(range(len(counts)))
    assert [pack[0] for pack in packs] == sorted(pack[0] for pack in packs)
    for pack in packs:
        assert pack == sorted(pack)
        assert len(pack) == 1 or sum(counts[index] for index in pack) <= limit


@pytest.mark.unit
@given(st.one_of(st.integers(max_value=-1), st.booleans(), st.floats()), st.integers(min_value=1))
@example(-8, 12)
def test_invalid_row_count_cannot_hide_in_a_comparison_set(count, other):
    counts = [other, count, 6]
    with pytest.raises(ValueError, match="token counts"):
        pack_rollouts(counts, 10)
    with pytest.raises(ValueError, match="token counts"):
        plan_rollout_steps([0, 0, 1], StepScheduling(packing_length=10), step_size=1, token_counts=counts)


@pytest.mark.unit
@given(st.one_of(st.integers(max_value=0), st.booleans(), st.floats()))
def test_empty_packing_still_checks_capacity(limit):
    with pytest.raises(ValueError, match="packing_length"):
        pack_rollouts([], limit)

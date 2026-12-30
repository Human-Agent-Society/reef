"""The parts of a job's schedule that the Slime and Tinker backends share (``reef.train.step_scheduling``)."""

import pytest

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

"""The parts of a job's schedule that the Slime and Tinker backends share (``reef.train.step_scheduling``)."""

import pytest

from reef.train.step_scheduling import StepScheduling, pack_rollouts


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

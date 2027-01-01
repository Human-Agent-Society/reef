"""Learning-rate schedules and the progress of a schedule over jobs."""

from __future__ import annotations

import math
from typing import Any

import pytest

from reef.train.learning_rate import (
    LearningRateSchedule,
    LearningRateScheduleState,
    resolve_learning_rate_schedule_state,
)

SFT = LearningRateSchedule("sft", 2e-5, warmup_steps=4, decay_style="cosine", decay_steps=8, min_learning_rate=2e-6)
RL = LearningRateSchedule("rl", 1e-6, warmup_steps=2)


@pytest.mark.property
def test_schedule_warms_up_then_decays_to_its_minimum_counted_in_optimizer_steps() -> None:
    for schedule in (SFT, RL):
        for split in range(1, 17):
            initial = LearningRateScheduleState(schedule, 0)
            resumed = LearningRateScheduleState.from_dict(initial.advanced(split).to_dict())
            assert initial.learning_rates(split) + resumed.learning_rates(17 - split) == initial.learning_rates(17)
            assert resumed.advanced(17 - split) == initial.advanced(17)

    # Warmup from the initial rate, inclusive of the peak at the last warmup step.
    assert [SFT.learning_rate(step) for step in range(5)] == pytest.approx([0.0, 5e-6, 1e-5, 1.5e-5, 2e-5])
    # The quarter point of the decay distinguishes cosine from linear decay.
    assert [SFT.learning_rate(step) for step in (6, 8)] == pytest.approx([1.7363961e-5, 1.1e-5])
    assert SFT.learning_rate(12) == pytest.approx(2e-6)
    assert SFT.learning_rate(500) == pytest.approx(2e-6)
    linear = LearningRateSchedule("linear", 1.0, decay_style="linear", decay_steps=4, min_learning_rate=0.2)
    assert [linear.learning_rate(step) for step in range(6)] == pytest.approx([1.0, 0.8, 0.6, 0.4, 0.2, 0.2])
    constant = LearningRateSchedule("flat", 3e-6, warmup_steps=3, initial_learning_rate=1e-6)
    assert constant.learning_rate(0) == pytest.approx(1e-6)
    assert constant.learning_rate(3) == constant.learning_rate(1000) == pytest.approx(3e-6)


@pytest.mark.property
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"name": " "}, "non-empty"),
        ({"peak_learning_rate": 0.0}, "positive"),
        ({"peak_learning_rate": math.inf}, "finite"),
        ({"min_learning_rate": 1.0}, "must not exceed the peak"),
        ({"warmup_steps": -1}, "non-negative integer"),
        ({"warmup_steps": True}, "non-negative integer"),
        ({"decay_style": "step"}, "decay_style must be one of"),
        ({"decay_style": "cosine"}, "needs positive decay_steps"),
        ({"decay_steps": 10}, "constant LearningRateSchedule takes no decay_steps"),
    ],
)
def test_schedule_rejects_invalid_values(values: dict[str, Any], message: str) -> None:
    arguments: dict[str, Any] = {"name": "schedule", "peak_learning_rate": 1e-5, **values}
    with pytest.raises(ValueError, match=message):
        LearningRateSchedule(**arguments)
    with pytest.raises(ValueError, match=message):
        LearningRateSchedule.from_dict(arguments)
    with pytest.raises(ValueError, match=message):
        LearningRateScheduleState.from_dict({"schedule": arguments, "completed_steps": 2})


@pytest.mark.property
def test_a_job_continues_the_active_schedule_and_starts_another_at_step_zero() -> None:
    active = LearningRateScheduleState(SFT, completed_steps=6)
    for steps in range(16):
        restored = LearningRateScheduleState.from_dict(LearningRateScheduleState(SFT, steps).to_dict())
        continued = resolve_learning_rate_schedule_state(restored, SFT)
        assert continued is not None
        assert continued.learning_rates(1) == (SFT.learning_rate(steps),)
        assert resolve_learning_rate_schedule_state(restored, RL) == LearningRateScheduleState(RL, 0)
    # No request keeps the active schedule (or the backend's configured rate).
    assert resolve_learning_rate_schedule_state(active, None) is active
    assert resolve_learning_rate_schedule_state(None, None) is None
    # Selecting the active schedule again, as every retry and every restart does, continues it.
    assert resolve_learning_rate_schedule_state(active, SFT) is active
    # Another schedule starts fresh; the same curve under another name restarts it on purpose.
    assert resolve_learning_rate_schedule_state(active, RL) == LearningRateScheduleState(RL, 0)
    renamed = LearningRateSchedule.from_dict({**SFT.to_dict(), "name": "sft-again"})
    assert resolve_learning_rate_schedule_state(active, renamed) == LearningRateScheduleState(renamed, 0)

    assert active.learning_rates(3) == pytest.approx(tuple(SFT.learning_rate(step) for step in (6, 7, 8)))
    assert active.advanced(3) == LearningRateScheduleState(SFT, 9)
    assert LearningRateScheduleState.from_dict(active.advanced(3).to_dict()) == active.advanced(3)
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        LearningRateScheduleState(SFT, -1)


@pytest.mark.property
def test_a_schedule_with_unknown_or_missing_fields_is_refused() -> None:
    for schedule in (SFT, RL):
        for field in ("name", "peak_learning_rate"):
            partial = schedule.to_dict()
            del partial[field]
            with pytest.raises(ValueError, match="unknown or missing fields"):
                LearningRateSchedule.from_dict(partial)
        with pytest.raises(ValueError, match="unknown or missing fields"):
            LearningRateSchedule.from_dict({**schedule.to_dict(), "unknown": 1})
    with pytest.raises(ValueError, match="unknown or missing fields"):
        LearningRateSchedule.from_dict({"name": "no-peak"})

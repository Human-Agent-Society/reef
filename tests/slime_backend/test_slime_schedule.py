"""Slime's schedule materialization: rollouts → ordered rows and steps."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

import pytest
from tests.support.trajectories import policy_trajectory

from reef.protocol.training.job_data import JobData
from reef.train.objectives import next_steps
from reef.train.slime_backend.preparation import slime_payload_steps
from reef.train.slime_backend.schedule import MaterializedSchedule, materialize_schedule, schedule_job_data
from reef.train.step_scheduling import StepScheduling, rollout_ids, schedule_seed


def grouped_batch(group_ids) -> JobData:
    return JobData(
        "grouped",
        tuple(
            replace(policy_trajectory(f"r{index}", (10, 11), (1,), (-0.1,), 1.0), group_id=group_id)
            for index, group_id in enumerate(group_ids)
        ),
    )


@pytest.mark.unit
def test_the_comparison_set_unit_keeps_each_comparison_set_in_one_rollout() -> None:
    batch = grouped_batch(("a", "a", None, "b", "b"))

    assert rollout_ids(batch, "sample") == [0, 1, 2, 3, 4]
    assert rollout_ids(batch, "comparison_set") == [0, 0, 1, 2, 2]
    by_set = schedule_job_data(batch, "comparison_set", StepScheduling(), step_size=2)
    assert by_set.step_sizes == (2, 1)
    assert by_set.rollout_ids == (0, 0, 1, 2, 2)
    assert schedule_job_data(batch, "sample", StepScheduling(), step_size=2).step_sizes == (2, 2, 1)


@pytest.mark.unit
@pytest.mark.parametrize("step_size", [0, True, "4"])
def test_step_size_must_be_a_positive_int(step_size) -> None:
    with pytest.raises(ValueError, match="step_size must be a positive int"):
        materialize_schedule([0, 1], StepScheduling(), step_size=step_size)


@pytest.mark.unit
def test_step_size_larger_than_the_batch_trains_one_partial_step() -> None:
    schedule = materialize_schedule([0, 0, 1, 2], StepScheduling(), step_size=8)

    assert schedule.row_indices == (0, 1, 2, 3)
    assert schedule.step_sizes == (3,)
    assert schedule.optimizer_steps == 1
    assert schedule.rollouts_per_epoch == 3


@pytest.mark.unit
def test_step_size_larger_than_the_batch_has_no_complete_step_to_keep() -> None:
    with pytest.raises(ValueError, match="do not form complete optimizer steps of 8"):
        materialize_schedule([0, 1, 2], StepScheduling(remainder="error"), step_size=8)
    with pytest.raises(ValueError, match="do not form one complete optimizer step of 8"):
        materialize_schedule([0, 1, 2], StepScheduling(remainder="drop"), step_size=8)


@pytest.mark.unit
def test_remainder_drop_keeps_leading_full_steps() -> None:
    schedule = materialize_schedule([5, 5, 7, 9, 11, 13], StepScheduling(remainder="drop"), step_size=2)

    assert schedule.row_indices == (0, 1, 2, 3, 4)
    assert schedule.rollout_ids == (0, 0, 1, 2, 3)
    assert schedule.dropped_rollouts == 1
    assert schedule.step_sizes == (2, 2)


@pytest.mark.unit
def test_remainder_partial_is_default_and_ends_every_epoch_with_a_smaller_step() -> None:
    schedule = materialize_schedule([5, 5, 7, 9, 11, 13], StepScheduling(epochs=2), step_size=2)

    assert schedule.dropped_rollouts == 0
    assert schedule.step_sizes == (2, 2, 1, 2, 2, 1)
    assert schedule.tail_rollouts == 1
    assert schedule.optimizer_steps == 6
    assert schedule.row_indices == (0, 1, 2, 3, 4, 5) * 2
    assert schedule.rollout_ids == (0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9)


@pytest.mark.unit
def test_shuffle_varies_by_epoch_and_seed_but_not_between_calls() -> None:
    ids = list(range(32))
    scheduling = StepScheduling(epochs=2, shuffle=True)
    first = materialize_schedule(ids, scheduling, step_size=8, seed=schedule_seed("batch-a"))
    again = materialize_schedule(ids, scheduling, step_size=8, seed=schedule_seed("batch-a"))
    other = materialize_schedule(ids, scheduling, step_size=8, seed=schedule_seed("batch-b"))

    assert first == again
    assert first.row_indices != other.row_indices
    epoch_0, epoch_1 = first.row_indices[:32], first.row_indices[32:]
    assert sorted(epoch_0) == sorted(epoch_1) == ids
    assert epoch_0 != epoch_1
    assert first.rollout_ids == tuple(range(64))
    assert first.step_sizes == (8,) * 8


@pytest.mark.unit
def test_empty_job_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty job data"):
        materialize_schedule([], StepScheduling(), step_size=1)


@pytest.mark.unit
def test_a_packed_step_trains_step_size_packs_and_never_splits_a_rollout() -> None:
    # Rollouts 0..4 of 6, 9, 2, 7 and 4 tokens; comparison set 1 has two rows of 4 and 5 tokens.
    rollout_ids = [0, 1, 1, 2, 3, 4]
    token_counts = [6, 4, 5, 2, 7, 4]
    scheduling = StepScheduling(packing_length=10)
    schedule = materialize_schedule(rollout_ids, scheduling, step_size=2, token_counts=token_counts)

    # Packs [0, 4], [1] and [2, 3]: the first step trains three rollouts, the partial last step two.
    assert schedule.row_indices == (0, 5, 1, 2, 3, 4)
    assert schedule.rollout_ids == (0, 1, 2, 2, 3, 4)
    assert schedule.step_sizes == (3, 2)
    assert (schedule.rollouts_per_epoch, schedule.tail_rollouts) == (5, 2)
    dropped = materialize_schedule(
        rollout_ids, replace(scheduling, remainder="drop"), step_size=2, token_counts=token_counts
    )
    assert (dropped.step_sizes, dropped.dropped_rollouts) == ((3,), 2)
    with pytest.raises(ValueError, match="3 packs do not form complete optimizer steps of 2"):
        materialize_schedule(
            rollout_ids, replace(scheduling, remainder="error"), step_size=2, token_counts=token_counts
        )
    with pytest.raises(ValueError, match="packing needs the token count of every row"):
        materialize_schedule(rollout_ids, scheduling, step_size=2)


@pytest.mark.unit
def test_packing_counts_the_tokens_of_each_trajectory() -> None:
    long = policy_trajectory("long", tuple(range(8)), (1,), (-0.1,), 1.0)
    short = [policy_trajectory(f"s{index}", (10, 11), (1,), (-0.1,), 1.0) for index in range(3)]
    data = JobData("packed", (long, *short))

    schedule = schedule_job_data(data, "sample", StepScheduling(packing_length=9), step_size=1)

    # 8 tokens and 2 tokens do not fit in 9: the long trajectory is a pack alone, and the three short ones share one.
    assert schedule.step_sizes == (1, 3)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"step_sizes": ()}, "one or more optimizer steps"),
        ({"step_sizes": (2, 2)}, "every rollout of every epoch"),
        ({"tail_rollouts": 2}, "its last step, or 0"),
        ({"rollout_ids": (0, 1)}, "one non-negative source row"),
        ({"rollout_ids": (0, 2, 2)}, "numbers its rollouts"),
    ],
)
def test_a_schedule_refuses_values_outside_its_definition(changes, message) -> None:
    valid = MaterializedSchedule(
        row_indices=(0, 1, 2),
        rollout_ids=(0, 1, 2),
        step_sizes=(2, 1),
        epochs=1,
        rollouts_per_epoch=3,
        dropped_rollouts=0,
        tail_rollouts=1,
    )
    with pytest.raises(ValueError, match=message):
        replace(valid, **changes)


@pytest.mark.unit
@pytest.mark.parametrize("packing", [None, 7])
@pytest.mark.parametrize("remainder", ["partial", "drop"])
def test_cumulative_rollout_offsets_preserve_every_checkpoint_slice(packing, remainder) -> None:
    layout = materialize_schedule(
        [0, 0, 1, 2, 3, 4, 4, 5, 6],
        StepScheduling(epochs=3, remainder=remainder, packing_length=packing, shuffle=True),
        step_size=2,
        token_counts=[1, 2, 3, 4, 5, 3, 1, 2, 6],
    )
    payload = {
        "samples": list(layout.row_indices),
        "rollout_ids": list(layout.rollout_ids),
        "external_step_sizes": list(layout.step_sizes),
        "advantages": [row / 2 for row in layout.row_indices],
        "loss": "policy_loss",
    }
    offsets = list(accumulate(layout.step_sizes, initial=0))
    # Include every possible resumed prefix, intervals crossing epochs, and short final intervals.
    for first in range(layout.optimizer_steps):
        for last in range(first + 1, layout.optimizer_steps + 1):
            sliced = slime_payload_steps(payload, first, last, rollout_offsets=offsets)
            assert sliced == slime_payload_steps(payload, first, last)
            assert sliced["rollout_ids"][0] == 0
            assert sliced["rollout_ids"][-1] + 1 == sum(layout.step_sizes[first:last])


@pytest.mark.unit
def test_next_steps_counts_from_the_state_and_refuses_a_malformed_counter() -> None:
    assert next_steps({}) == 1
    assert next_steps({"steps": 4}) == 5
    for steps in (-1, True, "4", 1.0):
        with pytest.raises(ValueError, match="'steps' must be a non-negative integer"):
            next_steps({"steps": steps})

"""Slime's schedule materialization: rollouts → ordered rows and steps."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

import pytest

from reef.train.objectives import next_steps
from reef.train.slime_backend.preparation import slime_payload_steps
from reef.train.slime_backend.schedule import MaterializedSchedule, materialize_schedule
from reef.train.step_scheduling import StepScheduling


@pytest.mark.property
def test_remainder_drop_keeps_leading_full_steps() -> None:
    groups = [5, 5, 7, 9, 11, 13]
    for step_size in range(1, 6):
        schedule = materialize_schedule(groups, StepScheduling(remainder="drop"), step_size=step_size)
        steps, dropped = divmod(5, step_size)
        assert schedule.row_indices == tuple(range(len(groups) - dropped))
        assert schedule.rollout_ids == (0, 0, 1, 2, 3, 4)[: len(groups) - dropped]
        assert schedule.dropped_rollouts == dropped
        assert schedule.step_sizes == (step_size,) * steps


@pytest.mark.property
def test_packing_needs_one_token_count_per_source_row() -> None:
    valid = materialize_schedule([5, 7], StepScheduling(packing_length=10), step_size=1, token_counts=[6, 2])
    assert valid.row_indices == (0, 1)
    assert valid.step_sizes == (2,)  # Both rollouts fit in one pack.
    for counts in (None, [], [6], [6, 2, 4]):
        with pytest.raises(ValueError, match="packing needs the token count of every row"):
            materialize_schedule([5, 7], StepScheduling(packing_length=10), step_size=1, token_counts=counts)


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


@pytest.mark.property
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
            # Build a reference by selecting rows by rollout ownership, without calling the slicing code.
            positions = [
                i for i, rollout in enumerate(layout.rollout_ids) if offsets[first] <= rollout < offsets[last]
            ]
            assert sliced["samples"] == [layout.row_indices[i] for i in positions]
            assert sliced["advantages"] == [layout.row_indices[i] / 2 for i in positions]
            assert sliced["rollout_ids"] == [layout.rollout_ids[i] - offsets[first] for i in positions]
            assert sliced["external_step_sizes"] == list(layout.step_sizes[first:last])


@pytest.mark.property
def test_next_steps_counts_from_the_state_and_refuses_a_malformed_counter() -> None:
    state = {}
    for step in range(1, 20):
        assert next_steps(state) == step
        state = {"steps": step}
    assert next_steps({"steps": 2**32 - 1}) == 2**32
    for steps in (-1, True, "4", 1.0):
        with pytest.raises(ValueError, match="'steps' must be a non-negative integer"):
            next_steps({"steps": steps})

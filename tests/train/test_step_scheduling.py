"""The parts of a job's schedule that the Slime and Tinker backends share (``reef.train.step_scheduling``)."""

from dataclasses import replace
from itertools import batched, chain, product

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.support.trajectories import policy_trajectory

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.schedule import schedule_job_data as slime_schedule
from reef.train.step_scheduling import StepScheduling, pack_rollouts, plan_rollout_steps
from reef.train.tinker_backend.schedule import schedule_job_data as tinker_schedule


@pytest.mark.property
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
    for defaults in (StepScheduling(), StepScheduling(epochs=3, shuffle=True, packing_length=8)):
        with pytest.raises(ValueError, match=message):
            replace(defaults, **kwargs)


@pytest.mark.property
def test_pack_rollouts_fills_each_pack_best_fit_decreasing_and_keeps_source_order() -> None:
    # 12 exceeds the limit and is a pack of its own; 9 takes 1, 7 takes 2, and 6 takes 4.
    assert pack_rollouts([6, 9, 2, 7, 4, 1, 12], 10) == [[0, 4], [1, 5], [2, 3], [6]]
    assert pack_rollouts([], 10) == []
    for lengths in product(range(1, 6), repeat=4):
        packs = pack_rollouts(lengths, 4)
        assert sorted(chain.from_iterable(packs)) == list(range(len(lengths))), lengths
        assert all(pack == sorted(pack) for pack in packs)
        assert all(len(pack) == 1 or sum(lengths[i] for i in pack) <= 4 for pack in packs)
        assert pack_rollouts([2 * length for length in lengths], 8) == packs


def job_data(groups, counts, prefix="r") -> JobData:
    return JobData(
        "job",
        tuple(
            replace(policy_trajectory(f"{prefix}{index}", tuple(range(count)), (1,), (-0.1,), 1.0), group_id=group)
            for index, (group, count) in enumerate(zip(groups, counts, strict=True))
        ),
    )


@pytest.mark.integration
@pytest.mark.parametrize("schedule", [slime_schedule, tinker_schedule], ids=["slime", "tinker"])
def test_backends_reject_empty_data_and_invalid_step_sizes(schedule) -> None:
    with pytest.raises(ValueError, match="empty job data"):
        schedule(JobData("empty", ()), "sample", StepScheduling(), step_size=1)
    data = job_data(("a", "b"), (2, 2))
    for size in (0, -1, True, "4"):
        with pytest.raises(ValueError, match="step_size must be a positive int"):
            schedule(data, "sample", StepScheduling(), step_size=size)


@pytest.mark.property
@pytest.mark.parametrize(
    ("unit", "packing", "packs"),
    [
        ("sample", None, ((0,), (1,), (2,), (3,), (4,), (5,))),
        ("sample", 10, ((0, 1), (2, 4), (3, 5))),
        ("comparison_set", None, ((0,), (1,), (2,), (3,), (4,))),
        ("comparison_set", 10, ((0, 4), (1,), (2, 3))),
    ],
)
@pytest.mark.parametrize("remainder", [None, "drop", "error"], ids=["default", "drop", "error"])
def test_both_backends_keep_whole_packs_at_every_step_boundary(unit, packing, packs, remainder) -> None:
    # Each pack above lists rollout numbers. The two non-adjacent rows of b make a 9-token rollout
    # under comparison_set. The ungrouped rows remain independent under either unit.
    counts = (6, 4, 2, 5, 7, 4)
    data = job_data((None, "b", "c", "b", None, "e"), counts)
    ids = (0, 1, 2, 1, 3, 4) if unit == "comparison_set" else tuple(range(6))
    groups = tuple(tuple(index for index, group in enumerate(ids) if group == i) for i in range(len(set(ids))))
    policy = StepScheduling(epochs=2, packing_length=packing)
    if remainder is not None:
        policy = replace(policy, remainder=remainder)
    for size in range(1, len(packs) + 2):
        steps = tuple(tuple(chain.from_iterable(batch)) for batch in batched(packs, size))
        tail = len(steps[-1]) if len(packs) % size else 0
        if tail and (remainder == "error" or (remainder == "drop" and len(steps) == 1)):
            units = "packs" if packing else "rollouts"
            reason = "complete optimizer steps" if remainder == "error" else "one complete optimizer step"
            for schedule in (slime_schedule, tinker_schedule):
                with pytest.raises(ValueError, match=f"{len(packs)} {units} do not form {reason} of {size}"):
                    schedule(data, unit, policy, step_size=size)
            continue

        dropped = tail if remainder == "drop" else 0
        expected = (steps[:-1] if dropped else steps) * policy.epochs
        plan = plan_rollout_steps(ids, policy, step_size=size, token_counts=counts)
        assert plan.ordered_groups == groups
        assert plan.step_groups == expected
        assert plan.tail_units == (0 if dropped else len(packs) % size)
        rows = tuple(tuple(row for group in step for row in groups[group]) for step in expected)
        slime = slime_schedule(data, unit, policy, step_size=size)
        tinker = tinker_schedule(data, unit, policy, step_size=size)
        assert tinker.steps == rows
        assert slime.row_indices == tuple(chain.from_iterable(rows))
        assert slime.step_sizes == tuple(map(len, expected))
        assert slime.optimizer_steps == len(expected)
        assert slime.rollouts_per_epoch == len(groups) - dropped
        assert slime.tail_rollouts == tail - dropped
        assert slime.dropped_rollouts == tinker.dropped_rollouts == dropped
        assert slime.rollout_ids == tuple(
            index for index, group in enumerate(chain.from_iterable(expected)) for _ in groups[group]
        )


@pytest.mark.property
def test_shuffle_is_replayable_across_backends_and_job_renumbering() -> None:
    data = job_data((None,) * 32, (2,) * 32)
    policy = StepScheduling(epochs=2, shuffle=True)
    slime = slime_schedule(data, "sample", policy, step_size=8)
    tinker = tinker_schedule(data, "sample", policy, step_size=8)
    assert tinker.steps == tuple(batched(slime.row_indices, 8))
    assert slime.step_sizes == (8,) * 8
    assert slime.rollout_ids == tuple(range(64))
    first, second = batched(slime.row_indices, 32)
    assert sorted(first) == sorted(second) == list(range(32))
    assert first != second

    reloaded = replace(data, data_id="another-job")
    other = job_data((None,) * 32, (2,) * 32, prefix="other")
    for schedule, expected in ((slime_schedule, slime), (tinker_schedule, tinker)):
        assert schedule(reloaded, "sample", policy, step_size=8) == expected
        assert schedule(other, "sample", policy, step_size=8) != expected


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

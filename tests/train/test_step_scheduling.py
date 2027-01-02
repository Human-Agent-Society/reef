"""The parts of a job's schedule that the Slime and Tinker backends share (``reef.train.step_scheduling``)."""

from dataclasses import replace
from itertools import batched, chain

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.schedule import schedule_job_data as slime_schedule
from reef.train.step_scheduling import StepScheduling, pack_rollouts, plan_rollout_steps
from reef.train.tinker_backend.schedule import schedule_job_data as tinker_schedule
from tests.support.trajectories import policy_trajectory


@pytest.mark.property
@given(
    epochs=st.integers(1, 100),
    shuffle=st.booleans(),
    remainder=st.sampled_from(["partial", "drop", "error"]),
    packing=st.none() | st.integers(1, 4096),
    invalid=st.integers(max_value=0) | st.booleans() | st.floats(),
)
@example(1, False, "partial", None, 0)
@example(3, True, "error", 8, True)
def test_scheduling_checks_each_field_in_an_otherwise_valid_job(epochs, shuffle, remainder, packing, invalid):
    fields = {"epochs": epochs, "shuffle": shuffle, "remainder": remainder, "packing_length": packing}
    assert StepScheduling.from_parameter(fields) == StepScheduling(epochs, shuffle, remainder, packing)
    for key, value, message in (
        ("epochs", invalid, "a positive int"),
        ("packing_length", invalid, "None or a positive int"),
        ("shuffle", int(shuffle), "a bool"),
        ("remainder", "pad", "'partial', 'drop' or 'error'"),
    ):
        with pytest.raises(ValueError, match=f"{key} must be {message}"):
            StepScheduling.from_parameter(fields | {key: value})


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
@given(
    size=st.integers(max_value=0) | st.booleans() | st.floats() | st.text(max_size=6),
    unit=st.sampled_from(["sample", "attempt", "comparison_set"]),
    packing=st.none() | st.integers(1, 6),
)
@example(0, "sample", None)
@example(-1, "sample", None)
@example(True, "sample", None)
@example("4", "sample", None)
def test_backends_reject_empty_data_and_invalid_step_sizes(schedule, size, unit, packing) -> None:
    policy = StepScheduling(packing_length=packing)
    with pytest.raises(ValueError, match="empty job data"):
        schedule(JobData("empty", ()), unit, policy, step_size=1)
    data = job_data(("a", "b"), (2, 2))
    with pytest.raises(ValueError, match="step_size must be a positive int"):
        schedule(data, unit, policy, step_size=size)
    # The smallest legal step trains both rows together only if a pack can hold both.
    recovered = schedule(data, unit, policy, step_size=1)
    expected = 1 if packing and packing >= 4 else 2
    if schedule is slime_schedule:
        assert recovered.optimizer_steps == expected
        assert recovered.row_indices == (0, 1)
    else:
        assert recovered.steps == (((0, 1),) if expected == 1 else ((0,), (1,)))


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

        # Shuffling may change which packs share a step, never the packs or the discarded tail.
        shuffled = replace(policy, shuffle=True)
        shuffled_slime = slime_schedule(data, unit, shuffled, step_size=size)
        shuffled_tinker = tinker_schedule(data, unit, shuffled, step_size=size)
        assert shuffled_slime.row_indices == tuple(chain.from_iterable(shuffled_tinker.steps))
        assert shuffled_slime.dropped_rollouts == shuffled_tinker.dropped_rollouts == dropped
        kept = packs[: len(packs) - len(packs) % size] if dropped else packs
        for epoch in batched(shuffled_tinker.steps, len(expected) // policy.epochs):
            assert sorted(chain.from_iterable(epoch)) == sorted(chain.from_iterable(rows[: len(epoch)]))
            for pack in kept:
                members = tuple(row for group in pack for row in groups[group])
                assert any(
                    members == step[start : start + len(members)] for step in epoch for start in range(len(step))
                )


@pytest.mark.property
@settings(deadline=None)
@given(count=st.integers(16, 45), size=st.integers(1, 16))
@example(count=16, size=5)
@example(count=32, size=8)
def test_shuffle_is_replayable_across_backends_and_job_renumbering(count, size) -> None:
    data = job_data((None,) * count, (2,) * count)
    policy = StepScheduling(epochs=2, shuffle=True)
    slime = slime_schedule(data, "sample", policy, step_size=size)
    tinker = tinker_schedule(data, "sample", policy, step_size=size)
    first, second = batched(slime.row_indices, count)
    assert sorted(first) == sorted(second) == list(range(count))
    assert first != second
    assert tinker.steps == (*batched(first, size), *batched(second, size))
    assert slime.step_sizes == tuple(map(len, tinker.steps))
    assert slime.rollout_ids == tuple(range(count * 2))

    reloaded = replace(data, data_id="another-job")
    other = job_data((None,) * count, (2,) * count, prefix="other")
    for schedule, expected in ((slime_schedule, slime), (tinker_schedule, tinker)):
        assert schedule(reloaded, "sample", policy, step_size=size) == expected
        assert schedule(other, "sample", policy, step_size=size) != expected

    # Rebatching a resumed job and extending its horizon preserve the shuffle of completed epochs.
    longer = replace(policy, epochs=3)
    assert slime_schedule(reloaded, "sample", longer, step_size=size + 1).row_indices[: 2 * count] == slime.row_indices
    rebatched = tinker_schedule(reloaded, "sample", longer, step_size=size + 1)
    assert tuple(chain.from_iterable(rebatched.steps))[: 2 * count] == slime.row_indices


@pytest.mark.property
@given(st.integers(1, 100), st.lists(st.integers(0, 200), max_size=60), st.integers(2, 32))
@example(10, [6, 9, 2, 7, 4, 1, 12], 2)
@example(4, [0, 4, 1, 1, 5, 0], 3)
@example(10, [], 2)
@example(10, [6, 6, 6, 4, 4, 4, 0], 2)
@example(12, [9, 8, 7, 3, 2, 0, 2, 3], 7)
def test_packing_preserves_indices_and_only_oversized_singletons_exceed_capacity(limit, counts, factor):
    packs = pack_rollouts(counts, limit)
    assert sorted(chain.from_iterable(packs)) == list(range(len(counts)))
    assert packs == sorted(packs)
    for pack in packs:
        assert pack and pack == sorted(pack)
        assert len(pack) == 1 or sum(counts[index] for index in pack) <= limit
    assert pack_rollouts([n * factor for n in counts], limit * factor) == packs

    # A linear scan in pack creation order breaks ties in favor of the earliest pack.
    remaining = {}
    owner = {i: tuple(pack) for pack in packs for i in pack}
    for i in sorted(range(len(counts)), key=counts.__getitem__, reverse=True):
        choices = (pack for pack, space in remaining.items() if space > 0 and space >= counts[i])
        best = min(choices, key=remaining.__getitem__, default=None)
        pack = owner[i]
        if best is None:
            assert pack not in remaining
        else:
            assert pack == best
        remaining[pack] = remaining.get(pack, limit) - counts[i]


@pytest.mark.property
@given(st.one_of(st.integers(max_value=-1), st.booleans(), st.floats()), st.integers(min_value=1), st.integers(0, 2))
@example(-8, 12, 1)
def test_invalid_row_count_cannot_hide_in_a_comparison_set(count, other, position):
    counts = [other, 6]
    counts.insert(position, count)
    with pytest.raises(ValueError, match="token counts"):
        pack_rollouts(counts, 10)
    with pytest.raises(ValueError, match="token counts"):
        plan_rollout_steps([0, 0, 1], StepScheduling(packing_length=10), step_size=1, token_counts=counts)


@pytest.mark.property
@given(st.one_of(st.integers(max_value=0), st.booleans(), st.floats()))
def test_empty_packing_still_checks_capacity(limit):
    with pytest.raises(ValueError, match="packing_length"):
        pack_rollouts([], limit)
    with pytest.raises(ValueError, match="packing_length"):
        StepScheduling.from_parameter({"packing_length": limit})


@pytest.mark.property
@given(st.lists(st.integers(1, 4), min_size=1, max_size=8), st.integers(1, 4), st.booleans())
@example([1, 3, 2], 2, False)
def test_the_segments_of_an_attempt_share_one_optimizer_step(segments, size, shuffle) -> None:
    owners = [attempt for attempt, count in enumerate(segments) for _ in range(count)]
    marks = [{"index": index, "count": count} for count in segments for index in range(count)]
    data = job_data(["g"] * len(owners), [2] * len(owners))
    marked = tuple(
        sample.with_training(segment=mark) if mark["count"] > 1 else sample
        for sample, mark in zip(data.samples, marks, strict=True)
    )
    steps = tinker_schedule(JobData("job", marked), "attempt", StepScheduling(shuffle=shuffle), step_size=size).steps
    assert sorted(chain.from_iterable(steps)) == list(range(len(owners)))
    attempts = [{owners[row] for row in step} for step in steps]
    assert sum(map(len, attempts)) == len(segments)
    assert [len(step) for step in attempts] == [
        min(size, len(segments) - start) for start in range(0, len(segments), size)
    ]

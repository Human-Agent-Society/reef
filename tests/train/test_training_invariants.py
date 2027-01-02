"""Finite checks from uploaded conversation to masked tokens and from source rows to optimizer steps."""

from collections import defaultdict
from dataclasses import replace
from itertools import accumulate, batched, groupby, product
from math import ceil

import pytest

from reef.core.trajectory.rendering import ChatTemplate, render_job_data, render_trajectory
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.preparation import (
    build_slime_payload,
    prepare_slime_job,
    slime_payload_steps,
    to_slime_rollout_data,
)
from reef.train.slime_backend.schedule import schedule_job_data as slime_schedule
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.schedule import schedule_job_data as tinker_schedule
from tests.support.trajectories import policy_trajectory

pytestmark = pytest.mark.property

PROMPT = 10
END = 11


class ConversationTemplate(ChatTemplate):
    """The prefix changes at selected turn boundaries, as when a template rewrites earlier reasoning."""

    def __init__(self, versions):
        self.versions = versions

    def render(self, messages, tools, *, prompt):
        turn = (len(messages) - 1) // 2
        tokens = [self.versions[turn]]
        for message in messages:
            content = ord(message["content"])
            tokens.extend([PROMPT, content, END] if message["role"] == "assistant" else [content])
        if prompt:
            tokens.append(PROMPT)
        return tokens

    def with_arguments(self, arguments):
        return self


def check_turns(flags, boundaries):
    steps = []
    eligible = []
    for turn, (copied, truncated) in enumerate(flags):
        steps.append({"source": "user", "step_id": len(steps) + 1, "message": "abcd"[turn]})
        steps.append(
            {
                "source": "agent",
                "step_id": len(steps) + 1,
                "message": "ABCD"[turn],
                "is_copied_context": copied,
                "metrics": {"extra": {"finish_reason": "length" if truncated else "stop"}},
            }
        )
        if not copied and not truncated:
            eligible.append(turn)
    document = {"schema_version": "ATIF-v1.7", "agent": {"name": "agent"}, "session_id": "session", "steps": steps}
    versions = tuple(accumulate(boundaries, initial=0))
    template = ConversationTemplate(versions)
    if not eligible:
        with pytest.raises(ValueError, match="one or more agent steps"):
            render_trajectory(template, document)
        return 0

    # The same document is reused by two different owners. Every emitted segment must keep its own references.
    owners = ("first", "second")
    job = JobData(
        "training",
        tuple(TrajectorySample(document, group_id=name, source_agent_record_ids=(name,)) for name in owners),
    )
    rendered = render_job_data(job, template)
    assert not rendered.left_out
    expected = []
    for version, indices in groupby(eligible, key=versions.__getitem__):
        turns = list(indices)
        # Each complete turn occupies four positions after the version token: question, prompt, answer, end.
        trained = {offset + 4 * turn for turn in turns for offset in (3, 4)}
        mask = [int(position in trained) for position in range(min(trained), max(trained) + 1)]
        expected.append((version, turns, mask))
    payload = prepare_slime_job(rendered.data, "sft", {}, StepScheduling(), step_size=2).payload
    wire = to_slime_rollout_data(payload, SftAlgorithm())
    assert len(wire["tokens"]) == len(rendered.data.samples) == len(expected) * len(owners)
    for row, sample in enumerate(rendered.data.samples):
        owner = owners[row // len(expected)]
        assert sample.group_id == owner and sample.source_agent_record_ids == (owner,)
        version, turns, mask = expected[row % len(expected)]
        tokens = wire["tokens"][row]
        assert tokens[0] == version and len(tokens) == 1 + 4 * (turns[-1] + 1)
        assert wire["loss_masks"][row] == mask
        assert wire["rollout_mask_sums"][row] == 2 * len(turns)
        trained = [token for token, keep in zip(tokens[-len(mask) :], mask, strict=True) if keep]
        assert trained == [token for turn in turns for token in (ord("ABCD"[turn]), END)]

    return len(expected)


def test_only_owned_completed_turns_train_once_despite_context_rewrites():
    """All 2,048 combinations of four copied flags, four truncation flags and three prefix changes."""
    for flags in product(tuple(product((False, True), repeat=2)), repeat=4):
        counts = {cuts: check_turns(flags, cuts) for cuts in product((0, 1), repeat=3)}
        assert counts[(1, 1, 1)] == flags.count((False, False))
        for cuts, count in counts.items():
            for i, cut in enumerate(cuts):
                if not cut:
                    split = (*cuts[:i], 1, *cuts[i + 1 :])
                    assert count <= counts[split] <= count + 1


def expected_units(labels, packed):
    """Four tokens per row. At capacity eight only two one-row groups can share a pack."""
    rows = defaultdict(list)
    for index, label in enumerate(labels):
        rows[index if label is None else label].append(index)
    groups = [tuple(group) for group in rows.values()]
    if not packed:
        return [(group,) for group in groups]
    units = [(group,) for group in groups if len(group) > 1]
    units.extend(batched((group for group in groups if len(group) == 1), 2))
    return sorted(units, key=lambda unit: unit[0][0])


def check_schedule(job, labels, packed, size, shuffle, remainder):
    units = expected_units(labels, packed)
    schedule = StepScheduling(epochs=2, shuffle=shuffle, remainder=remainder, packing_length=8 if packed else None)
    tail = len(units) % size
    if (tail and remainder == "error") or (len(units) < size and remainder == "drop"):
        for backend in (slime_schedule, tinker_schedule):
            with pytest.raises(ValueError, match="do not form"):
                backend(job, "comparison_set", schedule, step_size=size)
        return None
    slime = slime_schedule(job, "comparison_set", schedule, step_size=size)
    tinker = tinker_schedule(job, "comparison_set", schedule, step_size=size)
    kept = units[: len(units) - tail] if remainder == "drop" else units
    dropped = sum(map(len, units[len(kept) :]))
    assert slime.dropped_rollouts == tinker.dropped_rollouts == dropped
    per_epoch = ceil(len(kept) / size)
    assert len(tinker.steps) == len(slime.step_sizes) == per_epoch * 2
    family = SftAlgorithm()
    payload = build_slime_payload(job, family, None, slime)
    offsets = tuple(accumulate(slime.step_sizes, initial=0))
    by_first = {unit[0]: unit for unit in kept}
    for epoch in range(2):
        seen = []
        for step in range(epoch * per_epoch, (epoch + 1) * per_epoch):
            window = slime_payload_steps(payload, step, step + 1)
            assert window == slime_payload_steps(payload, step, step + 1, rollout_offsets=offsets)
            wire = to_slime_rollout_data(window, family)
            rows = tinker.steps[step]
            assert tuple(tokens[0] for tokens in wire["tokens"]) == rows
            assert wire["producing_artifact_ids"] == [f"model-{i}" for i in rows]
            assert wire["rewards"] == [float(i) for i in rows]
            assert wire["loss_masks"] == [job.samples[i].training["loss_mask"] for i in rows]
            # A rollout is contiguous in the worker payload and each step's local numbering restarts at zero.
            groups = []
            expected_sums = []
            for rollout, entries in groupby(zip(wire["rollout_ids"], rows, strict=True), key=lambda pair: pair[0]):
                assert rollout == len(groups)
                group = tuple(i for _, i in entries)
                groups.append(group)
                total = sum(sum(job.samples[i].training["loss_mask"]) for i in group)
                expected_sums.extend([total] * len(group))
            assert wire["rollout_mask_sums"] == expected_sums
            assert wire["external_step_sizes"] == [len(groups)]
            # Recover whole packs from the emitted rows. Even a partial step may not split or duplicate one.
            for _ in range(min(size, len(kept) - len(seen))):
                unit = by_first[groups[0]]
                assert tuple(groups[: len(unit)]) == unit
                del groups[: len(unit)]
                seen.append(unit)
            assert not groups
        assert (sorted(seen) if shuffle else seen) == kept
    # A multi-step read crossing the epoch boundary must match the corresponding optimizer steps.
    start, end = per_epoch - 1, per_epoch + 1
    crossing = to_slime_rollout_data(slime_payload_steps(payload, start, end), family)
    assert crossing["external_step_sizes"] == list(slime.step_sizes[start:end])
    assert [tokens[0] for tokens in crossing["tokens"]] == [row for step in tinker.steps[start:end] for row in step]
    return len(tinker.steps)


def test_comparison_sets_stay_whole_across_backend_schedules_and_checkpoint_slices():
    """All 3,888 four-row configurations with two possible labels or no group, over two epochs."""
    masks = ([1], [1, 0], [0, 1, 1], [1, 1, 1])
    samples = [
        policy_trajectory(f"row-{i}", [i, 4, 5, 6], mask, [], float(i), artifact_id=f"model-{i}")
        for i, mask in enumerate(masks)
    ]
    for labels in product((None, "a", "b"), repeat=4):
        job = JobData(
            "training", tuple(replace(sample, group_id=label) for sample, label in zip(samples, labels, strict=True))
        )
        for packed, size, remainder in product((False, True), range(1, 5), ("error", "partial", "drop")):
            ordered = check_schedule(job, labels, packed, size, False, remainder)
            assert check_schedule(job, labels, packed, size, True, remainder) == ordered

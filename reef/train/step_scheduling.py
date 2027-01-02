"""How a training backend cuts one job's data into optimizer steps: the parts that every backend shares.

``StepScheduling`` is the passes over the job data, the packing of its rollouts into steps by token count, and what
happens to a partial last step. ``RolloutUnit`` says which rows one step keeps together, and ``rollout_ids`` numbers the rollouts of one job's
data under it. ``pack_rollouts`` packs
rollouts by token count, and ``job_data_schedule_seed`` is the shuffle seed of one job's data. Each backend's
``schedule`` module (``reef.train.slime_backend.schedule``, ``reef.train.tinker_backend.schedule``) turns these
into its own step layout.
"""

from __future__ import annotations

import bisect
import random
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reef.core.trajectory.atif import source_record_id
from reef.protocol.training.job_data import JobData, group_attempts, trajectories

#: The rows one optimizer step keeps together: each sample alone, the segments of one attempt (``group_attempts``), or
#: the samples of one comparison set.
RolloutUnit = Literal["sample", "attempt", "comparison_set"]


def rollout_ids(data: JobData, unit: RolloutUnit) -> list[int]:
    """One rollout id per trajectory of ``data``: its own index, its attempt's, or its comparison set's.

    A trajectory without a comparison set is its own rollout under ``comparison_set``. ``ValueError``: under
    ``attempt``, a segment mark is malformed (``group_attempts``).
    """
    samples = trajectories(data)
    if unit == "sample":
        return list(range(len(samples)))
    if unit == "attempt":
        return [index for index, attempt in enumerate(group_attempts(samples)) for _ in attempt]
    groups: dict[tuple[str, str | int], int] = {}
    return [
        groups.setdefault(("group", item.group_id) if item.group_id is not None else ("sample", index), len(groups))
        for index, item in enumerate(samples)
    ]


@dataclass(frozen=True, slots=True)
class StepScheduling:
    """The passes over one job's data, the packing of its rollouts, and the handling of a partial last step.

    ``epochs`` is a positive int: the job trains all of its data that many
    times, each pass its own run of optimizer steps.
    ``shuffle`` reorders the rollouts in every pass, deterministically from the
    data's rows. ``remainder`` decides what happens when a pass's rollout
    count is not a multiple of the step size: ``"partial"`` trains the tail as
    one smaller last step, ``"drop"`` leaves it out, and ``"error"`` refuses the
    job data. ``packing_length`` is None or a positive int. When it is set,
    the job's rollouts are first packed into packs of at most that many
    tokens, and one optimizer step trains step-size packs instead of
    step-size rollouts; ``shuffle`` and ``remainder`` then apply to packs (see
    ``pack_rollouts``). The packs decide only which rollouts share a step: the
    loss and the micro-batches stay the component's. Each training backend's
    job parameters make the value (``SlimeJobParameters``,
    ``TinkerJobParameters``), and its ``schedule_job_data`` reads it, as does an
    objective's ``validate_scheduling``.
    """

    epochs: int = 1
    shuffle: bool = False
    remainder: Literal["partial", "drop", "error"] = "partial"
    packing_length: int | None = None

    @classmethod
    def from_parameter(cls, value: object) -> StepScheduling:
        """The value of a job's ``scheduling`` parameter: a mapping of some of the fields, the others at default.

        ``ValueError`` when ``value`` is not a mapping, names another key, or holds a field outside its domain.
        """
        if not isinstance(value, Mapping) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError(
                "the scheduling parameter must be an object of epochs, shuffle, remainder and packing_length"
            )
        return cls(**value)

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ValueError(f"StepScheduling.epochs must be a positive int, got {self.epochs!r}")
        if not isinstance(self.shuffle, bool):
            raise ValueError(f"StepScheduling.shuffle must be a bool, got {self.shuffle!r}")
        if self.remainder not in ("partial", "drop", "error"):
            raise ValueError(f"StepScheduling.remainder must be 'partial', 'drop' or 'error', got {self.remainder!r}")
        if self.packing_length is not None and (
            isinstance(self.packing_length, bool)
            or not isinstance(self.packing_length, int)
            or self.packing_length <= 0
        ):
            raise ValueError(
                f"StepScheduling.packing_length must be None or a positive int, got {self.packing_length!r}"
            )


def check_token_counts(token_counts: Sequence[int]) -> None:
    for count in token_counts:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"token counts must be non-negative integers, got {count!r}")


def pack_rollouts(token_counts: Sequence[int], packing_length: int) -> list[list[int]]:
    """Pack rollouts of ``token_counts`` tokens into packs of at most ``packing_length`` tokens.

    Counts must be non-negative integers and the limit must be a positive integer.
    The result lists every rollout index exactly once. Best-fit decreasing
    fills the packs: each rollout, longest first, goes into the pack whose
    free tokens it fills most closely, or into a new pack. A rollout longer
    than ``packing_length`` is a pack of its own. Packs are ordered by their
    first rollout, and the rollouts in a pack keep their order.
    """
    if isinstance(packing_length, bool) or not isinstance(packing_length, int) or packing_length <= 0:
        raise ValueError(f"packing_length must be a positive int, got {packing_length!r}")
    check_token_counts(token_counts)
    packs: list[list[int]] = []
    # (free tokens, pack index) of the packs that can take more, in ascending order.
    free_tokens: list[tuple[int, int]] = []
    for rollout in sorted(range(len(token_counts)), key=lambda index: (-token_counts[index], index)):
        position = bisect.bisect_left(free_tokens, (token_counts[rollout], -1))
        if position == len(free_tokens):
            packs.append([rollout])
            free, pack = packing_length - token_counts[rollout], len(packs) - 1
        else:
            free, pack = free_tokens.pop(position)
            packs[pack].append(rollout)
            free -= token_counts[rollout]
        if free > 0:
            bisect.insort(free_tokens, (free, pack))
    return sorted((sorted(pack) for pack in packs), key=lambda pack: pack[0])


def schedule_seed(data_id: str) -> int:
    """Deterministic shuffle seed for one job's data, stable across replays."""
    return zlib.crc32(data_id.encode("utf-8"))


def job_data_schedule_seed(data: JobData) -> int:
    """The shuffle seed of one job's data from its rows: a reload numbers the data again, the rows stay the same."""
    ids = [source_record_id(item) for item in trajectories(data)]
    return schedule_seed("|".join(ids) if ids else data.data_id)


@dataclass(frozen=True, slots=True)
class PlannedSchedule:
    """Backend-neutral rollout groups and optimizer-step grouping plan.

    Values: ``ordered_groups`` maps each rollout-group index to its non-empty
    tuple of source row indices in source order. ``step_groups`` holds one or
    more optimizer steps, each a non-empty tuple of rollout-group indices in
    emission order. ``epochs`` and ``rollouts_per_epoch`` are positive ints
    whose product equals the total number of group entries across
    ``step_groups``. ``dropped_rollouts`` is the non-negative count dropped per
    epoch under ``remainder="drop"``. ``tail_units`` is the non-negative unit
    remainder kept in each epoch's final step under ``remainder="partial"``.
    Purpose: ``plan_rollout_steps`` creates it; the Slime and Tinker backend
    ``schedule`` modules convert it into their own step layouts.
    """

    ordered_groups: tuple[tuple[int, ...], ...]
    step_groups: tuple[tuple[int, ...], ...]
    epochs: int
    rollouts_per_epoch: int
    dropped_rollouts: int
    tail_units: int

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.rollouts_per_epoch <= 0 or self.dropped_rollouts < 0 or self.tail_units < 0:
            raise ValueError("a planned schedule has positive epochs/rollouts and non-negative drops/tail")
        if not self.ordered_groups or any(not group or min(group) < 0 for group in self.ordered_groups):
            raise ValueError("a planned schedule has non-empty groups of non-negative source rows")
        if not self.step_groups or any(not step for step in self.step_groups):
            raise ValueError("a planned schedule has one or more non-empty optimizer steps")
        total_groups = sum(len(step) for step in self.step_groups)
        if total_groups != self.epochs * self.rollouts_per_epoch:
            raise ValueError("a planned schedule's steps hold every rollout of every epoch")


def plan_rollout_steps(
    rollout_ids: Sequence[int],
    scheduling: StepScheduling,
    *,
    step_size: int,
    seed: int = 0,
    token_counts: Sequence[int] | None = None,
) -> PlannedSchedule:
    """Group, optionally pack, apply remainder policy, shuffle, and chunk rollouts into steps.

    ``step_size`` is units per optimizer step (rollouts, or packs when
    ``scheduling.packing_length`` is set). ``token_counts`` must hold one token
    count per row when packing is enabled. Raises ``ValueError`` for invalid
    ``step_size``, empty input, missing token counts, or a refused remainder.
    """
    if isinstance(step_size, bool) or not isinstance(step_size, int) or step_size <= 0:
        raise ValueError(f"step_size must be a positive int, got {step_size!r}")
    groups: dict[int, list[int]] = {}
    for row, rollout_id in enumerate(rollout_ids):
        groups.setdefault(rollout_id, []).append(row)
    ordered_groups = tuple(tuple(group) for group in groups.values())
    if not ordered_groups:
        raise ValueError("cannot schedule empty job data")
    if scheduling.packing_length is None:
        unit_name = "rollouts"
        units = [[group] for group in range(len(ordered_groups))]
    else:
        if token_counts is None or len(token_counts) != len(rollout_ids):
            raise ValueError("packing needs the token count of every row")
        unit_name = "packs"
        # Reject invalid rows before another row in the comparison set can mask them.
        check_token_counts(token_counts)
        group_tokens = [sum(token_counts[row] for row in group) for group in ordered_groups]
        units = pack_rollouts(group_tokens, scheduling.packing_length)

    total = len(units)
    dropped = 0
    tail_units = 0
    if total % step_size:
        if scheduling.remainder == "error":
            raise ValueError(
                f"{total} {unit_name} do not form complete optimizer steps of {step_size}; "
                "set the backend's batch size to a divisor, or set the scheduling parameter's remainder to partial or drop"
            )
        if scheduling.remainder == "drop":
            if total < step_size:
                raise ValueError(f"{total} {unit_name} do not form one complete optimizer step of {step_size}")
            dropped = sum(len(unit) for unit in units[total - total % step_size :])
            units = units[: total - total % step_size]
        else:
            tail_units = total % step_size
    kept = sum(len(unit) for unit in units)

    step_groups: list[tuple[int, ...]] = []
    for epoch in range(scheduling.epochs):
        order = list(range(len(units)))
        if scheduling.shuffle:
            random.Random(f"{seed}:{epoch}").shuffle(order)
        step_groups.extend(
            tuple(group for unit in order[first : first + step_size] for group in units[unit])
            for first in range(0, len(order), step_size)
        )

    return PlannedSchedule(
        ordered_groups=ordered_groups,
        step_groups=tuple(step_groups),
        epochs=scheduling.epochs,
        rollouts_per_epoch=kept,
        dropped_rollouts=dropped,
        tail_units=tail_units,
    )


__all__ = [
    "PlannedSchedule",
    "RolloutUnit",
    "StepScheduling",
    "job_data_schedule_seed",
    "pack_rollouts",
    "plan_rollout_steps",
    "rollout_ids",
    "schedule_seed",
]

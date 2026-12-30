"""How the Slime component cuts one job's data into optimizer steps.

``StepScheduling`` (``reef.train.step_scheduling``, shared by the backends) is
the passes over the job data, the packing of its rollouts into steps by token
count, and what happens to a partial last step. The component parses it from
its job parameters. The objective's ``rollout_unit``
says which rows one step keeps together. ``schedule_job_data`` expands both
into a row order and a step layout, which ``preparation`` turns
into Slime's wire rows. ``reef.train.objectives.next_steps`` is the step counter that an objective
keeps in its state. Reef's control plane reads none of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from reef.protocol.training.job_data import JobData, trajectories
from reef.train.step_scheduling import (
    RolloutUnit,
    StepScheduling,
    job_data_schedule_seed,
    plan_rollout_steps,
    rollout_ids,
)


@dataclass(frozen=True, slots=True)
class MaterializedSchedule:
    """Row order and step layout for one job's data.

    ``row_indices[i]`` is the source row of emitted row ``i``. ``rollout_ids[i]``
    is its step-grouping id: the rollouts are numbered 0, 1, ... in emission
    order, distinct per epoch, so every epoch's copy of a rollout is scheduled
    on its own. ``step_sizes`` is the rollout count of every optimizer step in
    order; it is not empty, each entry is positive, and step ``k`` holds the
    rollouts with ids from ``sum(step_sizes[:k])`` up to
    ``sum(step_sizes[:k + 1])``. Its sum is ``epochs * rollouts_per_epoch``,
    with ``epochs`` and ``rollouts_per_epoch`` positive. ``row_indices`` and
    ``rollout_ids`` have one non-negative entry per emitted row, and
    ``rollout_ids`` starts at 0 and grows by 0 or 1 per row up to the last
    rollout, so every rollout has a row. ``dropped_rollouts`` is the
    non-negative tail that ``remainder="drop"`` left out of each epoch, and
    ``tail_rollouts`` the rollouts of each epoch's partial last step under
    ``remainder="partial"``: the last step's size, or 0 when every step is
    full. The constructor checks these conditions. ``materialize_schedule``
    makes the value; ``build_slime_payload`` turns it into Slime's wire rows.
    """

    row_indices: tuple[int, ...]
    rollout_ids: tuple[int, ...]
    step_sizes: tuple[int, ...]
    epochs: int
    rollouts_per_epoch: int
    dropped_rollouts: int
    tail_rollouts: int

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.rollouts_per_epoch <= 0 or self.dropped_rollouts < 0:
            raise ValueError("a schedule has positive epochs and rollouts per epoch, and non-negative drops")
        if not self.step_sizes or any(size <= 0 for size in self.step_sizes):
            raise ValueError("a schedule has one or more optimizer steps, each of one or more rollouts")
        rollouts = sum(self.step_sizes)
        if rollouts != self.epochs * self.rollouts_per_epoch:
            raise ValueError("a schedule's steps hold every rollout of every epoch")
        if self.tail_rollouts not in (0, self.step_sizes[-1]):
            raise ValueError("a schedule's tail is its last step, or 0")
        ids = self.rollout_ids
        if len(self.row_indices) != len(ids) or any(row < 0 for row in self.row_indices):
            raise ValueError("a schedule has one non-negative source row per rollout id")
        if (
            not ids
            or ids[0] != 0
            or ids[-1] != rollouts - 1
            or any(later - earlier not in (0, 1) for earlier, later in pairwise(ids))
        ):
            raise ValueError("a schedule numbers its rollouts 0, 1, ... in emission order, each with a row")

    @property
    def optimizer_steps(self) -> int:
        """The optimizer steps of the schedule, over every epoch."""
        return len(self.step_sizes)


def materialize_schedule(
    rollout_ids: Sequence[int],
    scheduling: StepScheduling,
    *,
    step_size: int,
    seed: int = 0,
    token_counts: Sequence[int] | None = None,
) -> MaterializedSchedule:
    """Expand ``scheduling`` over one job's data whose rows carry ``rollout_ids``.

    ``step_size`` is Slime's units per optimizer step: rollouts, or
    packs when ``scheduling.packing_length`` is set. ``token_counts`` has one
    token count per row; packing requires it. Job data with fewer units
    trains them as one partial step under ``remainder="partial"``. Rows
    sharing a rollout id stay contiguous and in their source order. Units
    keep first-occurrence order unless ``scheduling.shuffle``; epochs are laid
    out back to back.
    """
    planned = plan_rollout_steps(
        rollout_ids,
        scheduling,
        step_size=step_size,
        seed=seed,
        token_counts=token_counts,
    )
    row_indices: list[int] = []
    emitted_ids: list[int] = []
    step_sizes: list[int] = []
    # The rollouts are numbered in emission order, over every epoch.
    next_rollout_id = 0
    for step_groups in planned.step_groups:
        for group in step_groups:
            for row in planned.ordered_groups[group]:
                row_indices.append(row)
                emitted_ids.append(next_rollout_id)
            next_rollout_id += 1
        step_sizes.append(len(step_groups))

    return MaterializedSchedule(
        row_indices=tuple(row_indices),
        rollout_ids=tuple(emitted_ids),
        step_sizes=tuple(step_sizes),
        epochs=planned.epochs,
        rollouts_per_epoch=planned.rollouts_per_epoch,
        dropped_rollouts=planned.dropped_rollouts,
        tail_rollouts=step_sizes[-1] if planned.tail_units else 0,
    )


def schedule_job_data(
    data: JobData, unit: RolloutUnit, scheduling: StepScheduling, *, step_size: int
) -> MaterializedSchedule:
    """The row order and step layout of ``data``: its rollouts under ``unit``, expanded by ``scheduling``.

    Packing counts each trajectory's ``training["tokens"]``.
    """
    token_counts = None
    if scheduling.packing_length is not None:
        token_counts = [len(item.training["tokens"]) for item in trajectories(data)]
    return materialize_schedule(
        rollout_ids(data, unit),
        scheduling,
        step_size=step_size,
        seed=job_data_schedule_seed(data),
        token_counts=token_counts,
    )

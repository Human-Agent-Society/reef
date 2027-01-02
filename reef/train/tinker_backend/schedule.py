"""How the Tinker component cuts one job's data into optimizer steps.

``StepScheduling`` (``reef.train.step_scheduling``, shared by the backends) is
the passes over the job data, the packing of its rollouts into steps by token
count, and what happens to a partial last step. The component parses it from
its job parameters. The objective's ``rollout_unit``
says which rows one step keeps together. ``schedule_job_data`` expands both
into the source rows of each optimizer step, which ``prepare_tinker_job`` turns
into the rows of a Tinker loss. ``reef.train.objectives.next_steps`` is the step counter that an
objective keeps in its state. Reef's control plane reads none of it.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.protocol.training.job_data import JobData, trajectories
from reef.train.step_scheduling import (
    RolloutUnit,
    StepScheduling,
    job_data_schedule_seed,
    plan_rollout_steps,
    rollout_ids,
)


@dataclass(frozen=True, slots=True)
class StepRows:
    """The source rows of every optimizer step of one job, in order.

    ``steps`` holds one or more steps; each is a non-empty tuple of indices into the job's trajectories, the rows
    that the step trains. A row occurs once per epoch that keeps it. ``dropped_rollouts`` is the non-negative
    count of rollouts that ``remainder="drop"`` left out of each epoch. ``schedule_job_data`` makes the value;
    ``prepare_tinker_job`` reads it.
    """

    steps: tuple[tuple[int, ...], ...]
    dropped_rollouts: int

    def __post_init__(self) -> None:
        if not self.steps or any(not step or min(step) < 0 for step in self.steps):
            raise ValueError("a job has one or more optimizer steps, each of one or more non-negative source rows")
        if self.dropped_rollouts < 0:
            raise ValueError("a job drops a non-negative count of rollouts")


def schedule_job_data(data: JobData, unit: RolloutUnit, scheduling: StepScheduling, *, step_size: int) -> StepRows:
    """The source rows of each optimizer step of ``data``: its rollouts under ``unit``, expanded by ``scheduling``.

    A rollout is one trajectory, under ``unit`` ``"attempt"`` the segments of one attempt, or under
    ``"comparison_set"`` the trajectories of one comparison set; a
    trajectory without a comparison set is its own rollout. ``step_size`` is the units of one optimizer step:
    rollouts, or packs when ``scheduling.packing_length`` is set, which counts each trajectory's
    ``training["tokens"]``. Job data with fewer units trains them as one partial step under
    ``remainder="partial"``. The rows of a rollout stay together and in their source order. Units keep
    first-occurrence order unless ``scheduling.shuffle``, whose order depends only on the data's rows and the
    epoch. The epochs follow each other. ``ValueError``: ``step_size`` is not a positive int, the data holds no
    trajectory, or ``scheduling.remainder`` refuses the unit count.
    """
    token_counts = None
    if scheduling.packing_length is not None:
        samples = trajectories(data)
        token_counts = [len(item.training["tokens"]) for item in samples]
    planned = plan_rollout_steps(
        rollout_ids(data, unit),
        scheduling,
        step_size=step_size,
        seed=job_data_schedule_seed(data),
        token_counts=token_counts,
    )
    steps = tuple(
        tuple(row for group in step_groups for row in planned.ordered_groups[group])
        for step_groups in planned.step_groups
    )
    return StepRows(steps, planned.dropped_rollouts)

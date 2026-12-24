"""A training component for the round tests of task recipes, whose task jobs run until a test ends them.

``HeldComponent`` holds each submitted task job in the state ``running``. A test reads the tasks of the job, then
ends it with the rewards of their rollouts. ``task_name`` reads the name of a task from the item ID that a round
registered.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tests.support.runtime_stubs import StubTrainingComponent

from reef.core.training_jobs import JobStatus
from reef.storage.data.training_job import TrainingJob


def task_name(item_id: str) -> str:
    """The name of the task that a round registered as ``item_id``: the ID begins with a digest."""
    return item_id.split("-", 1)[1]


class HeldComponent(StubTrainingComponent):
    """A training component whose task jobs run until a test ends them. ``tasks`` holds the task item IDs of each
    job, in the order of submission.

    With ``rewards_by_name``, the ``rewards`` of ``end`` map the name of each task (``task_name`` of its item ID).
    Without it, they map the item ID itself, such as the seed of an AutoEnvScaling task.
    """

    def __init__(self, checkpoint_root: Path, *, rewards_by_name: bool) -> None:
        super().__init__(checkpoint_root, shares_scenarios=True)
        self.rewards_by_name = rewards_by_name
        self.tasks: list[list[str]] = []

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """Take every task job."""

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.tasks.append([sample.metadata["task"]["name"] for sample in job.data.read().samples])
        self.submitted.append(job)
        self.statuses[job.job_id] = JobStatus(job.job_id, "running")

    def end(
        self, rewards: Mapping[str, Sequence[float]], *, error: str | None = None, saves_artifact: bool = True
    ) -> None:
        """End the last job with the rewards of its tasks in ``rewards``. The job fails with ``error``. A finished
        job saves a checkpoint, unless ``saves_artifact`` is False."""
        job = self.submitted[-1]
        keys = {task: task_name(task) if self.rewards_by_name else task for task in self.tasks[-1]}
        found = {task: list(rewards[key]) for task, key in keys.items() if key in rewards}
        saved = self.train(job) if error is None and saves_artifact else ()
        state = "finished" if error is None else "failed"
        self.statuses[job.job_id] = JobStatus(
            job.job_id, state, saved, metrics={"rollout_rewards": found}, error=error
        )

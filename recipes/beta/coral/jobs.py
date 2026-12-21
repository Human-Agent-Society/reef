"""Samples, the data of one job in the CORAL recipe: complete sibling groups as comparison sets.

When sibling groups are ready (``samples.py``), the trainer of the scenario calls ``make_job_data`` with the
samples of the next job: up to ``buffer_size`` samples, and the rest of each group that those touch. The job's
data holds each sample with its group as ``group_id``. Each group is one comparison set: the ``tttd`` algorithm
computes the advantage of an attempt from the rewards of its siblings (``reef.train.entropic_advantages``).

A group whose attempts all have the same reward stays in the job's data: the stage keeps it for a well-defined
zero-gradient step. TTT-Discover's own stage leaves such a group out when another group of the step trains.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories
from reef.train.jobs.base import Jobs

logger = logging.getLogger(__name__)


def coral_group_id(sample: TrajectorySample) -> str:
    """The comparison group of ``sample``: the group that the pipeline stored it in, else its parent."""
    return sample.group_id if sample.group_id is not None else str(sample.metadata["coral"]["group"])


class CoralJobData(Jobs):
    """CORAL's jobs class: the samples of complete sibling groups become the data of one job.

    Values: the fields of ``Jobs``; ``settings`` is a ``JobsSettings`` (``buffer_size`` and
    ``job_samples``), which a deployment sets under ``recipe.jobs``.
    Purpose: ``CoralRecipe.jobs`` names it. ``make_job_data`` returns the samples in their order, each with its
    group as ``group_id``. It logs the rewards of each group in the namespace ``coral``. ``CoralSamples`` decides
    when a group is complete: a group is fixed when it is first ready, and later siblings form a new group.
    """

    def make_job_data(self, items: tuple[Sample, ...], data_id: str) -> JobData:
        data = JobData(data_id, items)
        # 1. The groups of the job. The pipeline names each stored group (``group_id``); a parent's later
        #    siblings form another group.
        groups: dict[str, list[TrajectorySample]] = {}
        for sample in trajectories(data):
            groups.setdefault(coral_group_id(sample), []).append(sample)
        # 2. Log each group's rewards. A metric is a number, so the group's parent goes to the log line.
        for parent, group in groups.items():
            rewards = tuple(trajectory_reward(sample) for sample in group)
            logger.info("CORAL group %s: %d siblings, rewards %s", parent, len(group), rewards)
            if all(reward == rewards[0] for reward in rewards[1:]):
                # Constant-reward group: keep it for a well-defined zero-gradient
                # step rather than starving the barrier (mirrors TTTD's fallback).
                logger.info("CORAL group %s has constant reward %s", parent, rewards[0])
            self.log_metrics(
                {
                    "siblings": len(group),
                    "reward_min": min(rewards),
                    "reward_max": max(rewards),
                },
                namespace="coral",
            )
        # 3. The job's data: each sample with its group as ``group_id``, which makes the group one comparison
        #    set for the algorithm's ``prepare_job``.
        return replace(
            data,
            samples=tuple(replace(item, group_id=coral_group_id(item)) for item in trajectories(data)),
        )


__all__ = ["CoralJobData", "coral_group_id"]

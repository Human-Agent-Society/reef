"""Samples, the data of one job in TTT-Discover: one complete step without its constant-reward groups.

When a step is ready (``reef.samples.tttd``), the trainer of the scenario calls ``make_job_data`` with the samples of
the step. The job's data is the step's grid, group by group. Each group is one comparison set: the training
service computes the advantages of a rollout from the rewards of its own group (``reef.train.entropic_advantages``).

A group whose rollouts all have the same reward has no relative signal, so the stage leaves it out. It does that
only now, with the complete step, as ``remove_constant_reward_groups`` of the reference implementation does. When
every group is constant, the stage keeps the first group, and the job trains a zero-gradient step.

One job's data is exactly one step. The stage reads the grid from the settings of ``TTTDSamples`` and sets
``max_job_samples`` to its size, so the trainer refuses a larger ``job_samples``. A deployment sets
``job_samples`` to the size of the grid under ``recipe.jobs``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Self

from reef.core.plugins import PluginConfigError
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData, trajectories
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.samples.tttd import TTTDSamples
from reef.train.jobs.base import Jobs


class TTTDJobData(Jobs):
    """TTT-Discover's jobs class: the samples of one complete step become the data of one job.

    Values: the fields of ``Jobs``; ``settings`` is a ``JobsSettings`` (``buffer_size`` and
    ``job_samples``). ``groups_per_step`` and ``rollouts_per_group`` are the grid of the scenario's
    ``TTTDSamples``, and ``max_job_samples`` is their product.
    Purpose: a recipe names it, and so does ``register_set`` of a round. ``make_job_data`` returns the rollouts of the
    step's groups that have different rewards, in grid order, each with the number of its group as ``group_id``. When
    every group is constant, it returns the first group. It raises ``RuntimeError`` for samples that are not of exactly
    one step, and it logs the reward statistics of the step in the namespace ``tttd``.

    The stage has a constructor and a ``from_config`` of its own because it needs the scenario's ``TTTDSamples``
    stage, whose settings hold the grid.
    """

    def __init__(
        self,
        context: PipelineContext,
        samples: TTTDSamples,
        buffer_size: int | None,
        job_samples: int | None,
    ) -> None:
        self.groups_per_step = samples.settings.groups_per_step
        self.rollouts_per_group = samples.settings.rollouts_per_group
        super().__init__(
            context, buffer_size, job_samples, max_job_samples=self.groups_per_step * self.rollouts_per_group
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(samples, TTTDSamples):
            raise PluginConfigError(
                f"{cls.__name__} needs TTTDSamples as its samples class, not {type(samples).__name__}"
            )
        stage = cls(context, samples, settings.buffer_size, settings.job_samples)
        stage.settings = settings
        return stage

    def make_job_data(self, items: tuple[Sample, ...], data_id: str) -> JobData:
        steps = {item.metadata["tttd"]["step"] for item in items}
        if len(steps) != 1:
            raise RuntimeError("TTTDJobData creates exactly one complete step per job")
        step = next(iter(steps))
        data = JobData(data_id, items)

        # 1. Lay the rollouts out as the step's grid again: one tuple for each group, in rollout order.
        samples = {
            (item.metadata["tttd"]["group"], item.metadata["tttd"]["rollout"]): item for item in trajectories(data)
        }
        all_groups = tuple(
            tuple(samples[(group, rollout)] for rollout in range(self.rollouts_per_group))
            for group in range(self.groups_per_step)
        )

        # 2. Leave out each constant-reward group: it has no relative signal. When every group is constant, keep
        #    the first one for a well-defined zero-gradient step. Both match the reference implementation.
        non_constant = tuple(
            group
            for group in all_groups
            if any(trajectory_reward(sample) != trajectory_reward(group[0]) for sample in group[1:])
        )
        training_groups = non_constant or all_groups[:1]

        # 3. Log the rewards of the whole grid, and how many groups train.
        rewards = tuple(trajectory_reward(sample) for group in all_groups for sample in group)
        reward_scale = max(1.0, *(abs(reward) for reward in rewards))
        normalized_rewards = tuple(reward / reward_scale for reward in rewards)
        normalized_mean = math.fsum(normalized_rewards) / len(normalized_rewards)
        reward_mean = normalized_mean * reward_scale
        constant_groups = len(all_groups) - len(non_constant)
        self.log_metrics(
            {
                "step": step,
                "grid_groups": len(all_groups),
                "grid_rollouts": len(rewards),
                "reward_min": min(rewards),
                "reward_max": max(rewards),
                "reward_mean": reward_mean,
                "reward_std": math.sqrt(
                    math.fsum((reward - normalized_mean) ** 2 for reward in normalized_rewards) / len(rewards)
                )
                * reward_scale,
                "reward_zero_fraction": sum(reward == 0 for reward in rewards) / len(rewards),
                "constant_groups": constant_groups,
                "constant_groups_removed": constant_groups - (1 if not non_constant else 0),
                "training_groups": len(training_groups),
                "training_rollouts": sum(len(group) for group in training_groups),
            },
            namespace="tttd",
        )

        # 4. The job's data: the rollouts of the groups that train. ``group_id`` makes each group one comparison
        #    set, which the algorithm's ``prepare_job`` reads.
        return replace(
            data,
            samples=tuple(
                replace(sample, group_id=str(index)) for index, group in enumerate(training_groups) for sample in group
            ),
        )


__all__ = ["TTTDJobData"]

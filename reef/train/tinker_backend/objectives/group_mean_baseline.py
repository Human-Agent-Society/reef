"""The built-in ``group_mean_baseline`` algorithm on Tinker: each trajectory's advantage is its reward minus the mean
reward of its group, on Tinker's built-in importance-sampling loss.

The training service resolves ``GroupMeanBaselineAlgorithm`` for a job whose ``objective`` is
``group_mean_baseline``. Once for each job, it calls ``prepare_job`` with the job's complete data. The rollouts of one
task form one group in a task job, and a trajectory carries its group as ``group_id`` in any other job.

The advantage is not divided by the group's standard deviation. With partial credit, a group whose rewards differ a
little (1.0 and 0.9) would otherwise train as hard as one whose rewards differ fully (1.0 and 0.0). This module
imports no Tinker SDK and no torch.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from typing import Any

from reef.protocol.training.job_data import JobData, group_attempts, trajectory_groups
from reef.train.objectives import TrainingSignal, attempt_reward, next_steps
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss


class GroupMeanBaselineAlgorithm(ImportanceSamplingLoss):
    """The ``group_mean_baseline`` algorithm on Tinker: each trajectory trains on its reward minus the mean reward of
    its group.

    Values: the attributes of ``ImportanceSamplingLoss``; ``loss_family`` stays ``importance_sampling``, Tinker's
    built-in loss with the rollout log-probabilities as the reference. ``name`` is ``group_mean_baseline``. It takes
    no option. ``rollout_unit`` is ``attempt``, since the baseline counts attempts: the segments of one attempt train
    in one optimizer step.
    Purpose: ``BUILTIN_ALGORITHMS`` holds it as ``group_mean_baseline``, the name that a job's ``objective`` gives. The
    training service calls ``prepare_job`` once for each job; the loss of each optimizer step is the base class's.
    """

    name = "group_mean_baseline"
    rollout_unit = "attempt"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """The advantage of each sample of ``data``: its attempt's reward minus the mean reward of its group's attempts.

        Consecutive segments of one multi-segment attempt (``training["segment"]``) count once in the group mean and
        each receives the attempt's advantage. A group whose attempts' rewards are all equal gets 0. A job whose
        groups are all equal is skipped, and its state stays as it is. Else the job trains, and the state counts it
        (``steps``). ``ValueError``: a trajectory has no ``group_id`` or no finite reward, the trajectories of a group
        are not contiguous, or a group has malformed segments or segments of one attempt with different rewards.
        """
        advantages: list[float] = []
        constant_groups = 0
        groups = trajectory_groups(data)
        for group in groups:
            attempts = group_attempts(group)
            rewards = [attempt_reward(attempt) for attempt in attempts]
            if len(set(rewards)) == 1:
                constant_groups += 1
                advantages.extend(0.0 for attempt in attempts for _ in attempt)
            else:
                mean = statistics.fmean(rewards)
                for attempt, reward in zip(attempts, rewards, strict=True):
                    advantages.extend(reward - mean for _ in attempt)
        if groups and constant_groups == len(groups):
            # Zero advantages everywhere train nothing: skip the step and keep the weights and the step count.
            return TrainingSignal(
                "skip", dict(state), {"constant_groups": constant_groups, "skipped": "every group is constant"}
            )
        steps = next_steps(state)
        values = tuple(advantages)
        return TrainingSignal(
            "train",
            {"steps": steps},
            {"advantages": values, "constant_groups": constant_groups, "steps": steps},
            values,
        )


__all__ = ["GroupMeanBaselineAlgorithm"]

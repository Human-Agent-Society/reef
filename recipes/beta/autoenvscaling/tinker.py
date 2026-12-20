"""Training, on Tinker: AutoEnvScaling's algorithm, each rollout's reward minus its task's mean reward.

AutoEnvScaling has no recipe class of its own: its recipe files run the generated-task method
(``GeneratedTaskSamples`` and ``GeneratedTaskJobData`` over ``WeightTrainingRecipe``). A task job names this
algorithm as its ``objective`` by its dotted reference, as the AutoEnvScaling examples on Tinker do. The training service resolves the reference.
Once for each job, it calls ``prepare_job`` with the job's complete data, in which the rollouts of each task form
one group.

The loss is Tinker's built-in importance-sampling loss, with the rollout's advantage on every response token
that the loss mask selects. The advantage is not divided by the group's standard deviation, as it is in the
AutoEnvScaling and DAPO recipes: with partial credit, a group whose rewards differ a little (1.0 and 0.9) would
otherwise train as hard as one whose rewards differ fully (1.0 and 0.0). A group whose rewards are all equal gets
0. A job whose groups are all equal trains nothing, so it is skipped and keeps its weights and step count.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from typing import Any

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.training.job_data import JobData, trajectory_groups
from reef.train.objectives import TrainingSignal
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss
from reef.train.tinker_backend.schedule import next_steps


class AutoEnvScalingAlgorithm(ImportanceSamplingLoss):
    """The ``autoenvscaling`` algorithm on Tinker: each rollout trains on its reward minus its task's mean reward.

    Values: the attributes of ``ImportanceSamplingLoss``; ``loss_family`` stays ``importance_sampling``, Tinker's
    built-in loss with the rollout log-probabilities as the reference. ``name`` is ``autoenvscaling``.
    Purpose: a job's ``objective`` parameter names the class by reference. The training service calls
    ``prepare_job`` once for each job; the loss of each optimizer step is the base class's.
    """

    name = "autoenvscaling"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """The advantages of a task job: in each task's group, the reward minus the group's mean reward.

        A group whose rewards are all equal gets 0. A job whose groups are all equal is skipped, and its state
        stays as it is. Else the job trains, and the state counts it (``steps``).
        """
        advantages: list[float] = []
        constant_groups = 0
        groups = 0
        for group in trajectory_groups(data):
            groups += 1
            rewards = [trajectory_reward(sample) for sample in group]
            mean = statistics.fmean(rewards)
            spread = statistics.pstdev(rewards)
            if spread == 0.0:
                constant_groups += 1
            advantages.extend(reward - mean if spread else 0.0 for reward in rewards)
        if groups and constant_groups == groups:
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


#: The name that deployment files and stored jobs give as the ``objective`` reference
#: (``recipes.beta.autoenvscaling.tinker:AutoEnvScalingTinkerObjective``). It is the algorithm class.
AutoEnvScalingTinkerObjective = AutoEnvScalingAlgorithm

__all__ = ["AutoEnvScalingAlgorithm", "AutoEnvScalingTinkerObjective"]

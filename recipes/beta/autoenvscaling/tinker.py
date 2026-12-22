"""Training, on Tinker: AutoEnvScaling's algorithm, each rollout's reward minus its task's mean reward.

AutoEnvScaling has no recipe class of its own: its recipe files run the generated-task method
(``GeneratedTaskSamples`` and ``GeneratedTaskJobData`` over ``WeightTrainingRecipe``). A task job names this
algorithm as its ``objective`` by its dotted reference, as the AutoEnvScaling examples on Tinker do. The training service resolves the reference.
Once for each job, it calls ``prepare_job`` with the job's complete data, in which the rollouts of each task form
one group.

The algorithm is Tinker's built-in ``group_mean_baseline`` under AutoEnvScaling's own name. The advantage is not
divided by the group's standard deviation, as it is in the AutoEnvScaling and DAPO recipes.
"""

from __future__ import annotations

from reef.train.tinker_backend.objectives.group_mean_baseline import GroupMeanBaselineAlgorithm


class AutoEnvScalingAlgorithm(GroupMeanBaselineAlgorithm):
    """The ``autoenvscaling`` algorithm on Tinker: each rollout trains on its reward minus its task's mean reward.

    Values: the attributes of ``GroupMeanBaselineAlgorithm``; ``name`` is ``autoenvscaling``.
    Purpose: a job's ``objective`` parameter names the class by reference, as deployment files and stored jobs do.
    """

    name = "autoenvscaling"


#: The name that deployment files and stored jobs give as the ``objective`` reference
#: (``recipes.beta.autoenvscaling.tinker:AutoEnvScalingTinkerObjective``). It is the algorithm class.
AutoEnvScalingTinkerObjective = AutoEnvScalingAlgorithm

__all__ = ["AutoEnvScalingAlgorithm", "AutoEnvScalingTinkerObjective"]

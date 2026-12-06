"""Samples: what a report becomes in SAO, one scored rollout as one sample.

The samples service calls ``make_sample`` once for each stored report, with the report and the model calls of the
rollout that it references. The sample is the rollout as one trajectory, with the report's score as its reward.
SAO compares no rollouts of one prompt, so no report waits for another: each one trains by itself.

SAO updates asynchronously: the served model can change while a rollout runs. How far a rollout may lag behind the
served artifact is the algorithm's bound (``SaoAlgorithm.max_artifact_lag``, ``recipe.algorithm.max-artifact-lag``):
the samples service marks an older rollout stale, and it never trains.

The stage renders no tokens. The training service renders the sample with the model's chat template
(``reef.core.trajectory.rendering``): the tokens of the model's replies train, and they are the action tokens of
SAO's advantages (``slime/worker.py``).
"""

from __future__ import annotations

from reef.core.job_data import TrajectorySample
from reef.samples import ReportContext, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings


class SAOSamples(ReportSamples):
    """SAO's samples stage: one scored rollout becomes one trajectory sample.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``SampleAssemblySettings``, and each report owns its
    inference records (``exclusive_sources``).
    Purpose: ``SAORecipe.samples`` names it. ``make_sample`` returns the rollout as a trajectory sample with the
    report's score as its reward. It raises ``ValueError`` for a report without a finite score, and for a report
    of several trajectories without ``accept_multi_turn_policy_samples``.
    """

    settings_type = SampleAssemblySettings
    settings: SampleAssemblySettings
    # A rollout is the data of one report, so a report that ends releases its inference records with it.
    exclusive_sources = True

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        # 1. The rollout is the sample, and the report's score is its reward. The sample is the last call of
        #    the rollout: its request holds the earlier turns as context, and its reply trains. With
        #    ``accept_multi_turn_policy_samples`` the sample is every call, and every reply trains.
        sample = SampleAssembly(self.settings).build(context, context.require_score())

        # 2. The sample keeps the time of the rollout's last call. The training service reports from it how
        #    long a rollout waited before it trained (``sao/queue_age_s_*``).
        return sample.with_training(rollout_created_at=context.ends[-1].created_at)


__all__ = ["SAOSamples"]

"""Samples: one scored rollout becomes one trajectory sample that trains by itself.

The samples service calls ``ScoredRolloutSamples.make_sample`` once for each stored report, with the report and the
model calls of the rollout that it references. The sample is the rollout as one trajectory, with the report's score
as its reward. No report waits for another: the stage compares no rollouts of one prompt.

A rollout can lag behind the served artifact when the weights change while it runs. The recipe's bound
(``recipe.algorithm.max-artifact-lag``) decides how far: control marks an older rollout stale, and it
never trains.

The stage renders no tokens. The training service renders the sample with the model's chat template
(``reef.core.trajectory.rendering``), and the tokens of the model's replies train.
"""

from __future__ import annotations

import math

from reef.protocol.samples import TrajectorySample
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.samples.reports import ReportSamples, SkippedReport


class ScoredRolloutSamples(ReportSamples):
    """One scored rollout becomes one trajectory sample, with the time of the rollout's last call.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``SampleAssemblySettings``, and each report owns its
    inference records (``exclusive_sources``).
    Purpose: the ``pipeline.samples`` section of a recipe file names it, as SAO's examples do. ``make_sample``
    returns the rollout as a trajectory sample with the report's score as its reward, and the time of its last call
    as the training metadata ``rollout_created_at``. A report without a finite score does not train
    (``SkippedReport``). It raises ``ValueError`` for a report of several trajectories without
    ``accept_multi_turn_policy_samples``: with that setting, the report trains.
    """

    settings_type = SampleAssemblySettings
    settings: SampleAssemblySettings
    # A rollout is the data of one report, so a report that ends releases its inference records with it.
    exclusive_sources = True

    def make_sample(self, context: ReportContext) -> TrajectorySample | SkippedReport:
        if context.score is None or not math.isfinite(context.score):
            return SkippedReport("it has no finite score")

        # 1. The rollout is the sample, and the report's score is its reward. The sample is the last call of
        #    the rollout: its request holds the earlier turns as context, and its reply trains. With
        #    ``accept_multi_turn_policy_samples`` the sample is every call, and every reply trains.
        sample = SampleAssembly(self.settings).build(context, context.score)

        # 2. The sample keeps the time of the rollout's last call. The training service can report from it how
        #    long a rollout waited before it trained, as SAO's ``sao/queue_age_s_*`` metrics do.
        return sample.with_training(rollout_created_at=context.ends[-1].created_at)


__all__ = ["ScoredRolloutSamples"]

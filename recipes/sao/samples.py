"""Samples: what a report becomes in SAO, one scored rollout as one sample.

The samples service calls ``make_sample`` once for each stored report, with the report and the model calls of the
rollout that it references. The sample is the rollout as one trajectory, with the report's score as its reward.
SAO compares no rollouts of one prompt, so no report waits for another: each one trains by itself.

SAO updates asynchronously: the served model can change while a rollout runs. The samples service asks
``is_stale`` about the samples that no job trained, when it stores them and when the served artifact changes. A
rollout that lags at most ``max_artifact_lag`` artifacts behind the served one still trains. An older one is
marked stale and never trains.

The stage renders no tokens. The training service renders the sample with the model's chat template
(``reef.core.chat_rendering``): the tokens of the model's replies train, and they are the action tokens of
SAO's advantages (``slime/worker.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from reef.core.config import config_option
from reef.core.job_data import Sample, TrajectorySample
from reef.samples import ReportContext, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
from reef.samples.context import PipelineContext
from reef.samples.staleness import ServedArtifacts, lags_behind


@dataclass(frozen=True)
class SAOSettings(SampleAssemblySettings):
    """The settings of ``SAOSamples``, which a deployment sets under ``recipe.samples``.

    Values: the keys of ``SampleAssemblySettings``; and ``max_artifact_lag``, a non-negative int (not a bool). The
    constructor refuses other values.
    Purpose: ``SAOSamples`` parses its config with it and reads it as ``self.settings``.
    """

    max_artifact_lag: int = config_option(
        0,
        help=(
            "The artifacts that the scenario served after the one that sampled a rollout, at most, for the rollout "
            "to train; 0 trains only rollouts of the served artifact."
        ),
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        lag = self.max_artifact_lag
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
            raise ValueError(f"max_artifact_lag must be a non-negative int, got {lag!r}")


class SAOSamples(ReportSamples):
    """SAO's samples stage: one scored rollout becomes one trajectory sample.

    Values: the fields of ``ReportSamples``; ``settings`` is an ``SAOSettings``, and each report owns its
    inference records (``exclusive_sources``).
    Purpose: ``SAORecipe.samples`` names it. ``make_sample`` returns the rollout as a trajectory sample with the
    report's score as its reward. It raises ``ValueError`` for a report without a finite score, and for a report
    of several trajectories without ``accept_multi_turn_policy_samples``. ``is_stale`` is whether a sample lags
    more than ``max_artifact_lag`` artifacts behind the served one.
    """

    settings_type = SAOSettings
    settings: SAOSettings

    def __init__(self, context: PipelineContext) -> None:
        # A rollout is the data of one report, so a report that ends releases its inference records with it.
        super().__init__(context, exclusive_sources=True)

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        # 1. The rollout is the sample, and the report's score is its reward. The sample is the last call of
        #    the rollout: its request holds the earlier turns as context, and its reply trains. With
        #    ``accept_multi_turn_policy_samples`` the sample is every call, and every reply trains.
        sample = SampleAssembly(self.settings).build(context, context.require_score())

        # 2. The sample keeps the time of the rollout's last call. The training service reports from it how
        #    long a rollout waited before it trained (``sao/queue_age_s_*``).
        return sample.with_training(rollout_created_at=context.ends[-1].created_at)

    def is_stale(self, samples: Sequence[Sample], served: ServedArtifacts) -> bool:
        # The model that sampled a rollout may be up to ``max_artifact_lag`` artifacts older than the served one.
        # The importance ratio of the loss is against the weights at the start of training (``slime/worker.py``),
        # so it does not measure this lag: the bound is the only limit on it.
        return lags_behind(samples, served, self.settings.max_artifact_lag)


__all__ = ["SAOSamples", "SAOSettings"]

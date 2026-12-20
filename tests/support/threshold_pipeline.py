"""Shared policy pipeline test double: assemble every valid scored report, and batch the samples as they come."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.control.trainers.pipeline import TrainingPipeline
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples import ReportContext, ReportGrouping, ReportSamples, Samples
from reef.samples.context import PipelineContext
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.train.jobs import Jobs, JobsSettings

#: The config of ``ThresholdSamples``: the sample assembly. A recipe file's ``recipe.samples.max-artifact-lag``, the
#: older place of the staleness bound, reaches the pipeline as its bound, not this class.
ThresholdSettings = SampleAssemblySettings


class ThresholdSamples(ReportSamples):
    """One report becomes one sample, with no score filtering; every report by itself, or in ``grouping``'s groups."""

    settings_type = ThresholdSettings
    settings: ThresholdSettings

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        return SampleAssembly(self.settings).build(context, context.require_score())


class ThresholdJobData(Jobs):
    """Batch the tasks of ``ThresholdSamples`` as they come."""

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = JobsSettings.parse(config, plugin_class=cls)
        return cls(context, settings.buffer_size, settings.job_samples)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def threshold_pipeline(
    context: PipelineContext,
    *,
    buffer_size: int | None = None,
    job_samples: int | None = None,
    accept_multi_turn: bool = False,
    grouping: ReportGrouping | None = None,
    samples: Samples | None = None,
    jobs: Jobs | None = None,
    max_artifact_lag: int = 0,
) -> TrainingPipeline:
    """Every report by itself (or in ``grouping``'s groups), one sample each, batched by ``ThresholdJobData`` (or
    ``jobs``). ``samples`` replaces the ``ThresholdSamples`` class.

    ``job_samples`` is the job size of the default jobs class, and
    ``max_artifact_lag`` is the pipeline's staleness bound.
    """
    settings = ThresholdSettings(accept_multi_turn_policy_samples=accept_multi_turn)
    return TrainingPipeline(
        context,
        samples=(ThresholdSamples(context, settings, grouping=grouping) if samples is None else samples),
        jobs=ThresholdJobData(context, buffer_size, job_samples) if jobs is None else jobs,
        max_artifact_lag=max_artifact_lag,
    )

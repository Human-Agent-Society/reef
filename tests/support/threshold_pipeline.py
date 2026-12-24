"""Shared policy pipeline test double: assemble every valid scored report, and batch the samples as they come."""

from __future__ import annotations

import math

from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.samples.reports import ReportGrouping, ReportSamples
from reef.train.jobs.base import Jobs


class ThresholdSamples(ReportSamples):
    """One report becomes one sample, with no score filtering; every report by itself, or in ``grouping``'s groups."""

    settings_type = SampleAssemblySettings
    settings: SampleAssemblySettings

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        if context.score is None or not math.isfinite(context.score):
            raise ValueError("training data requires a finite report score")
        return SampleAssembly(self.settings).build(context, context.score)


class ThresholdJobData(Jobs):
    """Batch the tasks of ``ThresholdSamples`` as they come."""

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


def threshold_pipeline(
    context: PipelineContext,
    stores: PipelineStores | None = None,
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
    settings = SampleAssemblySettings(accept_multi_turn_policy_samples=accept_multi_turn)
    return TrainingPipeline(
        context,
        stores=stores,
        samples=(ThresholdSamples(context, settings, grouping=grouping) if samples is None else samples),
        jobs=ThresholdJobData(context, buffer_size, job_samples) if jobs is None else jobs,
        max_artifact_lag=max_artifact_lag,
    )

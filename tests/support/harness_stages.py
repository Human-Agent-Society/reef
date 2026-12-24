"""The stages and pipelines that train a harness on reported or recorded traffic, for tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from tests.support.recipe_stages import StageClasses

from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.core.plugins import NoSettings
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.records import AgentRecord
from reef.protocol.samples import TrajectorySample
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.trajectories import TrajectorySamples, TrajectorySet
from reef.train.jobs.traces import TraceJobData


class InferenceSamples(TrajectorySamples):
    """Each recorded inference by itself as one unscored trace sample: every call ends its own run at once.

    The proposer contract requires handling unscored samples. It takes no config.
    """

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(context)

    def run_ends_after(self, last_call: AgentRecord, next_call: AgentRecord | None) -> float:
        return 0.0

    def trajectory_sample(self, record_set: TrajectorySet) -> TrajectorySample | None:
        # A run is one call; the request of the call holds the turns before it.
        return make_trajectory(record_set.calls[-1:])


def harness_stages(
    *, inference: bool = False, buffer_size: int | None = None, job_samples: int | None = None
) -> PipelineSettings:
    """The stages of ``reports_pipeline``, or with ``inference`` of ``records_pipeline``, with their sizes as config."""
    sizes = {"buffer_size": buffer_size, "job_samples": job_samples}
    classes = StageClasses(InferenceSamples if inference else ReportSamples, TraceJobData)
    return classes.settings(jobs={key: value for key, value in sizes.items() if value is not None})


def reports_pipeline(
    context: PipelineContext,
    stores: PipelineStores | None = None,
    *,
    buffer_size: int | None = None,
    job_samples: int | None = None,
) -> TrainingPipeline:
    """Harness traces from reported scores: the default stages, built directly."""
    return TrainingPipeline(
        context,
        stores=stores,
        samples=ReportSamples(context),
        jobs=TraceJobData(context, buffer_size, job_samples),
    )


def records_pipeline(
    context: PipelineContext,
    stores: PipelineStores | None = None,
    *,
    buffer_size: int | None = None,
    job_samples: int | None = None,
) -> TrainingPipeline:
    """Harness traces from recorded inference traffic, unscored: the inference stages, built directly."""
    return TrainingPipeline(
        context,
        stores=stores,
        samples=InferenceSamples(context),
        jobs=TraceJobData(context, buffer_size, job_samples),
    )

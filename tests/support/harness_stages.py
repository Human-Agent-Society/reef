"""The stages and pipelines of a harness evolution recipe, for tests of its training."""

from __future__ import annotations

from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.traces import InferenceSamples
from reef.train.jobs.traces import TraceJobData

#: The ``pipeline`` section that evolves on recorded inference traffic alone, without reports.
INFERENCE_STAGES = {
    "samples": {"module": "reef.samples.traces:InferenceSamples"},
}


def harness_stages(
    *, inference: bool = False, buffer_size: int | None = None, job_samples: int | None = None
) -> PipelineSettings:
    """The harness evolution stages as a deployment's ``pipeline`` section configures them."""
    section: dict = dict(INFERENCE_STAGES) if inference else {}
    sizes = {"buffer_size": buffer_size, "job_samples": job_samples}
    stage_config = {key: value for key, value in sizes.items() if value is not None}
    if stage_config:
        section["jobs"] = {"config": stage_config}
    return PipelineSettings.from_setting(section, spec=HarnessEvolutionRecipe.pipeline_spec(), environ={})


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

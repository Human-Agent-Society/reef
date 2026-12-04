"""The stages and pipelines of a harness evolution recipe, for tests of its training."""

from __future__ import annotations


from reef.control.trainers.pipeline import TrainingPipeline
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.recipe.stages import PipelineSettings
from reef.samples.context import PipelineContext
from reef.samples.traces import InferenceSamples, TraceSamples
from reef.train.sample2job.traces import TraceJobData


#: The ``pipeline`` section that evolves on recorded inference traffic alone, without reports.
INFERENCE_STAGES = {
    "record2sample": {"module": "reef.samples.traces:InferenceSamples"},
}


def harness_stages(
    *, inference: bool = False, buffer_size: int | None = None, job_samples: int | None = None
) -> PipelineSettings:
    """The harness evolution stages as a deployment's ``pipeline`` section configures them."""
    section: dict = dict(INFERENCE_STAGES) if inference else {}
    sizes = {"buffer_size": buffer_size, "job_samples": job_samples}
    stage_config = {key: value for key, value in sizes.items() if value is not None}
    if stage_config:
        section["sample2job"] = {"config": stage_config}
    return PipelineSettings.from_setting(section, spec=HarnessEvolutionRecipe.pipeline_spec(), environ={})


def reports_pipeline(
    context: PipelineContext, buffer_size: int | None = None, job_samples: int | None = None
) -> TrainingPipeline:
    """Harness traces from reported scores: the default stages, built directly."""
    return TrainingPipeline(
        context,
        samples=TraceSamples(context),
        sample2job=TraceJobData(context, buffer_size, job_samples),
    )


def records_pipeline(
    context: PipelineContext, buffer_size: int | None = None, job_samples: int | None = None
) -> TrainingPipeline:
    """Harness traces from recorded inference traffic, unscored: the inference stages, built directly."""
    return TrainingPipeline(
        context,
        samples=InferenceSamples(),
        sample2job=TraceJobData(context, buffer_size, job_samples),
    )

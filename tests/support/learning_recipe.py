"""A recipe that trains the scored reports of its scenario, and the dispatcher of its scenarios. These helpers end with
the recipe classes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from tests.support import record_import
from tests.support.fixed_recipe import FixedRecipe
from tests.support.recipe_stages import job_sized_stages
from tests.support.runtime_stubs import RecordedJob, RecordingComponent, StubInferenceRuntime
from tests.support.samples import made_task

from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.protocol.training.job_data import JobData
from reef.samples.reports import ReportSamples
from reef.train.jobs.base import Jobs


class FeedbackSamples(ReportSamples):
    def make_sample(self, context):
        return made_task(context.report.agent_record_id, metadata=context.inferences[0].payload)


class FeedbackJobData(Jobs):
    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


@dataclass(frozen=True, kw_only=True)
class LearningRecipe(WeightTrainingRecipe):
    """A weight recipe that makes one sample of each scored report and trains two samples in a job.
    ``dispatcher_for`` gives its scenarios a ``RecordingComponent`` that keeps the jobs in ``batches``."""

    batches: list[RecordedJob] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            object.__setattr__(self, "pipeline_stages", job_sized_stages(self.pipeline_spec(), job_samples=2))
        super().__post_init__()

    @classmethod
    def pipeline_spec(cls):
        return PipelineSpec(FeedbackSamples, FeedbackJobData)

    @property
    def report_type(self):
        return ScoredRolloutReport


def dispatcher_for(tmp_path, recipe, live=None):
    """``record_import.dispatcher_for`` whose scenarios run ``recipe``, a ``LearningRecipe``: its
    ``RecordingComponent`` takes the jobs, and a stub runtime serves when ``live`` has none."""
    live = LiveObjects(runtime=StubInferenceRuntime()) if live is None else live
    live = replace(live, training=RecordingComponent(recipe.batches))
    return record_import.dispatcher_for(tmp_path, live, FixedRecipe(recipe))

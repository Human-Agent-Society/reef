"""A dispatcher with a learning recipe, and the records that a test imports into it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from tests.support.runtime_stubs import (
    RecordedJob,
    RecordingComponent,
    StubFacts,
    StubInferenceRuntime,
    job_sized_stages,
)
from tests.support.samples import made_task

from reef.artifact import InMemoryRepositoryBackend
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.core.reports import ScoredRolloutReport
from reef.samples import ReportSamples
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train import JobData
from reef.train.jobs import Jobs, JobsSettings


def inference_payload(text):
    return {
        "model": "example-model",
        "messages": [{"role": "user", "content": text}],
        "response": {"choices": [{"message": {"role": "assistant", "content": f"answer:{text}"}}]},
        "metadata": {"source": "fixture"},
    }


def imported(record_id, payload=None, request_type="inference"):
    return {
        "agent_record_id": record_id,
        "request_type": request_type,
        "payload": inference_payload(record_id) if payload is None else payload,
    }


class FeedbackSamples(ReportSamples):
    def make_sample(self, context):
        return made_task(context.report.agent_record_id, metadata=context.inferences[0].payload)


class FeedbackJobData(Jobs):
    @classmethod
    def from_config(cls, config, *, context, samples, environ):
        settings = JobsSettings.parse(config, plugin_class=cls)
        return cls(context, settings.buffer_size, settings.job_samples)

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
    """A dispatcher for ``recipe`` on ``live``. A ``LearningRecipe`` also gets a ``RecordingComponent``, whose jobs
    the dispatcher's training worker runs, and a stub runtime when ``live`` has none."""
    if isinstance(recipe, LearningRecipe):
        component = RecordingComponent(recipe.batches)
        live = replace(
            LiveObjects(runtime=StubInferenceRuntime()) if live is None else live,
            training_component=component,
            training_facts=StubFacts(component),
        )
    return Dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    )

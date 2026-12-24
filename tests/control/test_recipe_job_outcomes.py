"""The samples class of a recipe learns the end of each job once its commit settled. This test ends with the recipe
classes."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.component_trainers import advance_job
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.samples_service import make_samples
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples
from tests.support.training_deployment import LocalFacts

from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import Trainer
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobOutcome
from reef.samples.base import SampleStage
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportStage
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.record_items import ItemRecordStore
from reef.train.component import ScenarioRoot, TrainingComponent


class FakeFacts(LocalFacts):
    """The facts of ``FakeComponent``: ``concurrent_jobs`` is ``concurrent``."""

    name = "fake"

    def __init__(self, concurrent: bool) -> None:
        self.concurrent_jobs = concurrent


class FakeComponent(TrainingComponent):
    """Records each job; a test sets what ``status`` reports."""

    def __init__(self, *, runs_concurrent_jobs: bool = False) -> None:
        super().__init__(FakeFacts(runs_concurrent_jobs))
        self.jobs: list[TrainingJob] = []
        self.statuses: dict[str, JobStatus] = {}
        self.cancelled: list[str] = []
        self.imported: list[Path] = []

    def root_start(self, root: ScenarioRoot) -> str:
        return "fake:base"

    def import_start(self, artifact_dir: Path) -> str:
        self.imported.append(artifact_dir)
        return f"fake:{artifact_dir.name}"

    def submit(self, job: TrainingJob) -> None:
        self.jobs.append(job)
        self.statuses.setdefault(job.job_id, JobStatus(job.job_id, "running"))

    def status(self, job_id: str) -> JobStatus:
        return self.statuses[job_id]

    def cancel(self, job_id: str) -> None:
        self.cancelled.append(job_id)


@pytest.fixture
def component():
    return FakeComponent()


def loop_with(component, *, scenario="math"):
    return JobLoop(component, scenario=scenario)


def scored_records() -> ItemRecordStore:
    """A record store with one inference and its report: one ready batch for the threshold pipeline."""
    records = memory_records("math")
    records.append(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.INFERENCE,
            payload={"tokens": [1, 2], "loss_mask": [0, 1], "rollout_log_probs": [-0.2]},
            agent_record_id="i1",
        )
    )
    records.append(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            payload={"score": 1.0, "references": ["i1"]},
            agent_record_id="r1",
            references=("i1",),
        )
    )
    return records


class EndedJobs(ThresholdSamples):
    """Threshold samples whose stage keeps each job outcome the pipeline gives it, in order (``outcomes``)."""

    def __init__(self, context: PipelineContext) -> None:
        super().__init__(context)
        self.outcomes: list[JobOutcome] = []

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return EndedJobsStage(self, context)


class EndedJobsStage(ReportStage):
    samples: EndedJobs

    def job_ended(self, outcome: JobOutcome) -> None:
        self.samples.outcomes.append(outcome)


@pytest.mark.unit
def test_the_pipeline_learns_a_jobs_outcome_exactly_when_the_commit_of_its_end_settles(component, tmp_path):
    stages: list[EndedJobs] = []

    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        stages.append(EndedJobs(context))
        return TrainingPipeline(
            context,
            stores=stores,
            samples=stages[-1],
            jobs=ThresholdJobData(context, None, 1),
        )

    trainer = Trainer.build(
        "math", scored_records(), pipeline_factory=pipeline, job_loop=loop_with(component), root=STUB_ROOT
    )
    [ended] = stages
    make_samples(trainer)
    submitted = advance_job(trainer.jobs)
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(submitted))
    [job] = component.jobs
    saved = SavedCheckpoint(0, str(tmp_path / "0"), None, content="stored:0")
    component.statuses[job.job_id] = JobStatus(job.job_id, "running", (saved,))
    published = advance_job(trainer.jobs)
    trainer.jobs.settle_commit(trainer.jobs.prepare_commit(published))
    assert ended.outcomes == [], "neither the submission nor a checkpoint publication ends the job"

    metrics = {"rollout_rewards": {"task-a": [1.0, 0.0]}}
    component.statuses[job.job_id] = JobStatus(job.job_id, "finished", (saved,), metrics)
    finished = advance_job(trainer.jobs)
    prepared = trainer.jobs.prepare_commit(finished)
    assert ended.outcomes == [], "the end is not durable before its commit settles"
    trainer.jobs.settle_commit(prepared)
    assert ended.outcomes == [], "the samples service reads the end, not the commit"
    make_samples(trainer)
    assert ended.outcomes == [JobOutcome(job.job_id, "fake", "finished", metrics)]
    trainer.jobs.settle_commit(prepared)
    make_samples(trainer)
    assert len(ended.outcomes) == 1, "a settled commit is not applied again"

    # A restart can fall between the end's commit and the stage taking it: the next trainer gives it again.
    restarted = Trainer.build(
        "math",
        scored_records(),
        pipeline_factory=pipeline,
        job_loop=loop_with(component),
        algorithm_state=trainer.algorithm_state_dict(),
    )
    assert stages[-1].outcomes == [], "a control process that makes no samples never feeds the stage"
    make_samples(restarted)
    assert stages[-1].outcomes == ended.outcomes

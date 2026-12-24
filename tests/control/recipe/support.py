"""Shared pieces of the generated-task tests: a scripted generator, inline generation jobs, and a pipeline that commits
each job's submission, with the helpers that build and train it."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from tests.support.generated_task_jobs import GeneratedTaskJobData
from tests.support.harbor_tasks import task_for
from tests.support.sample_entries import request_entries
from tests.support.samples import open_sample_store
from tests.support.task_service_stubs import StandInGenerator

from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.core.snapshot import SnapshotRef
from reef.core.tasks.harbor import HarborTask
from reef.execution.jobs import Failed
from reef.protocol.samples.generator import TaskGenerationRequest
from reef.protocol.training.job_data import JobOutcome
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    GenerationRequests,
    GenerationRunner,
)
from reef.samples.generated_tasks.generator import (
    GeneratedTaskResult,
    GeneratorState,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskStage
from reef.samples.generated_tasks.settings import GeneratedTaskSettings
from reef.storage.data.tasks import GenerationState, SplitName, StoredTask, TaskReads, TaskStoreError, TaskStoreReads
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioStore
from reef.train.jobs.base import JobsSettings

DESCRIPTION = "shell tasks with hidden state under /var and /etc"


class ScriptedGenerator(TaskGenerator):
    """A task generator that returns scripted tasks, refuses scripted names, and keeps what it was sent."""

    built: list[dict[str, object]] = []

    def __init__(
        self,
        rounds: list[tuple[HarborTask, ...]] | None = None,
        *,
        invalid: Mapping[str, str] | None = None,
        failing: str | None = None,
        failing_results: bool = False,
    ) -> None:
        self.rounds = list(rounds) if rounds is not None else []
        self.invalid = dict(invalid or {})
        self.failing = failing
        self.failing_results = failing_results
        self.requests: list[TaskGenerationRequest] = []
        self.validated: list[str] = []
        self.results: list[tuple[GeneratedTaskResult, ...]] = []
        self.result_generations: list[int] = []

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
    ) -> Self:
        cls.built.append({"config": dict(config), "scenario": scenario, "environ": dict(environ), "state": state})
        return cls()

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        self.requests.append(request)
        if not self.rounds:
            return ()
        return self.rounds.pop(0)

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        self.validated.append(task.name)
        if task.name == self.failing:
            raise RuntimeError("the checks could not run")
        error = self.invalid.get(task.name)
        return TaskValidationResult((error,) if error else ())

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        self.results.append(results)
        self.result_generations.append(generation)
        if self.failing_results:
            raise RuntimeError("the generator lost its state directory")


def generated(round_number: int, *indices: int) -> tuple[HarborTask, ...]:
    """Tasks of one round."""
    return tuple(
        task_for(f"harbor-{round_number:05d}-{index:03d}", f"designer-{index}", 9000 + 10 * round_number + index)
        for index in indices
    )


class InlineGenerations(GenerationRequests):
    """Runs each generation and delivery job the moment control submits it, on this thread, with the stage's runner
    (``runner``, bound once the stage exists), so a test reads the outcome right away. A job that raises ends as
    ``Failed``; after ``close``, or before a runner is bound, it takes no job."""

    def __init__(self) -> None:
        self.runner: GenerationRunner | None = None
        self.submitted: list[GenerationJob | DeliveryJob] = []
        self.outcomes: list[GenerationOutcome | DeliveryOutcome | Failed] = []

    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        self.submitted.append(job)
        if self.runner is None:
            return False
        try:
            self.outcomes.append(asyncio.run(self.runner.run(job)))
        except Exception:
            self.outcomes.append(Failed(job.receipt))
        return True

    def poll(self) -> list[GenerationOutcome | DeliveryOutcome | Failed]:
        outcomes, self.outcomes = self.outcomes, []
        return outcomes

    def close(self) -> None:
        self.runner = None


def generation_runner(pipeline: TrainingPipeline) -> GenerationRunner:
    """A runner with the pipeline's task generator, on the task store that control writes (``task_runner``), as the
    samples service builds it to run the stage's jobs."""
    return pipeline.generated_task_samples().generation_runner(pipeline.scenario, pipeline.task_runner().task_store)


class FailingStoreReads(TaskStoreReads):
    """The reads of ``store``, each of which raises ``TaskStoreError`` while ``failing`` is set, as a data service
    that does not answer does."""

    def __init__(self, store: TaskStoreReads, failing: list[bool]) -> None:
        self.store = store
        self.failing = failing

    def check(self) -> None:
        if self.failing[0]:
            raise TaskStoreError("the data service did not answer")

    def generation(self, generation: int) -> GenerationState | None:
        self.check()
        return self.store.generation(generation)

    def generations(self) -> tuple[GenerationState, ...]:
        self.check()
        return self.store.generations()

    def tasks(self, *, split: SplitName | None = None) -> tuple[StoredTask, ...]:
        self.check()
        return self.store.tasks(split=split)

    def documents(self) -> Mapping[str, str]:
        self.check()
        return self.store.documents()

    def state_document(self, key: str) -> str | None:
        self.check()
        return self.store.state_document(key)

    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        self.check()
        return self.store.state_document_keys(prefix=prefix)


class FailingTaskReads(TaskReads):
    """Opens the reads of ``storage``'s stores as ``FailingStoreReads``: they fail while ``failing[0]`` is True."""

    def __init__(self, storage: TaskReads) -> None:
        self.storage = storage
        self.failing = [True]

    def open(self, name: str) -> TaskStoreReads:
        return FailingStoreReads(self.storage.open(name), self.failing)


class CommittingPipeline(TrainingPipeline):
    """A pipeline whose ``acknowledge`` also commits what the job data consumed, as the trainer's commit of a
    job's submission does: the commit counts the stored samples trained. Each look also makes the samples first,
    as the samples service does before the trainer reads the sample store."""

    def __init__(self, context: PipelineContext, session: ScenarioStore, **stages: Any) -> None:
        super().__init__(context, **stages)
        self.session = session

    def advance(self) -> None:
        self.produce()
        super().advance()

    def acknowledge(self, data_id: str) -> frozenset[str]:
        consumed = self.job_data.acknowledge(data_id)
        commit_number = len(self.session.history()) + 1
        commit = CommitRecord(
            scenario="tasks",
            commit_number=commit_number,
            snapshot=SnapshotRef(f"snapshot:{commit_number}", "base"),
            checkpoint=True,
            algorithm_state={},
            high_water_sequence=commit_number,
            high_water_offset=commit_number,
            consumed_ids=consumed,
            recorded_at=1000.0 + commit_number,
        )
        self.session.append_commit(expected_commit_number=commit_number - 1, commit=commit)
        return consumed


def stage_settings(config: Mapping[str, object]) -> tuple[GeneratedTaskSettings, JobsSettings]:
    """Split one flat config, as a test writes it, into the settings of the two stages."""
    sample_names = {field.name for field in dataclasses.fields(GeneratedTaskSettings)}
    batch_names = {field.name for field in dataclasses.fields(JobsSettings)}
    unknown = sorted(set(config) - sample_names - batch_names)
    if unknown:
        raise ValueError(f"unknown stage settings: {', '.join(unknown)}")
    return (
        GeneratedTaskSettings(**{key: value for key, value in config.items() if key in sample_names}),
        JobsSettings(**{key: value for key, value in config.items() if key in batch_names}),
    )


def job_data_stage(settings: JobsSettings, context: PipelineContext) -> GeneratedTaskJobData:
    return GeneratedTaskJobData(context, buffer_size=settings.buffer_size, job_samples=settings.job_samples)


def scenario_session(tmp_path: Path, scenario: str = "tasks") -> tuple[ScenarioStore, SampleStore]:
    """A scenario session in a SQLite storage under ``tmp_path``, and its sample store in a data store."""
    return open_sample_store(tmp_path / "records", scenario)


def rounds(
    tmp_path: Path,
    task_generator: ScriptedGenerator,
    service: StandInGenerator | None = None,
    *,
    worker: InlineGenerations | None = None,
    task_reads: TaskReads | None = None,
    **config: object,
) -> tuple[TrainingPipeline, StandInGenerator]:
    """A generated-task pipeline; ``worker`` runs the generation and delivery jobs, inline by default."""
    service = service if service is not None else StandInGenerator(tmp_path / "tasks")
    worker = worker if worker is not None else InlineGenerations()
    session, samples = scenario_session(tmp_path)
    trainer_samples = samples.for_trainer("")
    context = PipelineContext(
        "tasks",
        task_reads=session.tasks if task_reads is None else task_reads,
        sample_listing=trainer_samples.store,
        training_mode=str(config.pop("training_mode", "auto")),
    )
    sample_settings, batch_settings = stage_settings(
        {"buffer_size": 2, "rounds": 3, "description": DESCRIPTION, "generation_retry_seconds": 0, **config}
    )
    generation = GeneratedTaskSamples(
        context, sample_settings, task_generator=task_generator, generator_client=service
    )
    built = CommittingPipeline(
        context,
        session,
        samples=generation,
        jobs=job_data_stage(batch_settings, context),
        stores=PipelineStores(session.tasks, trainer_samples),
    )
    built.use_generations(worker)
    worker.runner = generation_runner(built)
    return built, service


def task_stage(pipeline: TrainingPipeline) -> GeneratedTaskStage:
    """The generated-task stage that the local recipe built for this test."""
    stage = pipeline.classic_recipe.stage
    assert isinstance(stage, GeneratedTaskStage)
    return stage


def handed_out_names(p: TrainingPipeline) -> list[str]:
    """The names of the tasks that the next job's data takes: in ``manual``, the oldest training request's."""
    if p.context.training_mode == "auto":
        selected = p.sample_reads.auto_sample_ids()
        entries = [(stored, stored.sample) for stored in p.store.read(selected)] if selected else []
    else:
        request = p.sample_reads.next_request()
        entries = () if request is None else request_entries(p.sample_reads, request)
    return [sample.metadata["task"]["name"] for _, sample in entries]


def job_size(p: TrainingPipeline) -> int:
    """The tasks that one task job takes: the ``job_samples`` of the pipeline's ``GeneratedTaskJobData``."""
    size = p.facts.job_samples
    assert size is not None
    return size


def finished_job(job_id: str, rewards: Mapping[str, Sequence[float]]) -> JobOutcome:
    """The end of the finished task job ``job_id`` whose rollouts of each task earned ``rewards[name]``."""
    rollout_rewards = {name: list(values) for name, values in rewards.items()}
    return JobOutcome(job_id, "tinker", "finished", {"rollout_rewards": rollout_rewards, "rollout_samples": 4})


def submit_job(p: TrainingPipeline) -> list[str]:
    """Take the handed-out task job as the trainer does, commit its submission, and return its task names. The
    submission's commit counts the tasks trained."""
    data = p.build_job_data(job_size(p))
    # A stage that builds job data in batches writes the rows and keeps none, so read back what the job trains.
    samples = data.samples if p.job_data.pending.directory is None else p.job_data.pending.directory.read().samples
    p.acknowledge(data.data_id)
    return [item.metadata["task"]["name"] for item in samples]


def train_job(
    p: TrainingPipeline,
    rewards: Mapping[str, Sequence[float]] | None = None,
    *,
    error: str | None = None,
    job_id: str = "job",
) -> list[str]:
    """Train the handed-out task job as the trainer and the training component do, and return its task names.

    The trainer commits the job's submission (``submit_job``), then the job's end. Each task's rollouts earn
    ``rewards[name]``, 1.0 and 0.0 by default. A job with ``error`` failed and reports no metrics.
    """
    names = submit_job(p)
    if error is None:
        p.job_ended(finished_job(job_id, {name: (rewards or {}).get(name, (1.0, 0.0)) for name in names}))
    else:
        p.job_ended(JobOutcome(job_id, "tinker", "failed", error=error))
    return names

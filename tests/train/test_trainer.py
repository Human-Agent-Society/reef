from __future__ import annotations

from dataclasses import fields

import pytest
from sqlalchemy import select
from tests.support.component_trainers import advance_job
from tests.support.harbor_tasks import task_for
from tests.support.records import memory_records
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import RecordingComponent
from tests.support.samples import open_sample_store

from reef.artifact.components import ComponentSpec, ScenarioComponents
from reef.control.recipe.stages import PipelineSettings
from reef.control.trainers.builder import TrainerSpec, build_trainers
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.trainer_types import PendingTrainingResult
from reef.core.errors import TrainingStartRefusedError
from reef.core.plugins import PluginReference
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import ScenarioRoot
from reef.train.jobs.base import NoJobData
from reef.train.jobs.sft import SFTJobData
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit


@pytest.mark.unit
def test_one_trainer_spec_is_bound_to_the_component_it_trains_or_to_the_records() -> None:
    stages = PipelineSettings(PluginReference(NoSamples), PluginReference(NoJobData))
    spec = TrainerSpec(stages=stages)

    def components(*names: str) -> ScenarioComponents:
        return ScenarioComponents({name: ComponentSpec() for name in names})

    def build(served: ScenarioComponents) -> tuple[ComponentTrainer, ...]:
        return build_trainers(spec, "math", memory_records("math"), components=served, algorithm_states={})

    for served, bound in ((components(), "records"), (components("weights"), "weights")):
        (component_trainer,) = build(served)
        assert component_trainer.component == bound and not component_trainer.trainer.trains
        component_trainer.trainer.close()
    # Of several components, a trainer binds the one that it trains, and a trainer that trains none the records.
    (records,) = build(components("weights", "harness"))
    assert records.component == "records"
    records.trainer.close()
    spec = TrainerSpec(stages=stages, component="harness")
    (harness,) = build(components("weights", "harness"))
    assert harness.component == "harness"
    harness.trainer.close()


def finish(trainer: Trainer) -> None:
    """Commit the end of ``trainer``'s running job, when one runs: its job ended in ``submit``."""
    while trainer.job_running:
        ended = advance_job(trainer.jobs)
        assert ended is not None
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("prepared_state", "prepared_job_id"),
    [({"steps": 2}, "job-1"), ({"steps": 1}, "job-2"), ({"steps": 1}, None)],
)
def test_prepared_snapshot_must_match_its_training_result(
    prepared_state: dict[str, int], prepared_job_id: str | None
) -> None:
    result = TrainingCommit({"steps": 1}, training_job_id="job-1")
    prepared = PreparedCommit(prepared_state, 0, 0, training_job_id=prepared_job_id)
    with pytest.raises(ValueError, match=r"prepared.*match.*result"):
        PendingTrainingResult(data=None, result=result, prepared_commit=prepared)


@pytest.mark.unit
def test_prepared_training_result_requires_a_state_mapping() -> None:
    with pytest.raises(TypeError, match=r"state.*mapping"):
        PendingTrainingResult(
            data=None,
            result=TrainingCommit(None),
            prepared_commit=PreparedCommit({}, 0, 0),
        )


class _RefusingRoots(RecordingComponent):
    """A component that cannot start from any scenario root."""

    def root_start(self, root: ScenarioRoot) -> str:
        raise ValueError("the root holds other weights")


@pytest.mark.unit
def test_a_new_trainer_starts_from_its_root_and_a_refused_root_refuses_the_trainer() -> None:
    """A trainer without committed state starts at the component's start of its scenario's root; it needs the root,
    and a root that the component cannot start from is a ``TrainingStartRefusedError`` that names the root."""
    _, samples = open_sample_store(None, "math")
    trainer = request_trainer("math", RecordingComponent(), samples)
    assert JobLoopState.from_dict(trainer.state).start == "recording:base"
    with pytest.raises(ValueError, match="starts from the scenario's root: give root"):
        Trainer.build(
            "math",
            memory_records("math"),
            pipeline_factory=lambda context, stores: TrainingPipeline(
                context, stores=stores, jobs=SFTJobData(context, None, None)
            ),
            job_loop=JobLoop(RecordingComponent(), scenario="math"),
            training_mode="manual",
        )
    with pytest.raises(
        TrainingStartRefusedError, match=r"from its root snapshot local:.*: the root holds other weights"
    ):
        request_trainer("math", _RefusingRoots(), samples)
    # Committed state wins: the root is not read.
    committed = JobLoopState("committed").to_dict()
    restored = request_trainer("math", _RefusingRoots(), samples, state=committed)
    assert restored.state == committed


@pytest.mark.unit
def test_a_restored_trainer_trains_the_next_request_from_its_committed_state() -> None:
    """The committed state is all that a new trainer needs: it reads no root, and it counts on from the finished
    jobs."""
    session, samples = open_sample_store(None, "math")
    component = RecordingComponent()
    first = request_trainer("math", component, samples)
    queue_trainer_request(first, "t1", request_id="r1")
    first.jobs.settle_commit(first.jobs.prepare_commit(advance_job(first.jobs)))
    finish(first)
    state = first.algorithm_state_dict()
    assert JobLoopState.from_dict(state).finished_jobs == 1

    second = request_trainer("math", component, samples, state=state)
    assert second.state == state
    queue_trainer_request(second, "t2", request_id="r2")
    second.jobs.settle_commit(second.jobs.prepare_commit(advance_job(second.jobs)))
    finish(second)
    assert JobLoopState.from_dict(second.state).finished_jobs == 2
    assert [batch.request_id for batch in component.batches] == ["r1", "r2"]
    assert [sample.trajectory["session_id"] for sample in component.batches[1].samples] == ["t2"]
    session.close()


def test_the_trainer_gives_the_stores_to_its_pipeline_and_only_their_reads_to_the_stages(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    trainer_samples = samples.for_trainer("agent")
    contexts: list[PipelineContext] = []

    def pipeline(context: PipelineContext, stores: PipelineStores) -> TrainingPipeline:
        contexts.append(context)
        return TrainingPipeline(context, stores=stores, jobs=SFTJobData(context, None, None))

    trainer = Trainer.build(
        "math", memory_records("math"), pipeline_factory=pipeline, task_storage=session.tasks, samples=trainer_samples
    )
    [context] = contexts
    assert (context.task_reads, context.sample_listing, context.trainer) == (
        session.tasks,
        trainer_samples.store,
        "agent",
    )
    assert not {"task_storage", "samples"} & {field.name for field in fields(PipelineContext)}
    assert trainer.pipeline.stores == PipelineStores(session.tasks, trainer_samples)
    assert trainer.pipeline.store is trainer_samples


@pytest.mark.unit
def test_a_batched_request_writes_and_records_its_directory_in_the_job_loops_data_store(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    job_store = SQLiteDataStore(
        tmp_path / "jobs",
        samples.data.task_files,
        job_directories=samples.data.job_directories.directories,
    )
    try:
        samples.data.create(
            samples.owner,
            [
                NewItem(
                    "t1",
                    {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]},
                    {"kind": "trajectory", "scenarios": {"math": "train"}},
                )
            ],
        )

        trainer = request_trainer(
            "math", RecordingComponent(), samples, data_store=job_store, task_storage=session.tasks
        )
        assert trainer.pipeline.facts.builds_job_data_in_batches
        request = TrainingRequest.from_json(
            {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {}, "samples": ["t1"]},
            request_id="req-1",
        )
        trainer.pipeline.queue_requests([request])
        trainer.pipeline.build_job_data(None)

        pending = trainer.pipeline.job_data.pending
        assert pending is not None and pending.directory is not None
        assert pending.directory.reader is job_store.job_directories
        with job_store.transaction() as connection:
            job_keys = list(connection.scalars(select(job_store.job_directory_table.c.key)))
        with samples.data.transaction() as connection:
            sample_keys = list(connection.scalars(select(samples.data.job_directory_table.c.key)))
        assert job_keys == [pending.directory.key]
        assert sample_keys == []
    finally:
        job_store.close()


@pytest.mark.unit
def test_a_batched_task_request_copies_task_files_to_a_separate_job_store(tmp_path) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    job_tasks = LocalTaskFileStore(tmp_path / "job-tasks")
    job_store = SQLiteDataStore(tmp_path / "jobs", job_tasks)
    try:
        samples.data.create(
            samples.owner,
            [
                NewItem(
                    "task-a",
                    write_harbor_task(task_for("task-a", "record-1", 9000), tmp_path),
                    {"kind": "task", "scenarios": {"math": "train"}},
                )
            ],
        )

        trainer = request_trainer(
            "math", RecordingComponent(), samples, data_store=job_store, task_storage=session.tasks
        )
        request = TrainingRequest.from_json(
            {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {}, "samples": ["task-a"]},
            request_id="req-task",
        )
        trainer.pipeline.queue_requests([request])
        trainer.pipeline.build_job_data(None)

        pending = trainer.pipeline.job_data.pending
        assert pending is not None and pending.directory is not None
        assert pending.directory.reader is job_store.job_directories
        assert pending.directory.read().sample_count == 1
        with job_store.transaction() as connection:
            job_keys = list(connection.scalars(select(job_store.job_directory_table.c.key)))
        assert job_keys == [pending.directory.key]
    finally:
        job_store.close()
        job_tasks.close()

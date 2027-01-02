from __future__ import annotations

import json
from contextlib import closing
from itertools import permutations
from pathlib import Path

import pytest
from sqlalchemy import select

from reef.artifact.components import ComponentSpec, ScenarioComponents
from reef.control.trainers.builder import TrainerSpec, build_trainers
from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.control.trainers.trainer import Trainer
from reef.control.trainers.trainer_types import PendingTrainingResult
from reef.core.errors import TrainingStartRefusedError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import TrajectorySample
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import ScenarioRoot
from reef.train.types.commits import PreparedCommit
from reef.train.types.results import TrainingCommit
from tests.support.component_trainers import advance_job
from tests.support.harbor_tasks import task_for
from tests.support.records import memory_records
from tests.support.request_training import queue_trainer_request, request_trainer
from tests.support.runtime_stubs import STUB_ROOT, RecordingComponent
from tests.support.samples import open_sample_store


@pytest.mark.property
def test_single_trainer_binding_is_independent_of_component_order() -> None:
    names = ("weights", "harness", "tools")
    for count in range(len(names) + 1):
        for order in permutations(names, count):
            served = ScenarioComponents({name: ComponentSpec() for name in order})
            for trained in (None, *names):
                (bound,) = build_trainers(
                    TrainerSpec(component=trained),
                    "math",
                    memory_records("math"),
                    components=served,
                    algorithm_states={},
                )
                with closing(bound.trainer):
                    expected = trained if trained in order else order[0] if len(order) == 1 else "records"
                    assert bound.component == expected and not bound.trainer.trains


def finish(trainer: Trainer) -> None:
    """Commit the end of ``trainer``'s running job, when one runs: its job ended in ``submit``."""
    while trainer.job_running:
        ended = advance_job(trainer.jobs)
        assert ended is not None
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(ended))


@pytest.mark.property
def test_pending_result_requires_matching_snapshot_state_and_job() -> None:
    result = TrainingCommit({"steps": 1}, training_job_id="job-1")
    for steps in (0, 1, 2):
        for job_id in (None, "job-1", "job-2"):
            prepared = PreparedCommit({"steps": steps}, training_job_id=job_id)
            if steps == 1 and job_id == "job-1":
                PendingTrainingResult(result, prepared_commit=prepared)
            else:
                with pytest.raises(ValueError, match=r"prepared.*match.*result"):
                    PendingTrainingResult(result, prepared_commit=prepared)
    with pytest.raises(TypeError, match=r"state.*mapping"):
        PendingTrainingResult(TrainingCommit(None), prepared_commit=PreparedCommit({}))


class _RefusingRoots(RecordingComponent):
    """A component that cannot start from any scenario root."""

    def root_start(self, root: ScenarioRoot) -> str:
        raise ValueError("the root holds other weights")


@pytest.mark.integration
def test_trainer_restarts_from_its_last_commit_even_if_the_root_becomes_unreadable() -> None:
    session, samples = open_sample_store(None, "math")
    with pytest.raises(ValueError, match="starts from the scenario's root: give root"):
        Trainer.build(
            "math",
            memory_records("math"),
            job_loop=JobLoop(RecordingComponent(), scenario="math"),
        )
    with pytest.raises(
        TrainingStartRefusedError, match=r"from its root snapshot local:.*: the root holds other weights"
    ):
        request_trainer("math", _RefusingRoots(), samples)

    component = RecordingComponent()
    with closing(session):
        with closing(request_trainer("math", component, samples)) as first:
            assert JobLoopState.from_dict(first.state).start == "recording:base"
            queue_trainer_request(first, "t1", request_id="r1")
            first.jobs.settle_commit(first.jobs.prepare_commit(advance_job(first.jobs)))
            finish(first)
            state = json.loads(json.dumps(first.algorithm_state_dict()))
            assert JobLoopState.from_dict(state).finished_jobs == 1
        fresh = _RefusingRoots()
        with closing(request_trainer("math", fresh, samples, state=state)) as second:
            assert second.state == state
            queue_trainer_request(second, "t2", request_id="r2")
            second.jobs.settle_commit(second.jobs.prepare_commit(advance_job(second.jobs)))
            finish(second)
            assert JobLoopState.from_dict(second.state).finished_jobs == 2
            assert [batch.request_id for batch in component.batches + fresh.batches] == ["r1", "r2"]
            (trained,) = fresh.batches[0].samples
            assert isinstance(trained, TrajectorySample) and trained.trajectory["session_id"] == "t2"
            assert fresh.submitted[0].previous_job_id == component.submitted[0].job_id


def test_a_trainer_that_trains_needs_the_samples_and_a_lone_job_loop_gets_them_in_memory() -> None:
    with pytest.raises(ValueError, match="needs the scenario's samples"):
        Trainer(
            scenario="math",
            records=memory_records("math"),
            state={},
            job_loop=JobLoop(RecordingComponent(), scenario="s"),
        )
    trainer = Trainer.build(
        "math", memory_records("math"), job_loop=JobLoop(RecordingComponent(), scenario="math"), root=STUB_ROOT
    )
    assert trainer.samples is not None and trainer.samples.data is trainer.memory_store
    trainer.close()
    # A trainer without a job loop holds no request.
    idle = Trainer.build("math", memory_records("math"))
    request = TrainingRequest.from_json({"text": "t", "session": "", "artifact_id": ""}, request_id="r1")
    idle.queue_requests([request], {"r1": "failed"})
    assert (idle.samples, idle.job_data, idle.request_failure("r1"), idle.job_data_ready()) == (
        None,
        None,
        None,
        False,
    )
    with pytest.raises(ValueError, match="trains nothing"):
        idle.check_request(request)
    idle.close()


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["trajectory", "task"])
def test_job_store_owns_the_materialized_rows_across_retries(tmp_path, kind) -> None:
    session, samples = open_sample_store(tmp_path / "records", "math")
    content: Path | dict
    assert isinstance(samples.data, SQLiteDataStore)
    if kind == "task":
        files = LocalTaskFileStore(tmp_path / "job-tasks")
        store = SQLiteDataStore(tmp_path / "jobs", files)
        content = write_harbor_task(task_for("sample", "record-1", 9000), tmp_path)
    else:
        store = SQLiteDataStore(
            tmp_path / "jobs", samples.data.task_files, job_directories=samples.data.job_directories.directories
        )
        content = {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]}
    try:
        samples.data.create(
            samples.owner, [NewItem("sample", content, {"kind": kind, "scenarios": {"math": "train"}})]
        )
        with closing(request_trainer("math", RecordingComponent(), samples, data_store=store)) as trainer:
            request = TrainingRequest("train", "s-1", "r-1", id="req", samples=("sample",))
            trainer.queue_requests([request])
            assert trainer.job_data is not None
            written = trainer.job_data.write(request)
            assert trainer.job_data.write(request) is written
            assert written.directory.reader is store.job_directories
            assert written.directory.kind == kind and written.directory.read().sample_count == 1
            with store.database.transaction() as connection:
                assert list(connection.scalars(select(store.database.job_directory_table.c.key))) == [
                    written.directory.directory_key
                ]
            with samples.data.database.transaction() as connection:
                assert list(connection.scalars(select(samples.data.database.job_directory_table.c.key))) == []
            trainer.jobs.settle_commit(trainer.jobs.prepare_commit(advance_job(trainer.jobs)))
            finish(trainer)
            assert JobLoopState.from_dict(trainer.state).finished_jobs == 1
    finally:
        store.close()
        if kind == "task":
            files.close()
        session.close()

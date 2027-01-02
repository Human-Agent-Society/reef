"""A job keeps the parameters that its component resolved when it accepted the job (RFC #1726)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import replace
from itertools import pairwise, product
from typing import Any
from unittest.mock import Mock

import pytest

from reef.core.work.queue import NewWork
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE, job_kind
from reef.protocol.training.job_data import JobData
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import JobCheckPendingError, JobParameterResolver
from reef.train.service.job_queue import JobQueueComponent
from reef.train.service.worker import TrainingCheckWorker
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.runtime_stubs import StubTrainingComponent

NAMED = {"preset": "stable", "lr": 1}


class PresetComponent(StubTrainingComponent, JobParameterResolver):
    """Resolves the preset ``stable`` to ``revision``, which a test moves, and keeps each revision that it checked."""

    def __init__(self) -> None:
        super().__init__(name="presets")
        self.revision = 0
        self.checked: list[Any] = []
        self.answer: Any = None

    def resolved_parameters(self, job: TrainingJob) -> Mapping[str, Any]:
        if self.answer is not None:
            return self.answer
        kept = {key: value for key, value in job.parameters.items() if key != "preset"}
        return kept if job.parameters.get("preset") is None else {**kept, "revision": self.revision}

    def check_job(self, job: TrainingJob) -> None:
        assert "preset" not in job.parameters, "the check reads the resolved parameters"
        if job.parameters.get("revision") == "withdrawn":
            raise ValueError("this service cannot run the revision")
        self.checked.append(job.parameters.get("revision"))


@pytest.fixture
def data_store(tmp_path) -> Iterator[SQLiteDataStore]:
    with closing(SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))) as store:
        yield store


@pytest.fixture(scope="module")
def named_job() -> TrainingJob:
    data = job_data_ref(JobData("training-data"))
    return TrainingJob("j1", "presets", "presets:base", data, NAMED, scenario="s")


def check_worker(component: StubTrainingComponent, queue: WorkQueue, store: SQLiteDataStore) -> TrainingCheckWorker:
    return TrainingCheckWorker(component, queue, store, None, worker_id="checks-1")


def queued_parameters(queue: WorkQueue, job_id: str = "j1") -> Mapping[str, Any] | None:
    item = queue.read(JOBS_QUEUE, job_id)
    return None if item is None else JOB_KIND_CONTRACT.payload_of(item).parameters


def admit(component: StubTrainingComponent, job: TrainingJob, store: SQLiteDataStore) -> Mapping[str, Any] | None:
    """Submit ``job``, answer its check and submit it again; the parameters that the queue then holds."""
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        view = JobQueueComponent(component.facts, queue)
        with pytest.raises(JobCheckPendingError):
            view.submit(job)
        assert check_worker(component, queue, store).run_once()
        view.submit(job)
        return queued_parameters(queue)


@pytest.mark.integration
def test_every_schedule_queues_the_revision_of_the_check_that_accepted_the_job(data_store, named_job):
    """Every order of six steps after the first submission: the preset moves, the training service answers, control
    submits, or control stops between the answer that it read and the job that it queues."""
    queued_schedules = lost_then_queued = 0
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        append = queue.append

        def lose_the_job(work: NewWork) -> Any:
            if work.queue == JOBS_QUEUE:
                raise ConnectionError("control stopped")
            return append(work)

        for number, schedule in enumerate(product(("move", "answer", "submit", "lose"), repeat=6)):
            if any(step == following != "lose" for step, following in pairwise(schedule)):
                continue  # The second of two equal steps changes nothing.
            job = replace(named_job, job_id=f"job-{number}")
            component = PresetComponent()
            worker = check_worker(component, queue, data_store)
            expected, lost = None, False
            for step in ("submit", *schedule):
                # Each submission is of a new process: the view keeps no state.
                view = JobQueueComponent(component.facts, queue)
                if step == "move":
                    component.revision += 1
                elif step == "answer":
                    worker.run_once()
                else:
                    queue.append = append if step == "submit" else lose_the_job
                    try:
                        view.submit(job)
                    except ConnectionError:
                        lost = True
                    except JobCheckPendingError:
                        pass
                    queue.append = append
                found = queued_parameters(queue, job.job_id)
                if expected is None and found is not None:
                    expected = {"lr": 1, "revision": component.checked[-1]}
                    lost_then_queued += lost
                    queued_schedules += 1
                assert found == expected, schedule
            # Leave no check of this job for the worker of the next schedule.
            while worker.run_once():
                pass
    assert queued_schedules and lost_then_queued, "the schedules reach both outcomes"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ({"revision": "withdrawn"}, r"^this service cannot run the revision$"),
        ({"revision": float("nan")}, r"resolved the parameters of job j1 to no JSON object"),
        ({"revision": (1, 2)}, r"resolved the parameters of job j1 to no JSON object"),
        (["revision"], r"resolved the parameters of job j1 to no JSON object"),
    ],
)
def test_parameters_that_cannot_train_refuse_the_job(data_store, named_job, answer, error):
    component = PresetComponent()
    component.answer = answer
    with pytest.raises(ValueError, match=error):
        admit(component, named_job, data_store)
    assert component.checked == []


@pytest.mark.integration
def test_an_empty_answer_is_an_answer_and_no_resolver_keeps_the_parameters(data_store, named_job):
    component = PresetComponent()
    component.answer = {}
    assert admit(component, named_job, data_store) == {}
    assert admit(StubTrainingComponent(name="presets"), named_job, data_store) == NAMED


@pytest.mark.integration
def test_a_job_that_was_queued_with_a_name_keeps_it(named_job):
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        payload = named_job.job_payload(None, ()).to_json()
        queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("presets"), payload))
        view = JobQueueComponent(PresetComponent().facts, queue)
        view.require_checked = Mock(side_effect=AssertionError("the job is in the queue"))
        view.submit(named_job)
        assert queued_parameters(queue) == NAMED

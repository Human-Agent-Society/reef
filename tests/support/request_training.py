"""Training on requests alone, for tests: the one path by which a scenario without a recipe trains.

A test gives the scenario uploaded trajectories in a trajectory set, and files a training request that names the
set, as ``POST /reef/train`` does (RFC #2370). ``train_on_request`` does both and waits for the end of the job.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from tests.support.polling import wait_until
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT

from reef.control import ingest
from reef.control.dispatcher import Dispatcher
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoop
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.trainer import Trainer
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.training_request import TrainingRequest
from reef.storage.data.items import NewItem
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskStorage
from reef.storage.data.training_job import TrainingJob
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import SampleStore
from reef.train.component import ScenarioRoot, TrainingComponent
from reef.train.jobs.base import Jobs
from reef.train.jobs.sft import SFTJobData


def atif(text: str) -> dict[str, Any]:
    """The ATIF document of one user message ``text``, whose ``session_id`` is ``text``."""
    return {
        "schema_version": "ATIF-v1.4",
        "session_id": text,
        "agent": {"name": "fixture", "version": "1"},
        "steps": [{"step_id": 1, "source": "user", "message": text}],
    }


def scenario_samples(dispatcher: Dispatcher, scenario: str) -> SampleStore:
    """The samples of ``scenario``, which is created or loaded on first use."""
    samples = dispatcher.storage.sample_store(scenario, dispatcher.lifecycle.registry.get_or_create(scenario).store)
    assert samples is not None, "the deployment has no data store"
    return samples


def add_trajectories(samples: SampleStore, scenario: str, *item_ids: str, trajectory_sets: Iterable[str] = ()) -> None:
    """Store a trajectory item for each of ``item_ids`` that ``scenario`` uses, each in ``trajectory_sets``."""
    metadata = {"kind": "trajectory", "scenarios": {scenario: "train"}, "trajectory_sets": list(trajectory_sets)}
    samples.data.create(samples.owner, [NewItem(item_id, atif(item_id), metadata) for item_id in item_ids])


def request_body(trajectory_set: str, **fields: Any) -> dict[str, Any]:
    """The body of a training request on ``trajectory_set``, with ``fields`` such as ``parameters`` over it."""
    return {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": trajectory_set}], **fields}


def file_request(
    dispatcher: Dispatcher, scenario: str, *item_ids: str, request_id: str | None = None, **fields: Any
) -> str:
    """Upload ``item_ids``, by default one new trajectory, into a new trajectory set and file a training request of
    ``scenario`` on it, which wakes the scenario's worker. Return the request's ID. ``fields`` are more fields of the
    request (``request_body``)."""
    request_id = request_id or uuid.uuid4().hex
    samples = scenario_samples(dispatcher, scenario)
    add_trajectories(samples, scenario, *(item_ids or (f"trajectory-{request_id}",)), trajectory_sets=[request_id])
    return dispatcher.records.accept_request(scenario, request_body(request_id, **fields), request_id=request_id).id


def queue_request(scenario: Scenario, *item_ids: str, request_id: str | None = None, **fields: Any) -> str:
    """``file_request`` for an open ``scenario`` without a dispatcher: no worker wakes, so the test makes the commits
    of the job (``Scenario.next_commit``)."""
    request_id = request_id or uuid.uuid4().hex
    samples = scenario.trainer.pipeline.store.store
    add_trajectories(
        samples, scenario.name, *(item_ids or (f"trajectory-{request_id}",)), trajectory_sets=[request_id]
    )
    return ingest.file_request(scenario, request_id, request_body(request_id, **fields), samples).id


def give_requests(training_requests: ScenarioTrainingRequests, trainer: Trainer) -> None:
    """Give ``trainer`` the queued requests that it did not consume, and finish the items of those that it consumed,
    as ``Scenario.refresh_requests`` does for the trainers of a scenario."""
    queued = training_requests.queued()
    consumed = trainer.consumed_among(request.id for request in queued)
    training_requests.settle(consumed)
    pending = tuple(request for request in queued if request.id not in consumed)
    trainer.queue_requests(pending, training_requests.failures())


def scenario_status(dispatcher: Dispatcher, scenario: str) -> Mapping[str, Any]:
    """The status of ``scenario`` as ``GET /reef/status`` gives it; the scenario is loaded on first use."""
    dispatcher.lifecycle.registry.get_or_create(scenario)
    return dispatcher.training_status.build()["scenarios"][scenario]


def finished_jobs(dispatcher: Dispatcher, scenario: str) -> int:
    """The number of training jobs that ``scenario`` finished."""
    return scenario_status(dispatcher, scenario)["finished_jobs"]


def train_on_request(dispatcher: Dispatcher, scenario: str, *item_ids: str, **fields: Any) -> str:
    """File a training request (``file_request``) and wait until its job ends. Return the request's ID.

    A job commits its submission, each checkpoint and its end.
    """
    finished = finished_jobs(dispatcher, scenario)
    request_id = file_request(dispatcher, scenario, *item_ids, **fields)
    # Each check builds the whole status, so a shorter interval mostly takes processor time from the job.
    wait_until(
        lambda: finished_jobs(dispatcher, scenario) > finished,
        interval_seconds=0.02,
        message=f"scenario {scenario!r} did not finish the job of request {request_id!r}",
    )
    return request_id


def trained_sessions(job: TrainingJob) -> list[str]:
    """The ``session_id`` of each trajectory of ``job``'s data, in order: the item IDs of ``add_trajectories``."""
    return [sample.trajectory["session_id"] for sample in job.data.read().samples]


def request_trainer(
    scenario: str,
    component: TrainingComponent,
    samples: SampleStore,
    *,
    records: RecordStore | None = None,
    state: Mapping[str, Any] | None = None,
    root: ScenarioRoot | None = None,
    task_storage: TaskStorage | None = None,
    data_store: DataStore | None = None,
    jobs: type[Jobs] = SFTJobData,
) -> Trainer:
    """The trainer of a scenario without a recipe, as the scenario factory builds it: ``manual``, with jobs of the
    samples that each request names (``queue_trainer_request``). ``component`` runs its jobs on the trainer's own
    thread. ``state`` is the state of an earlier trainer's last commit; a trainer without one starts from ``root``,
    or from ``STUB_ROOT``."""
    return Trainer.build(
        scenario,
        memory_records(scenario) if records is None else records,
        pipeline_factory=lambda context, stores: TrainingPipeline(
            context, stores=stores, jobs=jobs(context, None, None)
        ),
        job_loop=JobLoop(component, scenario=scenario, data_store=data_store),
        algorithm_state=state,
        root=STUB_ROOT if root is None and state is None else root,
        training_mode="manual",
        samples=samples.for_trainer(""),
        task_storage=task_storage,
    )


def queue_trainer_request(trainer: Trainer, *item_ids: str, request_id: str = "r1", **fields: Any) -> None:
    """Upload ``item_ids`` to the scenario of ``trainer`` and give the trainer a request that names them, as control
    gives it the queued requests."""
    samples = trainer.pipeline.store.store
    add_trajectories(samples, trainer.scenario, *item_ids)
    body = {"text": "train", "session": "", "artifact_id": "", "samples": list(item_ids), **fields}
    trainer.queue_requests([TrainingRequest.from_json(body, request_id=request_id)], {})

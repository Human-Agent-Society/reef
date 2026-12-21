"""Build training manager views and apply training actions."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from reef.control.artifacts import ArtifactOperations
from reef.control.dispatcher_records import DispatcherRecords
from reef.control.scenario.registry import InstanceState
from reef.control.workers.training_manager import ManagedTraining
from reef.core.work.jobs import JobRequestSummary
from reef.train.manager import (
    MANAGER_REQUEST_PREFIX,
    MANAGER_SESSION,
    Cancel,
    ManagedJob,
    ManagerAction,
    ManagerView,
    Train,
    TrainFrom,
)
from reef.train.service.job_queue import cancel_scenario_job, unended_jobs

logger = logging.getLogger(__name__)


def managed_request(request: JobRequestSummary | None) -> bool:
    """Whether ``request``, the request of a job or None, is one that a training manager filed."""
    return request is not None and request.id.startswith(MANAGER_REQUEST_PREFIX)


class DispatcherManager(ManagedTraining):
    """Build views of loaded jobs and apply manager actions within one deployment.

    Dispatcher constructs this service for TrainingManagerWorker. The worker reads manager views
    and applies the resulting actions. The records field is a DispatcherRecords and artifacts is
    an ArtifactOperations. Both must use the same ScenarioWork instance, stored as work.
    Thus ``work is records.work is artifacts.work``.
    """

    def __init__(self, records: DispatcherRecords, artifacts: ArtifactOperations) -> None:
        if records.work is not artifacts.work:
            raise ValueError("manager actions must use the same scenario work queue and registry")
        self.records = records
        self.artifacts = artifacts
        self.work = records.work

    def manager_views(self) -> tuple[ManagerView, ...]:
        """One view for each trainer that trains, of each loaded scenario in ``auto`` mode (``ManagedTraining``)."""
        views: list[ManagerView] = []
        for loaded in self.work.access.registry.loaded_scenarios():
            with self.work.access.registry.lock_instance(loaded) as state:
                if state is not InstanceState.CURRENT or loaded.training_mode != "auto":
                    continue
                queued = () if loaded.training_requests is None else loaded.training_requests.queued()
                jobs = tuple(
                    ManagedJob(
                        item.id,
                        "queued" if item.state == "queued" else "running",
                        payload.train_from_artifact_id,
                        managed_request(payload.request),
                    )
                    for item, payload in unended_jobs(self.work.queue, loaded.name)
                )
                artifacts, starts = loaded.artifact_catalog.artifacts(), loaded.artifact_status()
                for component_trainer in loaded.trainers:
                    trainer, component = component_trainer.trainer, component_trainer.component
                    if not trainer.trains or trainer.job_samples is None:
                        continue
                    listing = loaded.trainer_for(component).next_job_listing()
                    views.append(
                        ManagerView(
                            scenario=loaded.name,
                            component=component,
                            training_start=starts[component]["training_start"],
                            selection_serves=loaded.selection_serves(),
                            untrained_samples=tuple(sample["sample_id"] for sample in listing["samples"]),
                            job_samples=trainer.job_samples,
                            waiting_requests=len(queued) - len(trainer.consumed_among(r.id for r in queued)),
                            jobs=jobs,
                            artifacts=tuple(row for row in artifacts if row["component"] == component),
                        )
                    )
        return tuple(views)

    def run_manager_action(self, view: ManagerView, action: ManagerAction, *, job_limit: int) -> None:
        """Run ``action`` for the trainer of ``view`` (``ManagedTraining``): a ``Train`` action files a request with
        an ID that starts with ``MANAGER_REQUEST_PREFIX``, a ``TrainFrom`` action sets the training start, and a ``Cancel`` action
        cancels the job."""
        if isinstance(action, TrainFrom):
            self.artifacts.train_from(view.scenario, action.artifact_id, view.component)
        elif isinstance(action, Cancel):
            cancel_scenario_job(self.work.queue, view.scenario, action.job_id)
        else:
            self.file_manager_request(view, action, job_limit)

    def file_manager_request(self, view: ManagerView, action: Train, job_limit: int) -> None:
        """File the request of ``action``, unless the scenario has ``job_limit`` manager requests whose jobs wait or
        run, or that wait for a job. The count is read now, since ``view`` can be old."""
        with self.work.access.locked(view.scenario) as current:
            queued = () if current.training_requests is None else current.training_requests.queued()
            waiting = sum(request.id.startswith(MANAGER_REQUEST_PREFIX) for request in queued)
        running = sum(
            managed_request(payload.request) for item, payload in unended_jobs(self.work.queue, view.scenario)
        )
        if waiting + running >= job_limit:
            logger.info(
                "scenario %r: the training manager's request is dropped: %d of its jobs wait or run",
                view.scenario,
                waiting + running,
            )
            return
        payload: dict[str, Any] = {
            "text": action.reason,
            "session": MANAGER_SESSION,
            "artifact_id": view.training_start or "",
            "sets": [source.selector() for source in action.sets],
        }
        if action.parameters:
            payload["parameters"] = dict(action.parameters)
        if action.train_from is not None:
            payload["train_from"] = action.train_from
        self.records.accept_request(view.scenario, payload, request_id=f"{MANAGER_REQUEST_PREFIX}{uuid.uuid4().hex}")

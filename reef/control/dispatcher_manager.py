"""Training manager actions and artifact import/sync mixin for ``Dispatcher``."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.sources import SourceFiles
from reef.control.scenario.committer_artifacts import ComponentArtifact
from reef.control.scenario.factory import ModelStart
from reef.control.scenario.registry import InstanceState, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ScenarioNotFoundError
from reef.core.snapshot import ItemIdentity
from reef.core.work.jobs import JobRequestSummary
from reef.core.work.queue import WorkItem
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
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


class _DispatcherManagerBase:
    """Dispatcher attributes and lifecycle hooks required by ``DispatcherManagerMixin``."""

    registry: ScenarioRegistry
    queue: WorkQueue
    data_store: DataStore | None

    def get_or_create_scenario(
        self, scenario: str, start: ModelStart | None = None, *, allow_implicit_creation: bool | None = None
    ) -> Scenario | None:
        raise NotImplementedError

    def locked_scenario(
        self, scenario: str, *, wait_for_newest_commit: bool = True
    ) -> AbstractContextManager[Scenario]:
        raise NotImplementedError

    def scenario_committed(self, current: Scenario) -> None:
        raise NotImplementedError

    def accept_request(
        self,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> WorkItem:
        raise NotImplementedError

    def train_from(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        raise NotImplementedError

    def request_artifact_copy(self, scenario: str, *, artifact_ids: Sequence[str] | None = None) -> None:
        raise NotImplementedError


class DispatcherManagerMixin(_DispatcherManagerBase):
    """Training manager views/actions, artifact import/sync, and copy requests."""

    def manager_views(self) -> tuple[ManagerView, ...]:
        """One view for each trainer that trains, of each loaded scenario in ``auto`` mode (``ManagedTraining``)."""
        views: list[ManagerView] = []
        for loaded in self.registry.loaded_scenarios():
            with self.registry.lock_instance(loaded) as state:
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
                    for item, payload in unended_jobs(self.queue, loaded.name)
                )
                artifacts, starts = loaded.artifacts(), loaded.artifact_status()
                for component_trainer in loaded.trainers:
                    trainer, component = component_trainer.trainer, component_trainer.component
                    if not trainer.trains or trainer.job_samples is None:
                        continue
                    listing = loaded.next_job_listing(component)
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
            self.train_from(view.scenario, action.artifact_id, view.component)
        elif isinstance(action, Cancel):
            cancel_scenario_job(self.queue, view.scenario, action.job_id)
        else:
            self.file_manager_request(view, action, job_limit)

    def file_manager_request(self, view: ManagerView, action: Train, job_limit: int) -> None:
        """File the request of ``action``, unless the scenario has ``job_limit`` manager requests whose jobs wait or
        run, or that wait for a job. The count is read now, since ``view`` can be old."""
        with self.locked_scenario(view.scenario) as current:
            queued = () if current.training_requests is None else current.training_requests.queued()
            waiting = sum(request.id.startswith(MANAGER_REQUEST_PREFIX) for request in queued)
        running = sum(managed_request(payload.request) for item, payload in unended_jobs(self.queue, view.scenario))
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
        self.accept_request(view.scenario, payload, request_id=f"{MANAGER_REQUEST_PREFIX}{uuid.uuid4().hex}")

    def import_target(self, scenario: str, component: str | None) -> str:
        """The component of ``scenario`` an import into ``component`` lands in; raise as ``import_artifact`` does.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, and ``ValueError`` for an unknown component or one
        that takes no import. An unknown scenario is refused before its lock is made, so a request for any name adds
        none.
        """
        if not self.registry.has(scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        with self.registry.lock_for(scenario):
            return self.registry.require(scenario).import_target(component)

    def import_artifact(
        self,
        scenario: str,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files`` as an artifact of ``component`` in ``scenario``, stored in the empty ``directory``.

        Nothing serves or trains it yet; see :meth:`ScenarioCommitter.import_artifact`.
        """
        with self.registry.lock_for(scenario):
            imported = self.registry.require(scenario).import_artifact(
                files, component, source=source, directory=directory, item=item
            )
        self.request_artifact_copy(scenario, artifact_ids=(imported.artifact_id,))
        return imported

    def sync_artifact(
        self,
        scenario: str,
        artifact: Artifact,
        *,
        component: str,
        expected_selection: ArtifactSelection,
        metrics: Mapping[str, Any],
    ) -> ComponentArtifact:
        """Make a person's merged ``component`` tree ``scenario``'s active selection and training start, under the
        scenario's lock, and write what the scenario serves now; see :meth:`ScenarioCommitter.sync_artifact`."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            published = current.sync_artifact(
                artifact, component=component, expected_selection=expected_selection, metrics=metrics
            )
            self.scenario_committed(current)
            return published

    def current_artifact(self, scenario: str) -> Artifact:
        current = self.get_or_create_scenario(scenario)
        if current is None:
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        return Artifact(current.repository.require_current_artifact(), current.repository)

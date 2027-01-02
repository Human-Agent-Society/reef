"""Shared components and helpers for the ``test_job_queue*`` test modules."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from reef.artifact.artifact import Artifact
from reef.artifact.backend import ArtifactBackend
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.scenario.live_objects import DeploymentChecks
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.work.jobs import (
    JobPayload,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.training import (
    JOBS_QUEUE,
    job_kind,
)
from reef.protocol.training.job_data import JobData
from reef.protocol.training.modalities import TEXT_ONLY
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import (
    JobCheckPendingError,
    JobDraft,
    ScenarioRoot,
)
from reef.train.local_jobs import LocalJobComponent
from reef.train.service.job_queue import (
    JobQueueComponent,
)
from reef.train.service.worker import TrainingJobWorker
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_for_value
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

WAIT_SECONDS = 60.0


#: The checks of a recipe that declares no component: they admit every checkpoint.
ACCEPT_ALL = DeploymentChecks(ScenarioComponents())


class StepComponent(LocalJobComponent):
    """Saves two checkpoints per job; a job with ``{"fail": true}`` raises and reports what it reached, and
    ``{"invalid": true}`` is refused."""

    def __init__(self, jobs_root: Path, *, facts: LocalFacts | None = None) -> None:
        super().__init__(facts or StepFacts(), jobs_root)
        self.closed_count = 0
        self.checked: list[str] = []
        #: What ``job_progress`` reports for each job.
        self.progress: dict[str, Mapping[str, Any]] = {}
        self.archived: list[str] = []
        self.start_jobs()

    def root_start(self, root: ScenarioRoot) -> str:
        return "steps:base"

    def import_start(self, artifact_dir: Path) -> str:
        return str(artifact_dir)

    def check_draft(self, draft: JobDraft) -> frozenset[str]:
        if draft.parameters.get("invalid"):
            raise ValueError("this component cannot train the draft")
        return TEXT_ONLY

    def check_job(self, job: TrainingJob) -> None:
        self.checked.append(job.job_id)
        if job.parameters.get("invalid"):
            raise ValueError("this component cannot train the job")
        if job.parameters.get("unreachable"):
            raise ConnectionError("the artifact store did not answer")

    def check_remote_artifact(self, names: Mapping[str, Any]) -> None:
        if names != {"path": "known"}:
            raise ValueError(f"the service holds no {names['path']}")

    def changed_parts(self, start: str, checkpoint: SavedCheckpoint) -> frozenset[str]:
        return frozenset({f"step-{checkpoint.step}"})

    def status(self, job_id: str) -> JobStatus:
        status = super().status(job_id)
        if status.state != "failed" or status.error == "cancelled":
            return status
        return JobStatus(job_id, "failed", status.checkpoints, metrics={"reached": "start"}, error=status.error)

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        if job.parameters.get("fail"):
            raise RuntimeError("boom")
        for step in range(len(self.saved(directory)) + 1, 3):
            path = directory / f"step-{step}"
            path.mkdir(exist_ok=True)
            (path / "weights.txt").write_text(f"step {step}")
            self.save_checkpoint(directory, SavedCheckpoint(step, str(path), str(path), {"loss": 1.0 / step}))
        return {"steps": 2}

    def job_progress(self, job_id: str) -> Mapping[str, Any] | None:
        return self.progress.get(job_id)

    def job_records(self, job_id: str) -> Path | None:
        records = self.job_directory(job_id) / "step-1"
        return records if records.is_dir() else None

    def job_resources(self, job_id: str) -> object:
        # Every job retains resources, so a test sees each release.
        return job_id

    def archive_scenario(self, scenario: str) -> None:
        self.archived.append(scenario)

    def close_resources(self) -> None:
        super().close_resources()
        self.closed_count += 1


def job(job_id: str, **parameters: Any) -> TrainingJob:
    data = JobData(job_id, (policy_trajectory(f"s-{job_id}", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1"),))
    return TrainingJob(job_id, "steps", "steps:base", job_data_ref(data), parameters, scenario="s")


class StepFacts(LocalFacts):
    """The facts of ``StepComponent``; ``check_import_start`` refuses a directory named ``refused``."""

    name = "steps"

    def check_import_start(self, artifact_dir: Path) -> None:
        if artifact_dir.name == "refused":
            raise ValueError("the steps component cannot start from this snapshot")


def submit(view: JobQueueComponent, submitted: TrainingJob) -> None:
    """Submit ``submitted`` as a trainer does: again while the training service has not answered its check."""
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        try:
            view.submit(submitted)
            return
        except JobCheckPendingError:
            assert time.monotonic() < deadline, "the training service never answered the job check"
            time.sleep(0.02)


def wait_for(status: Callable[[], JobStatus], state: str) -> JobStatus:
    def matching() -> JobStatus | None:
        current = status()
        return current if current.state == state else None

    return wait_for_value(
        matching,
        timeout_seconds=WAIT_SECONDS,
        interval_seconds=0.02,
        message=f"the job never reached {state}",
    )


def registered_backends(directory: Path) -> ArtifactBackend:
    """In-memory artifact stores under ``directory`` in which the jobs' scenario ``s`` exists: the training worker
    runs no job of a scenario that has no registration."""
    backends = InMemoryRepositoryBackend.factory(directory=directory)
    root = directory.with_name(f"{directory.name}-root")
    root.mkdir()
    backends("s").register(Artifact.local(root), metadata={})
    return backends


class RefuseSecondStep(ComponentChecks):
    """Refuse a checkpoint whose weights say ``step 2``; it reads the checkpoint's files. ``seen`` lists the
    scenario and component of each check."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str | None]] = []

    def validate(self, scenario: str, component: str | None, directory: Path) -> None:
        self.seen.append((scenario, component))
        if (directory / "weights.txt").read_text() == "step 2":
            raise ValueError("the weights of step 2 are refused")


class HeldSteps(StepComponent):
    """Saves the two checkpoints of ``StepComponent`` and keeps the job running until ``release`` is set."""

    def __init__(self, jobs_root: Path) -> None:
        super().__init__(jobs_root)
        self.release = threading.Event()

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        result = super().run(job, directory)
        self.release.wait(WAIT_SECONDS)
        return result


def noted_row_locks(monkeypatch: pytest.MonkeyPatch, queue: Any) -> list[str]:
    """The IDs of the items that ``queue.locked_item`` holds locked at each moment."""
    locked_item = queue.locked_item
    locked: list[str] = []

    @contextmanager
    def noted_lock(queue_name: str, item_id: str) -> Iterator[WorkItem | None]:
        with locked_item(queue_name, item_id) as current:
            locked.append(item_id)
            yield current
        locked.remove(item_id)

    monkeypatch.setattr(queue, "locked_item", noted_lock)
    return locked


@contextmanager
def isolated_worker(component_type=StepComponent, *, checks=ACCEPT_ALL):
    """A fresh queue, local component and artifact store for each worker history."""
    with (
        TemporaryDirectory() as root,
        closing(memory_coordination(lease_seconds=30)) as coordination,
        closing(LocalTaskFileStore(Path(root) / "tasks")) as files,
        closing(SQLiteDataStore(None, files)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        queue = coordination.work_queue
        component = component_type(Path(root) / "jobs")
        worker = TrainingJobWorker(
            component,
            queue,
            store,
            registered_backends(Path(root) / "artifacts"),
            checks=checks,
            worker_id="training",
            poll_seconds=0.02,
        )
        try:
            yield queue, component, worker, patch
        finally:
            if isinstance(component, HeldSteps):
                component.release.set()
            worker.stop()


def queued_step(job_id="j1") -> NewWork:
    return NewWork(JOBS_QUEUE, job_id, "s", job_kind("steps"), JobPayload.of(job(job_id)).to_json())

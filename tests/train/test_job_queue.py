"""Training jobs through the jobs queue: control adds them, a training worker runs them on the component."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.artifact_backend_plugin import TestArtifactBackend
from tests.support.coordination import memory_coordination
from tests.support.git_lfs import fake_git_lfs
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_for_value, wait_until
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.artifact.artifact import Artifact, ArtifactError, ArtifactPublicationError
from reef.artifact.backend import ArtifactBackend, StoredFiles
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.git_lfs_contents import GitLFSContents
from reef.artifact.git_lfs_workspace import remove_workspace
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.data_access import maintain_training_data
from reef.control.scenario.live_objects import DeploymentChecks
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.training_requests import ScenarioTrainingRequests
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import InternalError
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.training_jobs import JobStatus, SavedCheckpoint, TrainingAttempt
from reef.core.training_request import TrainingRequest
from reef.core.weight_layout import ArtifactFormat
from reef.core.work.jobs import CheckPayload, JobCheckPayload, JobPayload, JobRequestSummary, StoredCheckpoint
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE, STORED_CONTENT_KEY, ExperimentRun, job_kind
from reef.core.work.training_requests import REQUEST_CANCELLED_ERROR, TRAINING_REQUESTS_QUEUE, request_work
from reef.execution.workers import ItemDeferredError
from reef.observability.base import ExperimentTracker, TrainingExperimentContext, TrainingExperimentEvent
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data import store as data_module
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import JobCheckPendingError, RecoverableTrainingComponent, ScenarioRoot, SnapshotStart
from reef.train.local_jobs import LocalJobComponent
from reef.train.service.job_queue import (
    SCENARIO_DELETED_ERROR,
    UNASKED_CHECK_ERROR,
    UNASKED_CHECK_SECONDS,
    JobExperimentRecorder,
    JobQueueComponent,
    archive_item_id,
    cancel_request_jobs,
    cancel_scenario_jobs,
    checkpoint_content,
    job_json,
    job_records_content,
    resolved_job,
    scenario_jobs,
    unended_jobs,
)
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker, discard_ended_content

__all__ = ["fake_git_lfs"]

WAIT_SECONDS = 60.0
#: The checks of a recipe that declares no component: they admit every checkpoint.
ACCEPT_ALL = DeploymentChecks(ScenarioComponents())


class StepComponent(LocalJobComponent):
    """Saves two checkpoints per job; a job with ``{"fail": true}`` raises and reports what it reached, and
    ``{"invalid": true}`` is refused."""

    def __init__(self, jobs_root: Path) -> None:
        super().__init__(StepFacts(), jobs_root)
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


@pytest.fixture
def worked(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    backends = registered_backends(tmp_path / "artifacts")
    worker = TrainingJobWorker(
        component, queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1", poll_seconds=0.02
    )
    checks = TrainingCheckWorker(component, queue, data_store, None, worker_id="checks-1", poll_seconds=0.02)
    worker.start()
    checks.start()
    yield queue, component, worker
    checks.stop()
    worker.stop()


@pytest.mark.unit
def test_a_queued_job_runs_on_the_worker_and_reports_its_checkpoints_through_the_queue(worked):
    queue, component, worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    assert (view.facts.name, view.facts.artifact_format) == ("steps", ArtifactFormat("full"))

    submit(view, job("j1"))
    view.submit(job("j1"))  # a second submit of one ID does nothing
    item = queue.read(JOBS_QUEUE, "j1")
    # The item has no serial key: a free worker takes it beside another job of its scenario.
    assert (item.scenario, item.kind, item.serial_key) == ("s", job_kind("steps"), None)

    status = wait_for(lambda: view.status("j1"), "finished")
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]
    assert status.checkpoints[0].metrics == {"loss": 1.0}
    # The worker recorded the parts that each checkpoint changed, so control reads them without the component.
    assert view.changed_parts("steps:base", status.checkpoints[1]) == {"step-2"}
    listed = job_json(queue.read(JOBS_QUEUE, "j1"))["checkpoints"][0]
    assert listed["changed_parts"] == ["step-1"]
    # The worker stored the files of each checkpoint, and the queue names the stored content and no directory.
    first, second = status.checkpoints
    assert first.artifact_path is None and second.artifact_path is None
    assert sorted(listed) == ["changed_parts", "content", "metrics", "path", "step"]
    assert listed["content"] == first.content
    assert (worker.backends("s").contents.materialize(second.content) / "weights.txt").read_text() == "step 2"
    # Control commits by that name, so it needs no directory of the training service.
    shutil.rmtree(component.jobs_root)
    state = JobLoopState("steps:base", (RunningJob("j1", "steps:base"),))
    publication = JobLoop(view, scenario="s").poll(state).result
    assert (publication.artifact.content, publication.artifact.local_path) == (first.content, None)
    with pytest.raises(KeyError):
        view.status("unknown")


@pytest.mark.unit
def test_the_training_service_checks_a_job_before_it_enters_the_queue(worked, tmp_path):
    queue, _component, _worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    # The first submit only asks: nothing is queued while the answer is not there.
    with pytest.raises(JobCheckPendingError):
        view.submit(job("bad", invalid=True))
    assert queue.read(JOBS_QUEUE, "bad") is None
    # The component's refusal comes back with its message, and the job never enters the queue.
    with pytest.raises(ValueError, match=r"^this component cannot train the job$"):
        submit(view, job("bad", invalid=True))
    assert queue.read(JOBS_QUEUE, "bad") is None
    # A submit after a refusal asks again: the job's one check item is queued once more.
    with pytest.raises(JobCheckPendingError):
        view.submit(job("bad", invalid=True))
    with pytest.raises(ValueError, match=r"^this component cannot train the job$"):
        submit(view, job("bad", invalid=True))
    assert [item.id for item in queue.items(CHECKS_QUEUE)] == [JobCheckPayload.of(job("bad", invalid=True)).item_id]

    submit(view, job("boom", fail=True))
    failed = wait_for(lambda: view.status("boom"), "failed")
    # A failed item has no result, so the metrics that the component reported cross the queue in its metadata.
    assert "boom" in failed.error and failed.metrics == {"reached": "start"}


@pytest.mark.unit
def test_a_check_that_could_not_run_is_no_refusal_and_the_next_submit_asks_again(worked):
    queue, component, _worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    # The check fails for a reason that is not the job's: it uses up its attempts and ends.
    with pytest.raises(RuntimeError) as failed:
        submit(view, job("unlucky", unreachable=True))
    assert not isinstance(failed.value, ValueError)
    assert "could not check job unlucky, so nothing was decided about it" in str(failed.value)
    assert "the artifact store did not answer" in str(failed.value)
    assert queue.read(JOBS_QUEUE, "unlucky") is None
    attempts = len(component.checked)
    assert attempts > 1
    # The failure is read once. The same job, submitted again, gets a new check.
    with pytest.raises(JobCheckPendingError):
        view.submit(job("unlucky", unreachable=True))
    with pytest.raises(RuntimeError):
        submit(view, job("unlucky", unreachable=True))
    assert len(component.checked) > attempts


@pytest.mark.unit
def test_the_check_worker_drops_a_check_that_control_stopped_asking_for(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    view = JobQueueComponent(StepFacts(), queue)
    worker = TrainingCheckWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
        None,
        worker_id="checks-1",
    )
    abandoned = job("abandoned")
    check = JobCheckPayload.of(abandoned)
    payload = CheckPayload(check).to_json()
    old = time.time() - UNASKED_CHECK_SECONDS - 1
    queue.append(NewWork(CHECKS_QUEUE, check.item_id, "s", "training_check:steps", payload), now=old)
    assert worker.run_once()
    # Nobody waits for the answer, so the component was not asked and imported nothing.
    dropped = queue.read(CHECKS_QUEUE, check.item_id)
    assert (dropped.state, dropped.error, component.checked) == ("failed", UNASKED_CHECK_ERROR, [])
    # A trainer that comes back for the job asks again, and the check runs.
    with pytest.raises(JobCheckPendingError):
        view.submit(abandoned)
    assert worker.run_once()
    view.submit(abandoned)
    assert component.checked == ["abandoned"] and queue.read(JOBS_QUEUE, "abandoned") is not None
    component.close()


@pytest.mark.unit
def test_a_job_item_of_another_release_is_one_failed_job_and_the_next_job_runs(worked):
    queue, _component, _worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    loop = JobLoop(view, scenario="s")
    # A worker of an older release reported a checkpoint by its directory, and still holds the job.
    queue.append(NewWork(JOBS_QUEUE, "old", "s", job_kind("old-release"), JobPayload.of(job("old")).to_json()))
    queue.take(JOBS_QUEUE, "training-0", [job_kind("old-release")])
    entry = {"step": 1, "path": "/old/step-1", "artifact_path": "/old/step-1", "metrics": {}, "changed_parts": []}
    queue.append_progress(JOBS_QUEUE, "old", "training-0", entry, number=0)
    current = StoredCheckpoint(SavedCheckpoint(2, "/old/step-2", None, content="old:2")).to_json()
    queue.append_progress(JOBS_QUEUE, "old", "training-0", current, number=1)
    # The listing shows only the checkpoints of the current form, also after the item is quarantined below.
    assert scenario_jobs(queue, "s")[0]["checkpoints"] == [current]

    state = JobLoopState("steps:base", (RunningJob("old", "steps:base"),))
    ended = JobLoopState.from_dict(loop.poll(state).result.state)
    assert ended.jobs == () and ended.finished_jobs == 1
    assert ended.last_job.event == "failed"
    assert "another release of Reef may have written it" in ended.last_job.error
    assert "a checkpoint's content" in ended.last_job.error
    # The item is ended, so no worker runs it further, and a cancel and the job listing still read it.
    assert queue.read(JOBS_QUEUE, "old").state == "failed"
    assert view.status("old").state == "failed"
    view.cancel("old")
    assert [(listed["id"], listed["checkpoints"]) for listed in scenario_jobs(queue, "s")] == [("old", [current])]

    # The trainer goes on: its next job is checked and runs.
    submit(view, job("next"))
    assert wait_for(lambda: view.status("next"), "finished").checkpoints


@pytest.mark.unit
def test_a_job_waits_unsubmitted_while_no_training_service_answers(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    view = JobQueueComponent(StepFacts(), queue)
    for _ in range(3):
        with pytest.raises(JobCheckPendingError):
            view.submit(job("waiting"))
    # One check item waits, and no job.
    assert len(queue.items(CHECKS_QUEUE)) == 1 and not queue.items(JOBS_QUEUE)


@pytest.mark.unit
def test_control_names_the_snapshot_of_a_start_and_the_training_service_resolves_it(tmp_path):
    view = JobQueueComponent(StepFacts(), memory_coordination().work_queue)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    backend = backends("s")
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "model.txt").write_text("w1")
    published = backend.register(Artifact.local(tree), metadata={})
    source = RootSource("default", inputs={"model": "stub"})
    root = ScenarioRoot(Artifact(published, backend), source)

    named = view.root_start(root)
    assert SnapshotStart.from_text(named) == SnapshotStart(published.revision, source)
    assert SnapshotStart.from_text("steps:base") is None
    imported = view.snapshot_start(root.artifact.materialize())
    assert SnapshotStart.from_text(imported) == SnapshotStart(published.revision)
    # The facts refuse at once what the component would refuse, and control imports nothing itself.
    refused = tmp_path / "refused"
    refused.mkdir()
    with pytest.raises(ValueError, match="cannot start from this snapshot"):
        view.snapshot_start(Artifact.local(refused))
    with pytest.raises(InternalError):
        view.import_start(tree)

    component = StepComponent(tmp_path / "jobs")
    first = TrainingJob("j1", "steps", named, job_data_ref(JobData("d1")), {}, scenario="s")
    assert resolved_job(component, first, backends, tmp_path / "staged").start == "steps:base"
    later = TrainingJob("j2", "steps", imported, job_data_ref(JobData("d2")), {}, scenario="s")
    start = resolved_job(component, later, backends, tmp_path / "staged").start
    assert (Path(start) / "model.txt").read_text() == "w1"
    # A component's own start stays as it is, and a worker without an artifact store refuses a named snapshot.
    own = TrainingJob("j3", "steps", "steps:base", job_data_ref(JobData("d3")), {}, scenario="s")
    assert resolved_job(component, own, None, None) is own
    with pytest.raises(ValueError, match="opens no artifact store"):
        resolved_job(component, first, None, None)
    component.close()


@pytest.mark.unit
def test_resolved_job_materializes_only_start_files_without_backend_current(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "manifest.json").write_text("{}")
    (tree / "weights.bin").write_bytes(b"big")
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "store")
    backend = backends("s")
    published = backend.register(Artifact.local(tree), metadata={})
    requested_paths: list[tuple[str | None, tuple[str, ...] | None]] = []

    class NarrowFacts(LocalFacts):
        name = "narrow"
        start_files = ("manifest.json",)

    class NarrowComponent(LocalJobComponent):
        def root_start(self, root: ScenarioRoot) -> str:
            return str(root.local_directory())

        def import_start(self, artifact_dir: Path) -> str:
            return str(artifact_dir)

        def check_job(self, job: TrainingJob) -> None:
            return

        def check_remote_artifact(self, names: Mapping[str, Any]) -> None:
            return

        def changed_parts(self, start: str, checkpoint: SavedCheckpoint) -> frozenset[str]:
            return frozenset()

        def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
            return {}

    def fail_current():
        raise AssertionError("resolved_job must not call backend.current()")

    def fail_materialize(ref):
        raise AssertionError("resolved_job must not call backend.materialize()")

    def record_files(ref, name, paths):
        requested_paths.append((name, paths))
        return Artifact(ref, None, local_path=tree)

    backend.current = fail_current  # type: ignore[method-assign]
    backend.materialize = fail_materialize  # type: ignore[method-assign]
    backend.materialize_component_files = record_files  # type: ignore[method-assign]

    component = NarrowComponent(NarrowFacts(), tmp_path / "jobs")
    try:
        root_start = SnapshotStart(published.revision, RootSource("default", inputs={})).to_text()
        job_root = TrainingJob("j-root", "narrow", root_start, job_data_ref(JobData("d1")), {}, scenario="s")
        assert resolved_job(component, job_root, backends, tmp_path / "staged").start == str(tree)
        snap_start = SnapshotStart(published.revision).to_text()
        job_snap = TrainingJob("j-snap", "narrow", snap_start, job_data_ref(JobData("d2")), {}, scenario="s")
        assert resolved_job(component, job_snap, backends, tmp_path / "staged").start == str(tree)
        assert requested_paths == [(None, ("manifest.json",)), (None, ("manifest.json",))]
    finally:
        component.close()


@pytest.mark.unit
def test_the_training_service_answers_the_remote_check_of_an_artifact(worked):
    queue, _component, _worker = worked
    view = JobQueueComponent(StepFacts(), queue, answer_seconds=WAIT_SECONDS)
    view.check_remote_artifact({"path": "known"})
    with pytest.raises(ValueError, match=r"^the service holds no lost$"):
        view.check_remote_artifact({"path": "lost"})


@pytest.mark.unit
def test_a_remote_check_without_a_training_service_ends_as_an_artifact_error():
    queue = memory_coordination(lease_seconds=30).work_queue
    view = JobQueueComponent(StepFacts(), queue, answer_seconds=0.1)
    with pytest.raises(ArtifactError, match="did not check the artifact"):
        view.check_remote_artifact({"path": "known"})
    # The check that nobody answered is cancelled, so a training service that starts later does not run it.
    assert [item.state for item in queue.items(CHECKS_QUEUE)] == ["failed"]


@pytest.mark.unit
def test_a_cancelled_job_fails_and_the_worker_owns_the_component(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    view = JobQueueComponent(StepFacts(), queue)
    queue.append(NewWork(JOBS_QUEUE, "waiting", "s", job_kind("steps"), JobPayload.of(job("waiting")).to_json()))
    view.cancel("waiting")
    assert view.status("waiting").state == "failed" and view.status("waiting").error == "cancelled"

    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
        registered_backends(tmp_path / "artifacts"),
        checks=ACCEPT_ALL,
        worker_id="training-1",
        poll_seconds=0.02,
    )
    assert worker.run_once() is False  # the cancelled job is final, so nothing is left to take
    worker.stop()
    assert component.closed_count == 1


@pytest.mark.unit
@pytest.mark.parametrize("paused", ["checkpoint", "recreated-checkpoint", "records"])
def test_replacement_outputs_survive_when_the_first_worker_resumes(tmp_path, monkeypatch, paused):
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = registered_backends(tmp_path / "artifacts")
    backend = backends("s")
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    work = NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json())
    original = queue.append(work)
    first_stored = threading.Event()
    resume_first = threading.Event()
    store = backend.contents.store

    paused_content = None

    def store_content(name, directory):
        store(name, directory)
        nonlocal paused_content
        if (name == job_records_content("j1")) == (
            paused == "records"
        ) and directory == tmp_path / "first" / "j1" / "step-1":
            paused_content = name
            first_stored.set()
            assert resume_first.wait(WAIT_SECONDS)

    monkeypatch.setattr(backend.contents, "store", store_content)
    first = TrainingJobWorker(
        StepComponent(tmp_path / "first"), queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1"
    )
    replacement = TrainingJobWorker(
        StepComponent(tmp_path / "replacement"),
        queue,
        data_store,
        backends,
        checks=ACCEPT_ALL,
        worker_id="training-2",
    )
    first_thread = threading.Thread(target=first.run_once)
    first_thread.start()
    try:
        assert first_stored.wait(WAIT_SECONDS)
        if paused == "recreated-checkpoint":
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert queue.append(work).created_sequence != original.created_sequence
        else:
            assert queue.maintenance.requeue_expired(now=time.time() + 60)
        assert replacement.run_once()
        view = JobQueueComponent(StepFacts(), queue)
        assert view.status("j1").state == "finished"
    finally:
        resume_first.set()
        first_thread.join(WAIT_SECONDS)
        first.stop()
        replacement.stop()

    assert not first_thread.is_alive()
    state = JobLoopState("steps:base", (RunningJob("j1", "steps:base"),))
    publication = JobLoop(view, scenario="s").poll(state).result
    snapshot = backend.publish_stored(
        StoredFiles(content=publication.artifact.content),
        metadata={"artifact_id": "trained"},
        expected_parent=backend.current(),
    )
    assert (backend.materialize(snapshot).local_path / "weights.txt").read_text() == "step 1"
    assert (backend.contents.materialize(job_records_content("j1")) / "weights.txt").read_text() == "step 1"
    if paused != "records":
        with pytest.raises(ArtifactError):
            backend.contents.materialize(paused_content)


@pytest.mark.unit
def test_a_worker_that_continues_a_job_reports_each_checkpoint_step_once(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json(), serial_key="s"))
    # The first worker reported step 1, then stopped without a word; its lease expires.
    queue.take(JOBS_QUEUE, "training-0", [job_kind("steps")])
    queue.start(JOBS_QUEUE, "j1", "training-0")
    first = SavedCheckpoint(1, "/old/step-1", None, {"loss": 1.0}, content="j1:1")
    queue.append_progress(JOBS_QUEUE, "j1", "training-0", StoredCheckpoint(first).to_json(), number=0)
    backends = registered_backends(tmp_path / "artifacts")
    backend = backends("s")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "weights.txt").write_text("legacy step 1")
    backend.contents.store("j1:1", legacy)
    queue.write_metadata(JOBS_QUEUE, "j1", STORED_CONTENT_KEY, ["j1:1"])
    queue.maintenance.requeue_expired(now=time.time() + 60)

    worker = TrainingJobWorker(
        StepComponent(tmp_path / "jobs"),
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="training-1",
        poll_seconds=0.02,
    )
    assert worker.run_once()
    item = queue.read(JOBS_QUEUE, "j1")
    assert item.state == "finished"
    first_entry, second_entry = item.progress
    assert (first_entry["step"], first_entry["content"], second_entry["step"]) == (1, "j1:1", 2)
    stored = backend.contents.materialize(second_entry["content"])
    assert {path.name: path.read_text() for path in stored.iterdir()} == {"weights.txt": "step 2"}

    state = JobLoopState("steps:base", (RunningJob("j1", "steps:base"),))
    view = JobQueueComponent(StepFacts(), queue)
    publication = JobLoop(view, scenario="s").poll(state).result
    snapshot = backend.publish_stored(
        StoredFiles(content=publication.artifact.content),
        metadata={"artifact_id": "trained"},
        expected_parent=backend.current(),
    )
    assert (backend.materialize(snapshot).local_path / "weights.txt").read_text() == "legacy step 1"
    worker.stop()


class RefuseSecondStep(ComponentChecks):
    """Refuse a checkpoint whose weights say ``step 2``; it reads the checkpoint's files. ``seen`` lists the
    scenario and component of each check."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str | None]] = []

    def validate(self, scenario: str, component: str | None, directory: Path) -> None:
        self.seen.append((scenario, component))
        if (directory / "weights.txt").read_text() == "step 2":
            raise ValueError("the weights of step 2 are refused")


class ExternalSteps(StepComponent, RecoverableTrainingComponent):
    """An external backend whose run and stop markers survive process replacement."""

    provider_lock = threading.Lock()

    def __init__(self, root: Path) -> None:
        super().__init__(root / "jobs")
        self.marker = root / "running"
        self.latest = root / "latest"
        self.submitting = threading.Event()
        self.release = threading.Event()
        self.calls: list[TrainingAttempt] = []
        self.reply = True

    def fence(self, attempt: TrainingAttempt) -> Path:
        return self.marker.with_name(f"stopped-{attempt.job_id}-{attempt.created_sequence}-{attempt.attempt_count}")

    def submit_attempt(self, job: TrainingJob, attempt: TrainingAttempt) -> None:
        self.submitting.set()
        assert self.release.wait(WAIT_SECONDS)
        with self.provider_lock:
            identity = (attempt.created_sequence, attempt.attempt_count)
            if self.fence(attempt).exists():
                return
            if self.latest.exists() and identity < tuple(map(int, self.latest.read_text().split())):
                return
            self.latest.write_text(f"{attempt.created_sequence} {attempt.attempt_count}")
            self.marker.write_text(repr(attempt))

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(job_id, "running", ())

    def stop_attempt(self, attempt: TrainingAttempt) -> bool:
        self.calls.append(attempt)
        if not self.reply:
            return False
        with self.provider_lock:
            self.fence(attempt).touch()
            if self.marker.exists() and self.marker.read_text() == repr(attempt):
                self.marker.unlink()
        return True

    def cancel(self, job_id: str) -> None:
        raise AssertionError("a stop must name the attempt")


def external_worker(root, component, queue, backends):
    return TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(root / "tasks")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.01,
    )


@pytest.mark.unit
def test_external_stop_precedes_delayed_submission(tmp_path):
    backends = registered_backends(tmp_path / "artifacts")
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    component = ExternalSteps(tmp_path)
    worker = external_worker(tmp_path, component, queue, backends)
    worker.start()
    try:
        assert component.submitting.wait(WAIT_SECONDS)
        assert queue.cancel(JOBS_QUEUE, "j1", "cancelled").cancelled
        wait_until(lambda: bool(component.calls) and component.fence(component.calls[0]).exists())
        wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
    finally:
        component.release.set()
        worker.stop()
    assert len(component.calls) == 1
    assert not component.marker.exists()


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.booleans(), st.integers(1, 4), st.booleans())
def test_a_new_external_attempt_survives_late_stops_of_its_predecessor(stop_first, repeats, recreate):
    with (
        TemporaryDirectory() as directory,
        closing(ExternalSteps(Path(directory))) as original,
        closing(ExternalSteps(Path(directory))) as replacement,
    ):
        submitted = job("j1")
        first = TrainingAttempt("j1", 1, 1)
        successor = TrainingAttempt("j1", 2, 1) if recreate else TrainingAttempt("j1", 1, 2)
        original.release.set()
        original.submit_attempt(submitted, first)
        if stop_first:
            assert original.stop_attempt(first)
        replacement.release.set()
        replacement.submit_attempt(submitted, successor)
        original.submit_attempt(submitted, first)
        assert replacement.marker.read_text() == repr(successor)
        for _ in range(repeats):
            assert original.stop_attempt(first)
            original.submit_attempt(submitted, first)
            assert replacement.marker.read_text() == repr(successor)
        assert replacement.stop_attempt(successor)
        assert not replacement.marker.exists()


def refused_external_job(tmp_path, queue, monkeypatch):
    backends = registered_backends(tmp_path / "artifacts")
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    component = ExternalSteps(tmp_path)
    component.release.set()
    worker = external_worker(tmp_path, component, queue, backends)
    worker.checks = RefuseSecondStep()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights.txt").write_text("step 2")
    saved = SavedCheckpoint(2, str(checkpoint), str(checkpoint), {})

    def status(job_id):
        return JobStatus(job_id, "running", (saved,)) if job_id == "j1" else JobStatus(job_id, "finished", ())

    monkeypatch.setattr(component, "status", status)
    return worker, component


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.sampled_from(["blocked", "offline", "unconfirmed"]))
def test_a_refusal_deadline_releases_the_only_slot_and_preserves_stop_delivery(outage):
    with (
        TemporaryDirectory() as directory,
        closing(memory_coordination(lease_seconds=30)) as coordination,
        pytest.MonkeyPatch.context() as patch,
    ):
        queue = coordination.work_queue
        worker, component = refused_external_job(Path(directory), queue, patch)
        patch.setattr("reef.train.service.worker.REFUSAL_STOP_SECONDS", 0.2)
        entered, release = threading.Event(), threading.Event()
        stop = component.stop_attempt
        reads = []

        def interrupted(attempt):
            entered.set()
            if not release.is_set():
                if outage == "offline":
                    raise ConnectionError("offline")
                if outage == "unconfirmed":
                    return False
                assert release.wait(WAIT_SECONDS)
            return stop(attempt)

        patch.setattr(component, "stop_attempt", interrupted)
        patch.setattr(component, "job_records", reads.append)
        try:
            assert worker.run_once()
            refused = queue.read(JOBS_QUEUE, "j1")
            assert refused.state == "failed" and "refused checkpoint 2" in refused.error
            assert "records skipped" in refused.error and not reads
            assert entered.wait(WAIT_SECONDS)
            assert worker.health_snapshot()["training_stops_pending"] == 1
            queue.append(NewWork(JOBS_QUEUE, "j2", "s", job_kind("steps"), JobPayload.of(job("j2")).to_json()))
            assert worker.run_once()
            assert queue.read(JOBS_QUEUE, "j2").state == "finished"
            assert queue.maintenance.delete_final(finished_before=queue.current_time() + 10) == 2
            release.set()
            wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
            assert component.calls == [TrainingAttempt("j1", refused.created_sequence, refused.attempt_count)]
            assert reads == ["j2"]
        finally:
            release.set()
            worker.stop()


@pytest.mark.unit
@pytest.mark.parametrize("interruption", ["unconfirmed", "lost_reply", "cancel"])
def test_refusal_reads_external_records_only_after_the_attempt_confirms_termination(
    tmp_path, monkeypatch, interruption
):
    queue = memory_coordination(lease_seconds=30).work_queue
    worker, component = refused_external_job(tmp_path, queue, monkeypatch)
    backends = worker.backends
    records = tmp_path / "records"
    records.mkdir()
    (records / "reason.txt").write_text("refused")
    reads = []
    uploads = []
    store = worker.store_content
    locked = noted_row_locks(monkeypatch, queue)
    stop = component.stop_attempt

    def confirm_on_retry(attempt):
        assert not locked
        if not component.calls:
            if interruption == "cancel":
                assert queue.cancel(JOBS_QUEUE, "j1", "cancelled").cancelled
            elif interruption == "lost_reply":
                assert stop(attempt)
                raise ConnectionError("lost reply")
        component.reply = interruption != "unconfirmed" or bool(component.calls)
        return stop(attempt)

    def after_stop(job_id):
        reads.append((job_id, component.marker.exists()))
        return None if component.marker.exists() else records

    def save(item, name, directory):
        uploads.append(name)
        store(item, name, directory)

    monkeypatch.setattr(component, "stop_attempt", confirm_on_retry)
    monkeypatch.setattr(component, "job_records", after_stop)
    monkeypatch.setattr(worker, "store_content", save)
    try:
        assert worker.run_once()
        item = queue.read(JOBS_QUEUE, "j1")
        if interruption == "cancel":
            assert item.cancelled and not reads and not uploads
            wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
            return
        assert item.state == "failed" and "refused checkpoint 2" in item.error
        assert reads == [("j1", False)]
        assert component.calls == [TrainingAttempt("j1", item.created_sequence, item.attempt_count)] * 2
        [name] = uploads
        assert (backends("s").contents.materialize(name) / "reason.txt").read_text() == "refused"
    finally:
        worker.stop()


@pytest.mark.unit
def test_external_stop_reopens_after_offline_cancel_and_lost_reply(tmp_path, monkeypatch):
    backends = registered_backends(tmp_path / "artifacts")
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
        component = ExternalSteps(tmp_path)
        component.release.set()
        worker = external_worker(tmp_path, component, queue, backends)
        worker.start()
        try:
            wait_until(component.marker.exists)
        finally:
            worker.stop()
        assert component.marker.exists()
        assert queue.cancel(JOBS_QUEUE, "j1", "cancelled").cancelled
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 10) == 1

    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        replacement = ExternalSteps(tmp_path)
        worker = external_worker(tmp_path, replacement, queue, backends)
        replacement.reply = False
        now = queue.current_time()
        monkeypatch.setattr(database, "current_time", lambda: now)
        try:
            worker.stop_worker.run_round()
            assert worker.health_snapshot()["training_stops_pending"] == 1
            assert replacement.marker.read_text() == repr(replacement.calls[0])
            replacement.reply = True
            now += 5

            def unavailable(*args):
                raise ConnectionError("lost reply")

            monkeypatch.setattr(queue.training_stops, "acknowledge", unavailable)
            with pytest.raises(ConnectionError, match="lost reply"):
                worker.stop_worker.run_round()
            assert not replacement.marker.exists()
            assert worker.health_snapshot()["training_stops_repeated"] == 1
        finally:
            worker.stop()

    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        monkeypatch.setattr(database, "current_time", lambda: now + 10)
        final = ExternalSteps(tmp_path)
        worker = external_worker(tmp_path, final, queue, backends)
        worker.start()
        try:
            wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
            assert final.calls == [replacement.calls[0]]
            assert replacement.calls == final.calls * 2
        finally:
            worker.stop()


class HeldSteps(StepComponent):
    """Saves the two checkpoints of ``StepComponent`` and keeps the job running until ``release`` is set."""

    def __init__(self, jobs_root: Path) -> None:
        super().__init__(jobs_root)
        self.release = threading.Event()

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        result = super().run(job, directory)
        self.release.wait(WAIT_SECONDS)
        return result


@pytest.mark.unit
@pytest.mark.parametrize(
    "takeover", ["cancel", "cancel-after-takeover", "cancel-after-loss", "same-worker", "shared-directory"]
)
def test_only_a_control_cancellation_stops_the_current_local_run(tmp_path, monkeypatch, takeover):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    component = HeldSteps(tmp_path / "jobs")
    backends = registered_backends(tmp_path / "artifacts")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.01,
        slots=2,
    )
    original = queue.take(JOBS_QUEUE, "training", [job_kind("steps")])
    taken = []
    # The other service mounts the same jobs directory through a different path.
    alias = tmp_path / "mount"
    alias.symlink_to(tmp_path / "jobs", target_is_directory=True)
    other = HeldSteps(alias) if takeover == "shared-directory" else None

    def progress_after_takeover(job_id):
        if takeover == "cancel":
            queue.cancel(JOBS_QUEUE, job_id, "cancelled")
        elif takeover in ("cancel-after-takeover", "cancel-after-loss") and not taken:
            # The next attempt shares the run, and control cancels it before its slot starts it.
            assert queue.maintenance.requeue_expired(now=time.time() + 60)
            taken.append(queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope))
            if takeover == "cancel-after-takeover":
                queue.cancel(JOBS_QUEUE, job_id, "cancelled")
        elif not taken:
            assert queue.maintenance.requeue_expired(now=time.time() + 60)
            worker_id = "other" if other is not None else "training"
            scope = other.run_scope if other is not None else component.run_scope
            taken.append(queue.take(JOBS_QUEUE, worker_id, [job_kind("steps")], run_scope=scope))
        return {"step": 1}

    released: list[str] = []
    monkeypatch.setattr(component, "job_progress", progress_after_takeover)
    monkeypatch.setattr(component, "release_job_resources", released.append)
    try:
        worker.run_taken(original)
        if takeover == "cancel-after-loss":
            assert component.status("j1").state == "running"
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            assert not worker.run_once()
        if takeover.startswith("cancel"):
            assert component.status("j1").error == "cancelled" and released == ["j1"]
            return
        assert component.status("j1").state == "running"
        component.release.set()
        if other is not None:
            assert other.status("j1").state != "failed"
            other_worker = TrainingJobWorker(
                other, queue, worker.data_store, backends, checks=ACCEPT_ALL, worker_id="other"
            )
            other_worker.run_taken(taken[0])
        else:
            worker.run_taken(taken[0])
        assert queue.read(JOBS_QUEUE, "j1").state == "finished"
        assert (backends("s").contents.materialize(job_records_content("j1")) / "weights.txt").is_file()
        # The next check of the lost attempt keeps the resources of the run that the later attempt finished.
        assert not worker.run_once()
        assert not worker.lost_runs and not released
    finally:
        component.release.set()
        worker.stop()
        if other is not None:
            other.release.set()
            other.close()


@pytest.mark.unit
@pytest.mark.parametrize("claim_later", [False, True])
def test_a_remote_takeover_stops_only_the_run_in_the_first_jobs_directory(tmp_path, monkeypatch, claim_later):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    first = HeldSteps(tmp_path / "first")
    replacement = StepComponent(tmp_path / "replacement")
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    backends = registered_backends(tmp_path / "artifacts")
    old_worker = TrainingJobWorker(first, queue, store, backends, checks=ACCEPT_ALL, worker_id="first")
    new_worker = TrainingJobWorker(replacement, queue, store, backends, checks=ACCEPT_ALL, worker_id="replacement")

    def take_remotely(job_id):
        assert queue.maintenance.requeue_expired(now=time.time() + 60)
        if not claim_later:
            assert new_worker.run_once()
        return {"step": 1}

    released: list[tuple[str, str]] = []
    monkeypatch.setattr(first, "job_progress", take_remotely)
    monkeypatch.setattr(first, "release_job_resources", lambda job_id: released.append(("first", job_id)))
    monkeypatch.setattr(replacement, "release_job_resources", lambda job_id: released.append(("replacement", job_id)))
    try:
        assert old_worker.run_once()
        if claim_later:
            # The queued job can still come back to this run.
            assert first.status("j1").state == "running" and not released
            assert new_worker.run_once()
            assert not old_worker.run_once()
        assert first.status("j1").error == "cancelled"
        assert released == [("first", "j1")]
        assert replacement.status("j1").state == "finished"
        assert queue.read(JOBS_QUEUE, "j1").state == "finished"
    finally:
        first.release.set()
        old_worker.stop()
        new_worker.stop()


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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("outcome", "is_released"),
    [
        ("cancelled", True),
        ("deleted", True),
        ("finished in another scope", True),
        ("finished in this scope", False),
        ("created again, then cancelled", True),
        ("created again, then finished", False),
        ("store failed for good", True),
        ("store failed, then finished", False),
    ],
)
def test_an_ended_attempt_releases_its_finished_run_only_when_no_job_can_use_it(
    tmp_path, monkeypatch, outcome, is_released
):
    queue = memory_coordination(lease_seconds=30).work_queue
    work = NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json())
    queue.append(work)
    component = StepComponent(tmp_path / "jobs")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        registered_backends(tmp_path / "artifacts"),
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.02,
    )
    locked = noted_row_locks(monkeypatch, queue)
    released: list[tuple[str, bool, bool, bool]] = []
    finish, store_records = queue.finish, worker.store_records

    def job_resources(job_id: str) -> tuple[str, bool]:
        return job_id, bool(locked)

    def release_job_resources(resources: tuple[str, bool]) -> None:
        released.append((*resources, bool(locked), worker.lost_runs_lock.locked()))

    def fail_first_store(item: WorkItem, ended: TrainingJob) -> None:
        if item.attempt_count == 1:
            raise OSError("no space left")
        store_records(item, ended)

    def lose_then_finish(*arguments, **options):
        # The component finished the job, and the worker checked its claim for the last time before this call.
        monkeypatch.setattr(queue, "finish", finish)
        if outcome.startswith("finished"):
            queue.maintenance.requeue_expired(now=time.time() + 60)
            scope = component.run_scope if outcome == "finished in this scope" else "other"
            queue.take(JOBS_QUEUE, "other", [job_kind("steps")], run_scope=scope)
            finish(JOBS_QUEUE, "j1", "other", {})
        else:
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
        if outcome == "deleted" or outcome.startswith("created again"):
            queue.maintenance.delete_final(finished_before=time.time() + 1)
        if outcome.startswith("created again"):
            queue.append(work)
        return finish(*arguments, **options)

    monkeypatch.setattr(component, "job_resources", job_resources)
    monkeypatch.setattr(component, "release_job_resources", release_job_resources)
    if outcome.startswith("store failed"):
        monkeypatch.setattr(worker, "store_records", fail_first_store)
        queue.max_attempts[JOBS_QUEUE] = 1 if outcome == "store failed for good" else 2
    else:
        monkeypatch.setattr(queue, "finish", lose_then_finish)
    try:
        assert worker.run_once()
        if ", then " in outcome:
            # The queued item can still adopt the run, so the worker does not release it.
            assert queue.read(JOBS_QUEUE, "j1").state == "queued" and not released
            if outcome.endswith("cancelled"):
                queue.cancel(JOBS_QUEUE, "j1", "cancelled")
                assert not worker.run_once()
            else:
                assert worker.run_once()
                assert queue.read(JOBS_QUEUE, "j1").state == "finished"
        # The worker chooses the resources while it holds the queue row. It releases them without the row and its lock.
        expected = [("j1", True, False, False)] if is_released else []
        assert released == expected and component.status("j1").state == "finished"
        # A later check releases nothing again, and the worker has forgotten the run.
        worker.check_lost_runs()
        assert released == expected and not worker.lost_runs
    finally:
        worker.stop()


@pytest.mark.unit
def test_a_release_that_fails_runs_again_and_does_not_stop_another_job(tmp_path, monkeypatch, caplog):
    queue = memory_coordination(lease_seconds=30).work_queue
    for job_id in ("j1", "j2"):
        queue.append(NewWork(JOBS_QUEUE, job_id, "s", job_kind("steps"), JobPayload.of(job(job_id)).to_json()))
    component = StepComponent(tmp_path / "jobs")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        registered_backends(tmp_path / "artifacts"),
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.02,
    )
    released: list[str] = []

    def release_job_resources(job_id: str) -> None:
        released.append(job_id)
        if len(released) == 2:
            # Another slot loses an attempt of the same run meanwhile, and does not release the run too.
            worker.check_lost_runs(lost)
        if len(released) < 3:
            raise OSError("the driver did not stop")

    monkeypatch.setattr(component, "release_job_resources", release_job_resources)
    try:
        lost = queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope)
        queue.cancel(JOBS_QUEUE, lost.id, "cancelled")
        worker.check_lost_runs(lost)
        assert released == ["j1"] and worker.lost_runs == {"j1"}
        assert "could not clean up the run of job j1" in caplog.text

        # The release fails again before the worker takes the next job, and succeeds at a poll of that job.
        assert worker.run_once()
        assert queue.read(JOBS_QUEUE, "j2").state == "finished"
        assert released == ["j1"] * 3 and not worker.lost_runs
    finally:
        worker.stop()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("max_attempts", "has_run_scope", "state", "expected"),
    [(1, True, "failed", ["j1"]), (1, False, "failed", ["j1"]), (2, True, "finished", [])],
)
def test_a_queue_outage_keeps_the_finished_run_until_no_attempt_can_use_it(
    tmp_path, monkeypatch, max_attempts, has_run_scope, state, expected
):
    """The queue records neither the success nor the failure of the attempt, which ends when its lease expires."""
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.max_attempts[JOBS_QUEUE] = max_attempts
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    component = StepComponent(tmp_path / "jobs")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        registered_backends(tmp_path / "artifacts"),
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.02,
    )
    if not has_run_scope:
        worker.run_scope = None
    released: list[str] = []
    monkeypatch.setattr(component, "release_job_resources", released.append)
    try:
        with monkeypatch.context() as outage:

            def lose_the_queue(*arguments, **options):
                for operation in ("fail", "read", "locked_item"):
                    outage.setattr(queue, operation, Mock(side_effect=OSError(f"no answer to {operation}")))
                raise OSError("no answer to finish")

            outage.setattr(queue, "finish", lose_the_queue)
            # The check of the run fails too, and does not replace the error of the queue.
            with pytest.raises(OSError, match="no answer to fail"):
                worker.run_once()
        # The attempt still holds the item, so the worker keeps the run.
        worker.check_lost_runs()
        assert queue.read(JOBS_QUEUE, "j1").state == "running" and not released

        assert queue.maintenance.requeue_expired(now=time.time() + 60)
        assert worker.run_once() == (state == "finished")
        assert queue.read(JOBS_QUEUE, "j1").state == state
        worker.check_lost_runs()
        assert released == expected and not worker.lost_runs
        assert component.status("j1").state == "finished"
    finally:
        worker.stop()


@pytest.mark.unit
@pytest.mark.parametrize("is_adopted", [False, True])
def test_a_job_that_is_retried_just_before_the_worker_locks_its_row_runs_on(tmp_path, monkeypatch, is_adopted):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    component = HeldSteps(tmp_path / "jobs")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        registered_backends(tmp_path / "artifacts"),
        checks=ACCEPT_ALL,
        worker_id="training",
    )
    released: list[str] = []
    monkeypatch.setattr(component, "release_job_resources", released.append)
    locked_item = queue.locked_item

    @contextmanager
    def retry_then_lock(queue_name: str, item_id: str) -> Iterator[WorkItem | None]:
        monkeypatch.setattr(queue, "locked_item", locked_item)
        assert queue.retry(JOBS_QUEUE, "j1").state == "queued"
        if is_adopted:
            # Another service shares the jobs directory, and so the run.
            assert queue.take(JOBS_QUEUE, "other", [job_kind("steps")], run_scope=component.run_scope) is not None
        with locked_item(queue_name, item_id) as current:
            yield current

    try:
        lost = queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope)
        component.submit(job("j1"))
        queue.cancel(JOBS_QUEUE, "j1", "cancelled")
        monkeypatch.setattr(queue, "locked_item", retry_then_lock)
        worker.check_lost_runs(lost)
        assert queue.read(JOBS_QUEUE, "j1").state == ("assigned" if is_adopted else "queued")
        assert component.status("j1").state == "running" and not released and worker.lost_runs == {"j1"}

        queue.cancel(JOBS_QUEUE, "j1", "cancelled")
        worker.check_lost_runs()
        assert component.status("j1").error == "cancelled" and released == ["j1"] and not worker.lost_runs
    finally:
        component.release.set()
        worker.stop()


@pytest.mark.unit
def test_cancel_during_the_first_record_upload_discards_its_files(tmp_path, monkeypatch):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    backends = registered_backends(tmp_path / "artifacts")
    backend = backends("s")
    store = backend.contents.store
    component = StepComponent(tmp_path / "jobs")
    # Let the component finish before the worker first polls it, so no checkpoint has been published.
    submit = component.submit

    def submit_and_finish(job):
        submit(job)
        wait_for(lambda: component.status(job.job_id), "finished")

    def store_and_cancel(name, directory):
        store(name, directory)
        if name == job_records_content("j1"):
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")

    monkeypatch.setattr(backend.contents, "store", store_and_cancel)
    monkeypatch.setattr(component, "submit", submit_and_finish)
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="first",
    )
    try:
        assert worker.run_once()
        assert queue.read(JOBS_QUEUE, "j1").error == "cancelled"
        with pytest.raises(ArtifactError):
            backend.contents.materialize(job_records_content("j1"))
    finally:
        worker.stop()


@pytest.mark.unit
@pytest.mark.parametrize("failed_release_count", [0, 1])
def test_the_worker_checks_each_checkpoint_before_it_stores_it_and_a_refusal_fails_the_job(
    tmp_path, monkeypatch, failed_release_count
):
    """The training service runs the scenario's check on the checkpoint's own directory, so no other process
    fetches a checkpoint to check it. A refused checkpoint is not stored, and its job fails for good with the
    check's message; the job's earlier checkpoint stays recorded, and so do the job's record files. The component
    releases the cancelled job while the worker holds no lock. A release that fails changes neither the job's error
    nor its records, and a later check runs it again."""
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = registered_backends(tmp_path / "artifacts")
    queue.append(
        NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(replace(job("j1"), component="w")).to_json())
    )
    checks = RefuseSecondStep()
    # The job still runs when its second checkpoint is refused, so it has not stored its records yet.
    component = HeldSteps(tmp_path / "jobs")
    worker = TrainingJobWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
        backends,
        checks=checks,
        worker_id="training-1",
        poll_seconds=0.02,
    )
    locked = noted_row_locks(monkeypatch, queue)
    released: list[tuple[str, str | None, bool]] = []

    def release_job_resources(job_id: str) -> None:
        released.append((job_id, component.status(job_id).error, bool(locked) or worker.lost_runs_lock.locked()))
        if len(released) <= failed_release_count:
            raise OSError("the driver did not stop")

    monkeypatch.setattr(component, "release_job_resources", release_job_resources)
    assert worker.run_once()
    assert released == [("j1", "cancelled", False)]
    item = queue.read(JOBS_QUEUE, "j1")
    assert item.state == "failed"
    assert item.error == "the scenario's check refused checkpoint 2 of job j1: the weights of step 2 are refused"
    (entry,) = item.progress
    assert entry["step"] == 1
    assert item.metadata[STORED_CONTENT_KEY] == [entry["content"]]
    assert checks.seen == [("s", "w"), ("s", "w")]
    with pytest.raises(ArtifactError):
        backends("s").contents.materialize(
            checkpoint_content("j1", 2, attempt=item.attempt_count, created_sequence=item.created_sequence)
        )
    records = backends("s").contents.materialize(job_records_content("j1"))
    assert (records / "weights.txt").read_text() == "step 1"
    # The next check releases the run only if the first release failed.
    assert not worker.run_once()
    assert released == [("j1", "cancelled", False)] * (failed_release_count + 1) and not worker.lost_runs
    component.release.set()
    worker.stop()


@pytest.mark.unit
def test_control_reads_a_jobs_progress_and_records_from_the_store_and_asks_for_an_archive(tmp_path):
    """Control reads no directory of the training service: the worker copies the running job's progress into the
    job's item and stores the ended job's record files, and the training service archives its own directories."""
    queue = memory_coordination(lease_seconds=30).work_queue
    component = HeldSteps(tmp_path / "jobs")
    component.progress["j1"] = {"phase": "proposing"}
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    backends = registered_backends(tmp_path / "artifacts")
    view = JobQueueComponent(StepFacts(), queue)
    seen: list[Mapping[str, Any] | None] = []
    status = component.status

    def status_and_look(job_id: str) -> JobStatus:
        # What control reads while the job runs, after the worker's first look at the job.
        progress = view.job_progress(job_id)
        seen.append(progress)
        if progress is not None:
            component.release.set()
        return status(job_id)

    component.status = status_and_look
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    worker = TrainingJobWorker(
        component, queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1", poll_seconds=0.02
    )
    assert view.job_progress("j1") is None
    assert worker.run_once()
    assert queue.read(JOBS_QUEUE, "j1").state == "finished"
    assert {"phase": "proposing"} in seen
    # The ended job reports no progress, and its record files are stored content.
    assert view.job_progress("j1") is None
    records = backends("s").contents.materialize(job_records_content("j1"))
    assert (records / "weights.txt").read_text() == "step 1"

    # A deleted scenario: control only asks, however long the training service was away.
    view.archive_scenario("s")
    (asked,) = queue.items(CHECKS_QUEUE)
    assert (asked.scenario, asked.payload) == ("s", {"check": "archive"}) and component.archived == []
    checks = TrainingCheckWorker(component, queue, data_store, None, worker_id="checks-1")
    assert checks.run_once()
    assert component.archived == ["s"] and queue.read(CHECKS_QUEUE, asked.id).state == "finished"
    worker.stop()


@pytest.mark.unit
def test_an_archive_waits_while_the_scenario_is_busy_and_fails_after_another_error(tmp_path, monkeypatch):
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    view = JobQueueComponent(StepFacts(), queue)
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    checks = TrainingCheckWorker(component, queue, data_store, None, worker_id="checks-1")
    archive = component.archive_scenario
    errors = {"busy": ItemDeferredError("another service trains"), "broken": RuntimeError("the disk is full")}

    def archive_or_raise(scenario: str) -> None:
        if scenario in errors:
            raise errors[scenario]
        archive(scenario)

    component.archive_scenario = archive_or_raise
    clock = {"wall": time.time()}
    monkeypatch.setattr(time, "time", lambda: clock["wall"])
    attempts = queue.attempts_allowed(CHECKS_QUEUE)
    view.archive_scenario("busy")
    for count in range(1, attempts + 2):
        clock["wall"] += checks.max_deferral_seconds
        assert checks.run_once()
        waiting = queue.read(CHECKS_QUEUE, archive_item_id("busy", "steps"))
        assert (waiting.state, waiting.error) == ("queued", "another service trains")
        assert waiting.deferred_attempt_count == count and queue.has_attempts_left(waiting)
        assert waiting.available_at == clock["wall"] + checks.first_deferral_seconds * 2 ** (count - 1)

    # The archive of another scenario runs meanwhile, and an error that is no wait uses its attempts.
    view.archive_scenario("broken")
    for _ in range(attempts):
        assert checks.run_once()
    failed = queue.read(CHECKS_QUEUE, archive_item_id("broken", "steps"))
    assert (failed.state, failed.error) == ("failed", "RuntimeError: the disk is full")
    assert not checks.run_once() and component.archived == []

    errors.clear()
    clock["wall"] = waiting.available_at
    assert checks.run_once()
    assert component.archived == ["busy"] and queue.read(CHECKS_QUEUE, waiting.id).state == "finished"
    component.close()


@pytest.mark.unit
def test_the_sweep_discards_the_stored_checkpoints_of_an_ended_job_that_no_commit_took(worked):
    queue, _component, worker = worked
    backend = worker.backends("s")
    view = JobQueueComponent(StepFacts(), queue)
    contents = []
    for job_id in ("j1", "j2"):
        submit(view, job(job_id))
        status = wait_for(lambda job_id=job_id: view.status(job_id), "finished")
        contents.extend(checkpoint.content for checkpoint in status.checkpoints)
    ended_at = queue.read(JOBS_QUEUE, "j2").ended_at
    # A commit took and discarded one checkpoint. The trainer got a new start, so nobody commits the others.
    backend.contents.discard(contents[0])
    assert discard_ended_content(queue, worker.backends, ended_before=0.0, give_up_before=0.0) == ()
    assert backend.contents.materialize(contents[1]).is_dir()
    assert discard_ended_content(queue, worker.backends, ended_before=ended_at + 1, give_up_before=0.0) == ()
    for name in contents:
        with pytest.raises(ArtifactError):
            backend.contents.materialize(name)


@pytest.mark.integration
@pytest.mark.parametrize(
    "deleted",
    [
        "before the worker takes the job",
        "while the worker stores",
        "and its clone went under the store",
        "while a different scenario reuses the ID",
    ],
)
def test_a_job_of_a_deleted_scenario_does_not_run_on_and_leaves_no_content(
    deleted: str, tmp_path: Path, fake_git_lfs: None
) -> None:
    """The delete of a scenario cancels the jobs that it finds in the queue, and the cycle that added a job after
    that look cancels it when it returns. Here the cycle's process stopped in between, so the job stays queued
    after the delete. The worker finds no registration of the scenario, when it takes the job or after it stored
    for a delete that ended meanwhile: it cancels the job, which records nothing, and discards what it stored."""
    remote = tmp_path / "artifacts.git"
    control = GitLFSRepositoryBackend.factory(remote, work_dir=tmp_path / "control", cache_dir=tmp_path / "c-cache")
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    control("s").register(Artifact.local(root), metadata={})

    class DeletedWhileStoring(GitLFSRepositoryBackend):
        """The delete ends while the worker stores the job's first content."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.contents = DeletedWhileStoringContents(self.contents.workspace)

    class DeletedWhileStoringContents(GitLFSContents):
        def store(self, name: str, directory: Path) -> None:
            if deleted == "and its clone went under the store":
                control.archive_registration("s")
                queue.cancel(JOBS_QUEUE, "j1", SCENARIO_DELETED_ERROR)
                # The push comes after control's discard. Then another service with this work directory removes the
                # clone, which this process still has a backend for. So the next command of the store fails, and the Git
                # LFS program made a directory again.
                super().store(name, directory)
                remove_workspace(self.workspace.work_dir)
                (self.workspace.clone_dir / ".git" / "lfs" / "tmp").mkdir(parents=True)
                raise ArtifactPublicationError("command failed: git reset")
            super().store(name, directory)
            if control.has_registration("s"):
                control.archive_registration("s")
                if deleted == "while a different scenario reuses the ID":
                    queue.cancel(JOBS_QUEUE, "j1", SCENARIO_DELETED_ERROR)
                    queue.maintenance.delete_final(finished_before=time.time() + 1)
                    control("other").register(Artifact.local(root), metadata={})
                    new_job = replace(job("j1"), scenario="other")
                    queue.append(
                        NewWork(JOBS_QUEUE, "j1", "other", job_kind("steps"), JobPayload.of(new_job).to_json())
                    )

    backend_type = GitLFSRepositoryBackend if deleted.startswith("before") else DeletedWhileStoring
    backends = backend_type.factory(remote, work_dir=tmp_path / "training", cache_dir=tmp_path / "t-cache")
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    if deleted.startswith("before"):
        control.archive_registration("s")
    worker = TrainingJobWorker(
        component, queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1", poll_seconds=0.02
    )
    assert worker.run_once()

    item = queue.read(JOBS_QUEUE, "j1")
    if deleted == "while a different scenario reuses the ID":
        assert (item.scenario, item.state, item.error) == ("other", "queued", None)
    else:
        assert (item.state, item.error, item.progress) == ("failed", SCENARIO_DELETED_ERROR, ())
    assert (
        "/contents/"
        not in subprocess.run(["git", "--git-dir", str(remote), "show-ref"], capture_output=True, text=True).stdout
    )
    if deleted != "while a different scenario reuses the ID":
        assert backends.local_scenarios() == ()
    if deleted.startswith("before"):
        # The component never got the job.
        with pytest.raises(KeyError):
            component.status("j1")
    worker.stop()
    if deleted == "while a different scenario reuses the ID":
        replacement = TrainingJobWorker(
            StepComponent(tmp_path / "replacement"),
            queue,
            data_store,
            backends,
            checks=ACCEPT_ALL,
            worker_id="replacement",
            poll_seconds=0.02,
        )
        try:
            assert replacement.run_once()
            assert queue.read(JOBS_QUEUE, "j1").state == "finished"
        finally:
            replacement.stop()


@pytest.mark.integration
def test_a_discard_that_fails_leaves_no_clone_of_the_deleted_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_git_lfs: None
) -> None:
    backends = GitLFSRepositoryBackend.factory(
        tmp_path / "artifacts.git", work_dir=tmp_path / "training", cache_dir=tmp_path / "cache"
    )
    root = tmp_path / "root"
    root.mkdir()
    (root / "config.json").write_text("{}")
    backends("s").register(Artifact.local(root), metadata={})
    backends.archive_registration("s")

    def fails(contents: GitLFSContents) -> None:
        raise ArtifactPublicationError("command failed: git push")

    monkeypatch.setattr(GitLFSContents, "discard_all", fails)
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    worker = TrainingJobWorker(
        StepComponent(tmp_path / "jobs"), queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1"
    )
    item = queue.take(JOBS_QUEUE, "training-1", [job_kind("steps")])
    assert item is not None
    with pytest.raises(ArtifactPublicationError, match="git push"):
        worker.refuses_deleted_scenario(item)
    worker.stop()
    assert backends.local_scenarios() == ()


@pytest.mark.unit
@pytest.mark.parametrize("is_reachable", [True, False], ids=("scenario exists", "artifact store away"))
def test_a_job_fails_with_the_error_of_its_store(
    is_reachable: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backends = registered_backends(tmp_path / "artifacts")

    def fails(*_: object) -> None:
        if not is_reachable:
            monkeypatch.setattr(backends, "has_archived_registration", lookup_fails)
        raise ArtifactPublicationError("command failed: git push")

    def lookup_fails(scenario: str) -> bool:
        raise ArtifactPublicationError("command failed: git ls-remote")

    monkeypatch.setattr(backends("s").contents, "store", fails)
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    worker = TrainingJobWorker(
        StepComponent(tmp_path / "jobs"),
        queue,
        data_store,
        backends,
        checks=ACCEPT_ALL,
        worker_id="training-1",
        poll_seconds=0.02,
    )
    try:
        assert worker.run_once()
    finally:
        worker.stop()
    assert "git push" in str(queue.read(JOBS_QUEUE, "j1").error)
    assert backends.has_registration("s")


class LosingQueue:
    """The work queue of a worker that loses its job between the store of a checkpoint and its record."""

    def __init__(self, queue) -> None:
        self.queue = queue

    def __getattr__(self, name: str):
        return getattr(self.queue, name)

    def append_progress(self, queue, item_id, worker_id, entry, *, number, claim):
        self.queue.cancel(queue, item_id, "cancelled")
        raise WorkLeaseLostError(f"job {item_id} is no longer held by {worker_id}")


@pytest.mark.unit
def test_content_that_a_worker_stored_and_could_not_record_goes_with_the_jobs_item(tmp_path):
    """The item names the content before the worker stores it, so the sweep finds content that no progress entry
    names: of a job that was cancelled while the worker stored its checkpoint."""
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = registered_backends(tmp_path / "artifacts")
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    worker = TrainingJobWorker(
        StepComponent(tmp_path / "jobs"),
        LosingQueue(queue),
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="training-1",
        poll_seconds=0.02,
    )
    assert worker.run_once()
    item = queue.read(JOBS_QUEUE, "j1")
    assert (item.state, item.progress) == ("failed", ())
    (content,) = item.metadata[STORED_CONTENT_KEY]
    # The worker discarded what it could not record.
    with pytest.raises(ArtifactError):
        backends("s").contents.materialize(content)
    # A worker that stopped hard between the store and the record discards nothing: the sweep finds the name.
    files = tmp_path / "files"
    files.mkdir()
    backends("s").contents.store(content, files)
    assert discard_ended_content(queue, backends, ended_before=item.ended_at + 1, give_up_before=0.0) == ()
    with pytest.raises(ArtifactError):
        backends("s").contents.materialize(content)
    worker.stop()


class FailingBackends(TestArtifactBackend):
    """Opens the artifact stores of ``backends``, and raises for the scenario ``down``, as a plugin's backend can
    raise any error."""

    def __init__(self, backends: ArtifactBackend) -> None:
        super().__init__()
        self.backends = backends
        self.down = True

    def __call__(self, scenario: str):
        if scenario == "down" and self.down:
            raise ConnectionError("the artifact store did not answer")
        return super().__call__(scenario)

    def build_backend(self, scenario: str):
        return self.backends(scenario)


@pytest.mark.unit
def test_a_job_item_stays_until_its_content_is_discarded_and_does_not_stop_the_sweep_of_the_others(
    tmp_path, monkeypatch
):
    queue = memory_coordination(lease_seconds=30).work_queue
    stores = registered_backends(tmp_path / "artifacts")
    backends = FailingBackends(stores)
    files = tmp_path / "files"
    files.mkdir()
    monkeypatch.setattr(queue.database, "current_time", lambda: 1000.0)
    for scenario, job_id in (("down", "a"), ("up", "b")):
        stores(scenario).contents.store(f"{job_id}:1", files)
        queue.append(
            NewWork(JOBS_QUEUE, job_id, scenario, job_kind("steps"), JobPayload.of(job(job_id)).to_json()), now=0
        )
        queue.write_metadata(JOBS_QUEUE, job_id, STORED_CONTENT_KEY, [f"{job_id}:1"])
        queue.cancel(JOBS_QUEUE, job_id, "cancelled")
    queue.append(NewWork(CHECKS_QUEUE, "other", "up", "training_check:steps", {"check": "archive"}), now=0)
    queue.cancel(CHECKS_QUEUE, "other", "cancelled")
    ended_times = [
        item.ended_at
        for item in (queue.read(JOBS_QUEUE, "a"), queue.read(JOBS_QUEUE, "b"), queue.read(CHECKS_QUEUE, "other"))
    ]
    assert all(ended is not None for ended in ended_times)
    ended_at = max(ended for ended in ended_times if ended is not None)
    sweeper = EndedWorkSweeper(queue, backends, retention_seconds=100.0)

    def sweep(now: float) -> int:
        monkeypatch.setattr(queue.database, "current_time", lambda: now)
        return sweeper.sweep()

    # The store of one scenario is down: its item stays with the names, and every other ended item goes.
    assert sweep(ended_at + 101) == 2
    assert [item.id for item in queue.items(JOBS_QUEUE)] == ["a"] and not queue.items(CHECKS_QUEUE)
    with pytest.raises(ArtifactError):
        stores("up").contents.materialize("b:1")
    # The next sweep after the store is back discards the content and deletes the item.
    backends.down = False
    assert sweep(ended_at + 102) == 1 and not queue.items(JOBS_QUEUE)
    with pytest.raises(ArtifactError):
        stores("down").contents.materialize("a:1")

    # A store that never comes back: the item goes after one more retention time, so no item lives forever.
    backends.down = True
    queue.append(NewWork(JOBS_QUEUE, "c", "down", job_kind("steps"), JobPayload.of(job("c")).to_json()), now=0)
    queue.write_metadata(JOBS_QUEUE, "c", STORED_CONTENT_KEY, ["c:1"])
    queue.cancel(JOBS_QUEUE, "c", "cancelled")
    ended_at = queue.read(JOBS_QUEUE, "c").ended_at
    assert sweep(ended_at + 101) == 0 and sweep(ended_at + 201) == 1


@pytest.mark.unit
def test_the_sweep_deletes_the_ended_items_of_a_queue_that_this_reef_does_not_have():
    """An earlier Reef left them. An item that has not ended stays, and nothing reads it."""
    queue = memory_coordination(lease_seconds=600).work_queue
    for item_id in ("ended", "waits"):
        queue.append(NewWork("samples", item_id, "math", "record_selection", {}), now=0)
    queue.cancel("samples", "ended", "cancelled")
    ended_at = queue.read("samples", "ended").ended_at
    queue.database.current_time = lambda: ended_at + 101
    sweeper = EndedWorkSweeper(queue, InMemoryRepositoryBackend.factory(), retention_seconds=100.0)
    assert sweeper.sweep() == 1
    assert [item.id for item in queue.items("samples")] == ["waits"]


@pytest.mark.unit
def test_the_sweep_keeps_the_ended_job_of_a_request_that_no_commit_consumed(tmp_path, monkeypatch):
    """Control can still record the job of a pending request, so its item and its stored checkpoint stay."""
    stores = registered_backends(tmp_path / "artifacts")
    queue = memory_coordination(lease_seconds=30).work_queue
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights").write_text("trained", encoding="utf-8")
    for name in ("pending", "recorded"):
        stores("s").contents.store(f"{name}:1", checkpoint)
        queue.append(request_work("s", TrainingRequest("train", "", "", id=name)), now=0)
        payload = JobPayload.of(job(f"job-{name}"), JobRequestSummary(name, "train"))
        queue.append(NewWork(JOBS_QUEUE, f"job-{name}", "s", job_kind("steps"), payload.to_json()), now=0)
        queue.write_metadata(JOBS_QUEUE, f"job-{name}", STORED_CONTENT_KEY, [f"{name}:1"])
        queue.cancel(JOBS_QUEUE, f"job-{name}", "ended")
    queue.cancel(TRAINING_REQUESTS_QUEUE, "recorded", "consumed")
    ended_at = queue.read(JOBS_QUEUE, "job-recorded").ended_at
    sweeper = EndedWorkSweeper(queue, stores, retention_seconds=100.0)
    monkeypatch.setattr(queue.database, "current_time", lambda: ended_at + 1000)
    sweeper.sweep()
    assert [item.id for item in queue.items(JOBS_QUEUE)] == ["job-pending"]
    assert stores("s").contents.materialize("pending:1").is_dir()
    with pytest.raises(ArtifactError):
        stores("s").contents.materialize("recorded:1")

    queue.cancel(TRAINING_REQUESTS_QUEUE, "pending", "consumed")
    sweeper.sweep()
    assert not queue.items(JOBS_QUEUE)


class UnansweringMaintenance:
    """The queue maintenance of a sweep whose store fails when it deletes the ended items."""

    def delete_final(self, *, finished_before, keep):
        raise ConnectionError("the store did not answer")


class UnansweringQueue:
    """The work queue of a sweep whose store fails when it deletes the ended items."""

    def __init__(self, queue) -> None:
        self.queue = queue
        self.maintenance = UnansweringMaintenance()

    def __getattr__(self, name: str):
        return getattr(self.queue, name)


@pytest.mark.unit
@pytest.mark.parametrize("store", ["answers", "fails"])
def test_each_sweep_frees_the_storage_of_discarded_content(store, tmp_path):
    """A discard deletes only the content's name; control's sweep frees its files, also when the items stay."""
    reclaimed = []

    class ReclaimingBackends(FailingBackends):
        def reclaim_discarded(self) -> None:
            reclaimed.append(True)

    queue = memory_coordination(lease_seconds=30).work_queue
    sweeper = EndedWorkSweeper(
        queue if store == "answers" else UnansweringQueue(queue),
        ReclaimingBackends(registered_backends(tmp_path / "artifacts")),
        retention_seconds=100.0,
    )
    assert sweeper.sweep() == 0
    assert reclaimed == [True]


@pytest.mark.unit
def test_a_job_check_of_a_scenario_waits_for_the_archive_of_the_scenario_before_it(tmp_path):
    """An archive never moves the directory of a scenario that was created again under the name: the queue gives
    the checks and the archives of one scenario out one at a time, in order, to whichever worker asks."""
    queue = memory_coordination(lease_seconds=30).work_queue
    view = JobQueueComponent(StepFacts(), queue)
    view.archive_scenario("s")
    # The scenario exists again, and its first job asks for its check.
    with pytest.raises(JobCheckPendingError):
        view.submit(job("j1"))
    archive, check = queue.items(CHECKS_QUEUE)
    assert archive.serial_key == check.serial_key == "scenario:s"
    # Another training service instance asks for work while the first holds the archive: it gets no check.
    assert queue.take(CHECKS_QUEUE, "instance-1", ["training_check:steps"]).id == archive.id
    assert queue.take(CHECKS_QUEUE, "instance-2", ["training_check:steps"]) is None
    queue.start(CHECKS_QUEUE, archive.id, "instance-1")
    queue.finish(CHECKS_QUEUE, archive.id, "instance-1", {"refusal": None})
    assert queue.take(CHECKS_QUEUE, "instance-2", ["training_check:steps"]).id == check.id


@pytest.mark.unit
def test_the_sweep_opens_no_artifact_store_for_a_job_that_stored_nothing(tmp_path):
    class NoStore(TestArtifactBackend):
        def build_backend(self, scenario: str):
            raise AssertionError("a job with no stored content needs no artifact store")

    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()), now=0)
    queue.cancel(JOBS_QUEUE, "j1", "cancelled")
    ended_at = queue.read(JOBS_QUEUE, "j1").ended_at
    assert discard_ended_content(queue, NoStore(), ended_before=ended_at + 1, give_up_before=0.0) == ()


@pytest.mark.unit
def test_a_listed_job_carries_its_parameters_request_data_and_times(tmp_path):
    queue = memory_coordination(lease_seconds=300).work_queue
    request = TrainingRequest("prefer tests", "session-1", "artifact-1", id="r1", parameters={"learning_rate": 1e-5})
    sample = policy_trajectory("s-j1", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
    data = JobData("s:request:r1", (sample, sample), request=request)
    parameters = {"objective": "sft", "learning_rate": 1e-5}
    instructed = TrainingJob("j1", "steps", "steps:base", job_data_ref(data), parameters, scenario="s")
    summary = JobRequestSummary("r1", "prefer tests", {"learning_rate": 1e-5})
    queue.append(
        NewWork(
            JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(instructed, summary).to_json(), serial_key="s"
        ),
        now=0,
    )

    queued = job_json(queue.read(JOBS_QUEUE, "j1"))
    assert queued["parameters"] == parameters
    assert (queued["sample_count"], queued["sample_kind"]) == (2, "trajectory")
    assert queued["request"] == {"id": "r1", "text": "prefer tests", "parameters": {"learning_rate": 1e-5}}
    assert (queued["created_at"], queued["started_at"], queued["ended_at"]) == (
        "1970-01-01T00:00:00+00:00",
        None,
        None,
    )
    assert queued["experiment"] is None

    queue.take(JOBS_QUEUE, "training-1", [job_kind("steps")], now=60)
    running = job_json(queue.start(JOBS_QUEUE, "j1", "training-1", now=61))
    assert (running["started_at"], running["ended_at"]) == ("1970-01-01T00:01:00+00:00", None)
    queue.finish(JOBS_QUEUE, "j1", "training-1", {"state": "finished", "metrics": {}}, now=90.5)
    (ended,) = scenario_jobs(queue, "s")
    assert (ended["state"], ended["ended_at"]) == ("finished", "1970-01-01T00:01:30.500000+00:00")

    # A job of the auto mode has no request; a task job names its kind, and an empty job has none.
    automatic = TrainingJob(
        "j2", "steps", "steps:base", job_data_ref(JobData("s:data:1", (TaskSample(tmp_path),))), {}, scenario="s"
    )
    empty = TrainingJob("j3", "steps", "steps:base", job_data_ref(JobData("s:data:2")), {}, scenario="s")
    for value in (automatic, empty):
        queue.append(
            NewWork(JOBS_QUEUE, value.job_id, "s", job_kind("steps"), JobPayload.of(value).to_json(), serial_key="s")
        )
    listed = {listed_job["id"]: listed_job for listed_job in scenario_jobs(queue, "s")}
    assert "sources" not in listed["j2"]
    assert "sources" not in queued
    assert (listed["j2"]["request"], listed["j2"]["sample_kind"], listed["j2"]["parameters"]) == (None, "task", {})
    assert (listed["j3"]["sample_count"], listed["j3"]["sample_kind"]) == (0, None)


class RunTracker(ExperimentTracker):
    """Records events and has the run ``run-<scenario>`` open for every context, or no run with ``open_run`` false."""

    def __init__(self, *, open_run: bool = True) -> None:
        self.open_run = open_run
        self.events: list[TrainingExperimentEvent] = []

    def experiment_run(self, context):
        if not self.open_run:
            return None
        run_id = f"run-{context.scenario}"
        return ExperimentRun("wandb", "reef", run_id, "team", f"https://wandb.ai/team/reef/runs/{run_id}")

    def record(self, event):
        self.events.append(event)


def job_event(job_id: str | None) -> TrainingExperimentEvent:
    ref = SnapshotRef(revision="r1", parent_revision=None)
    context = TrainingExperimentContext(
        scenario="s", recipe="recipe", commit_number=1, source_artifacts=ArtifactSelection({"weights": ref.revision})
    )
    return TrainingExperimentEvent(context, context.source_artifacts, {}, "committed", training_job_id=job_id)


@pytest.mark.unit
def test_control_writes_the_run_that_records_a_job_into_the_jobs_item():
    queue = memory_coordination().work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json(), serial_key="s"))
    tracker = RunTracker()
    recorder = JobExperimentRecorder(tracker, queue)
    recorder.record(job_event("j1"))
    recorder.record(job_event(None))  # a step without a job writes nothing
    recorder.record(job_event("not-a-queued-job"))  # nor does a job that the queue does not hold
    assert len(tracker.events) == 3

    (listed,) = scenario_jobs(queue, "s")
    assert listed["experiment"] == {
        "tracker": "wandb",
        "project": "reef",
        "entity": "team",
        "run_id": "run-s",
        "url": "https://wandb.ai/team/reef/runs/run-s",
    }
    # The run of every later commit of the job is the same, so the item does not change again.
    sequence = queue.read(JOBS_QUEUE, "j1").changed_sequence
    recorder.record(job_event("j1"))
    assert queue.read(JOBS_QUEUE, "j1").changed_sequence == sequence

    with pytest.raises(TypeError):
        JobExperimentRecorder(recorder, queue)


@pytest.mark.unit
def test_a_job_has_no_experiment_when_the_tracker_has_no_run():
    queue = memory_coordination().work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json(), serial_key="s"))
    JobExperimentRecorder(RunTracker(open_run=False), queue).record(job_event("j1"))
    JobExperimentRecorder(ExperimentTracker(), queue).record(job_event("j1"))
    assert scenario_jobs(queue, "s")[0]["experiment"] is None


@pytest.mark.unit
def test_the_job_of_a_request_that_was_cancelled_meanwhile_is_cancelled_when_it_is_queued(worked):
    queue, _component, worker = worked
    # The jobs stay queued: only the checks are answered.
    worker.stop()
    requests = ScenarioTrainingRequests(queue, "s")
    view = JobQueueComponent(StepFacts(), queue)
    sample = policy_trajectory("s-j", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")

    def request_job(job_id: str, request_id: str) -> TrainingJob:
        request = TrainingRequest("prefer tests", "session-1", "artifact-1", id=request_id)
        requests.file(request)
        data = JobData(f"s:request:{request_id}", (sample,), request=request)
        return TrainingJob(job_id, "steps", "steps:base", job_data_ref(data), {}, scenario="s", request_id=request_id)

    # The client cancelled the request while control built the data of its job.
    late = request_job("late", "r1")
    assert requests.cancel("r1") is not None and requests.failures() == {"r1": REQUEST_CANCELLED_ERROR}
    submit(view, late)
    assert (view.status("late").state, view.status("late").error) == ("failed", REQUEST_CANCELLED_ERROR)

    # A cancel of the jobs of a request leaves the jobs of other requests and the jobs without a request.
    submit(view, request_job("kept", "r2"))
    submit(view, job("automatic"))
    assert cancel_request_jobs(queue, "s", "missing") is None
    assert cancel_request_jobs(queue, "s", "r1")["id"] == "late"
    assert [view.status(job_id).state for job_id in ("kept", "automatic")] == ["running", "running"]
    assert cancel_request_jobs(queue, "s", "r2")["error"] == REQUEST_CANCELLED_ERROR
    assert requests.cancel("missing") is None


@pytest.mark.unit
@settings(max_examples=9, deadline=None)
@given(st.sampled_from(["queued", "assigned", "running"]), st.integers(2, 10000))
@example("queued", 2)
@example("running", 50)
def test_open_jobs_survive_a_sweep_after_the_directory_ttl(state, age):
    with (
        TemporaryDirectory() as root,
        closing(memory_coordination()) as coordination,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(Path(root), files, job_directory_ttl_seconds=1)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        clock = time.time()
        patch.setattr(time, "time", lambda: clock)
        queue = coordination.work_queue
        patch.setattr(data_module, "TASK_FILES_TTL_SECONDS", 0.0)
        task = Path(root) / "sample"
        task.mkdir()
        (item,) = store.create("owner", [NewItem("sample", task, {"kind": "task"})])
        task_path = store.task_path(item)
        sample = TaskSample(task_path, files=store.item_task_files(item))
        data = store.job_directories.write(JobData("data", (sample,)))
        payload = JobPayload.of(replace(job("j"), data=data))
        queue.append(NewWork(JOBS_QUEUE, "j", "s", job_kind("steps"), payload.to_json()))
        if state != "queued":
            queue.take(JOBS_QUEUE, "w", [job_kind("steps")])
        if state == "running":
            queue.start(JOBS_QUEUE, "j", "w")
        directory = data.path
        assert store.delete("owner", "sample")
        assert store.deleted_items.purge("owner", "sample")
        clock += age
        maintain_training_data(store, queue)
        assert data.read().data_id == "data"
        assert task_path.is_dir()
        queue.cancel(JOBS_QUEUE, "j", "stopped")
        if not queue.read(JOBS_QUEUE, "j").final:
            queue.finish(JOBS_QUEUE, "j", "w", {"metrics": {}})
        clock += age
        maintain_training_data(store, queue)
        assert not directory.exists()
        assert not task_path.exists()


@pytest.mark.unit
@settings(max_examples=6, deadline=None)
@given(delay=st.integers(2, 10000), shared_key=st.booleans())
@example(delay=2, shared_key=False)
@example(delay=2, shared_key=True)
def test_an_open_job_cannot_expire_while_renewing_another_job(delay, shared_key):
    with (
        TemporaryDirectory() as root,
        closing(memory_coordination()) as coordination,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(Path(root), files, job_directory_ttl_seconds=1)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        clock = time.time()
        patch.setattr(time, "time", lambda: clock)
        queue = coordination.work_queue
        sample = policy_trajectory("s-j", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
        directories = []
        for count, name in enumerate(("a", "b"), 1):
            data = store.job_directories.write(JobData(name, (sample,) * count))
            payload = JobPayload.of(replace(job(name), data=data))
            if shared_key:
                # Two ordered encodings may have the same canonical key but distinct directory leases.
                physical = payload.data.get("directory_key", data.key)
                payload = replace(payload, data={**payload.data, "key": "a" * 64, "directory_key": physical})
            queue.append(NewWork(JOBS_QUEUE, name, "s", job_kind("steps"), payload.to_json()))
            directories.append(data.path)
        stale = store.job_directories.write(JobData("stale", (sample,) * 3)).path
        clock += delay
        renew = store.job_directories.open

        def slow_renewal(reference):
            nonlocal clock
            clock += delay
            return renew(reference)

        patch.setattr(store.job_directories, "open", slow_renewal)
        maintain_training_data(store, queue)
        assert all(directory.is_dir() for directory in directories)
        assert not stale.exists()


@pytest.mark.unit
def test_the_unended_jobs_of_a_scenario_are_read_without_its_ended_jobs_and_cancelled_together(monkeypatch):
    queue = memory_coordination().work_queue
    payloads = {job_id: JobPayload.of(job(job_id)) for job_id in ("ended", "running", "queued", "elsewhere")}
    for job_id, payload in payloads.items():
        scenario = "other" if job_id == "elsewhere" else "s"
        queue.append(NewWork(JOBS_QUEUE, job_id, scenario, job_kind("steps"), payload.to_json()))
    kinds = [job_kind("steps")]
    queue.take(JOBS_QUEUE, "w", kinds)
    ended = queue.finish(JOBS_QUEUE, "ended", "w", {"metrics": {}})
    queue.take(JOBS_QUEUE, "w", kinds)
    assert queue.start(JOBS_QUEUE, "running", "w").state == "running"
    reads: list[tuple[str, dict[str, Any]]] = []
    original_items = queue.items

    def recorded_items(name, **filters):
        items = original_items(name, **filters)
        reads.extend((item.id, dict(item.payload)) for item in items)
        return items

    monkeypatch.setattr(queue, "items", recorded_items)
    assert [(item.id, payload) for item, payload in unended_jobs(queue, "s")] == [
        (job_id, payloads[job_id]) for job_id in ("running", "queued")
    ]
    assert [job_id for job_id, _payload in reads] == ["running", "queued"]

    reads.clear()
    assert cancel_scenario_jobs(queue, "s") == 2
    # The cancel needs the IDs only: it reads no payload.
    assert reads == [("running", {}), ("queued", {})]
    stored = queue.read_items(JOBS_QUEUE, ["running", "queued"])
    assert {(item.state, item.cancelled, item.error) for item in stored} == {("failed", True, SCENARIO_DELETED_ERROR)}
    assert queue.read(JOBS_QUEUE, "ended") == ended and queue.read(JOBS_QUEUE, "elsewhere").state == "queued"
    assert cancel_scenario_jobs(queue, "s") == 0


@pytest.mark.unit
def test_discard_ended_content_filters_final_states_without_payloads(tmp_path, monkeypatch):
    from reef.core.work.queue import FINAL_STATES

    queue = memory_coordination().work_queue
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    original_items = queue.items

    def recorded_items(*args, **kwargs):
        calls.append((args, kwargs))
        return original_items(*args, **kwargs)

    monkeypatch.setattr(queue, "items", recorded_items)
    backends = registered_backends(tmp_path / "artifacts")
    now = time.time()
    assert discard_ended_content(queue, backends, ended_before=now, give_up_before=now) == ()
    assert calls == [((JOBS_QUEUE,), {"states": FINAL_STATES, "payload": False})]


@pytest.mark.unit
@settings(max_examples=6, deadline=None)
@given(delay=st.integers(3, 10000), during_queue_read=st.booleans())
@example(delay=3, during_queue_read=True)
@example(delay=3, during_queue_read=False)
def test_a_job_queued_after_the_snapshot_survives_a_long_sweep(delay, during_queue_read):
    with (
        TemporaryDirectory() as root,
        closing(memory_coordination()) as coordination,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(Path(root), files, job_directory_ttl_seconds=2)) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        clock = time.time()
        patch.setattr(time, "time", lambda: clock)
        queue = coordination.work_queue
        sample = policy_trajectory("s-j", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")

        def submit(name, count):
            data = store.job_directories.write(JobData(name, (sample,) * count))
            payload = JobPayload.of(replace(job(name), data=data))
            queue.append(NewWork(JOBS_QUEUE, name, "s", job_kind("steps"), payload.to_json()))
            return data.path

        original = submit("original", 1)
        stale = store.job_directories.write(JobData("stale", (sample,) * 3)).path
        clock += delay
        arrivals = []
        owner, method = (queue, "items") if during_queue_read else (store.job_directories, "open")
        operation = getattr(owner, method)

        def slow_snapshot_or_renewal(*args, **kwargs):
            nonlocal clock
            result = operation(*args, **kwargs)
            if not arrivals:
                clock += 1
                arrivals.append(submit("late", 2))
                clock += delay
            return result

        patch.setattr(owner, method, slow_snapshot_or_renewal)
        maintain_training_data(store, queue)
        assert queue.read(JOBS_QUEUE, "late").state == "queued"
        assert arrivals[0].is_dir()
        assert original.is_dir()
        assert not stale.exists()
        queue.cancel(JOBS_QUEUE, "late", "stopped")
        clock += delay
        maintain_training_data(store, queue)
        assert not arrivals[0].exists()
        assert original.is_dir()

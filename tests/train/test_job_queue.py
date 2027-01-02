"""Training jobs through the jobs queue: control adds them, a training worker runs them on the component."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager, suppress
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactError, ArtifactPublicationError
from reef.artifact.backend import ArtifactBackend, StoredFiles
from reef.artifact.components import ComponentChecks, ScenarioComponents
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.git_lfs_clone import remove_workspace
from reef.artifact.git_lfs_contents import GitLFSContents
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
from reef.core.work.jobs import (
    CheckPayload,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    JobResult,
    StoredCheckpoint,
)
from reef.core.work.queue import FINAL_STATES, NewWork, WorkItem
from reef.core.work.training import (
    CHECKS_QUEUE,
    JOBS_QUEUE,
    RECORD_UPLOADS_KEY,
    STORED_CONTENT_KEY,
    ExperimentRun,
    job_kind,
    job_records_content,
)
from reef.core.work.training_requests import REQUEST_CANCELLED_ERROR, TRAINING_REQUESTS_QUEUE, request_work
from reef.execution.workers import ItemDeferredError, ItemFailedError
from reef.observability.base import ExperimentTracker, TrainingExperimentContext, TrainingExperimentEvent
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.protocol.training.modalities import TEXT_AND_IMAGES, TEXT_ONLY
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkRefusedError
from reef.storage.data import store as data_module
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import (
    JobCheckPendingError,
    JobDraft,
    RecoverableTrainingComponent,
    ScenarioRoot,
    SnapshotStart,
)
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
    resolved_job,
    scenario_jobs,
    unended_jobs,
)
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker, discard_ended_content
from tests.support.artifact_backend_plugin import TestArtifactBackend
from tests.support.coordination import memory_coordination
from tests.support.git_lfs import fake_git_lfs
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_for_value, wait_until
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

__all__ = ["fake_git_lfs"]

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


@pytest.mark.integration
@pytest.mark.parametrize("order", list(permutations((2, 4, 8))))
@pytest.mark.parametrize("terminal", ["running", "finished", "failed"])
@pytest.mark.parametrize("branch", [None, "branch"])
def test_each_checkpoint_is_committed_once_across_late_arrivals_replays_and_restarts(order, terminal, branch):
    queue = memory_coordination(lease_seconds=60).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    claim = queue.take(JOBS_QUEUE, "worker", [job_kind("steps")])
    view = JobQueueComponent(StepFacts(), queue)
    state = JobLoopState("base", (RunningJob("j1", "origin", train_from=branch),))
    entries = []
    published = []
    for number, step in enumerate(order):
        saved = SavedCheckpoint(step, f"path-{step}", None, {"loss": step}, frozenset({f"p{step}"}), f"stored-{step}")
        entries.append(StoredCheckpoint(saved).to_json())
        queue.append_progress(JOBS_QUEUE, "j1", "worker", entries[-1], number=number, claim=claim)
        if number == 2:
            # An identical replay and the terminal outcome can both arrive before control next polls.
            entries.append(entries[-1])
            queue.append_progress(JOBS_QUEUE, "j1", "worker", entries[-1], number=3, claim=claim)
            if terminal == "finished":
                queue.finish(JOBS_QUEUE, "j1", "worker", JobResult().to_json(), claim=claim)
            if terminal == "failed":
                queue.fail(JOBS_QUEUE, "j1", "worker", "failure", retryable=False, claim=claim)
        item = queue.read(JOBS_QUEUE, "j1")
        assert list(item.progress) == entries
        expected = sorted(entries[: number + 1], key=lambda row: row["step"])
        assert job_json(item)["checkpoints"] == expected
        assert [StoredCheckpoint(c).to_json() for c in view.status("j1").checkpoints] == expected
        with closing(JobLoop(view, scenario="s")) as loop:
            publication = loop.poll(state, late_parent=lambda job_id, step: "earlier").result
        assert publication.artifact.content == saved.content
        assert publication.metrics["training_job"]["step"] == publication.metrics["loss"] == step
        late = step < max([*published, step]) and branch is None
        assert publication.isolated == late
        assert publication.train_from == ("earlier" if late else branch)
        published.append(step)
        state = JobLoopState.from_dict(publication.state)
        assert state.jobs[0].checkpoint_steps == tuple(sorted(published))
        assert state.start == ("base" if branch else f"path-{max(published)}")
        with closing(JobLoop(view, scenario="s")) as loop:
            if number == 2 and terminal != "running":
                state = JobLoopState.from_dict(loop.poll(state).result.state)
                assert not state.jobs and state.finished_jobs == 1 and state.last_job.event == terminal
            assert loop.poll(state) is None


@pytest.mark.integration
def test_conflicting_checkpoint_replay_fails_that_job_without_hiding_the_original():
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(queued_step())
        claim = queue.take(JOBS_QUEUE, "worker", [job_kind("steps")])
        saved = SavedCheckpoint(1, "path", None, content="stored")
        for number, checkpoint in enumerate((saved, replace(saved, content="other"))):
            queue.append_progress(
                JOBS_QUEUE, "j1", "worker", StoredCheckpoint(checkpoint).to_json(), number=number, claim=claim
            )
        status = JobQueueComponent(StepFacts(), queue).status("j1")
        assert status.state == "failed" and "conflicting saved checkpoints" in status.error
        assert job_json(queue.read(JOBS_QUEUE, "j1"))["checkpoints"] == [StoredCheckpoint(saved).to_json()]


@pytest.mark.integration
def test_quarantine_incompatible_progress_then_publish_the_next_job_without_local_files(worked):
    queue, component, worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    assert (view.facts.name, view.facts.artifact_format) == ("steps", ArtifactFormat("full"))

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

    submit(view, job("j1"))
    view.submit(job("j1"))  # a second submit of one ID does nothing
    item = queue.read(JOBS_QUEUE, "j1")
    # The item has no serial key: a free worker takes it beside another job of its scenario.
    assert (item.scenario, item.kind, item.serial_key) == ("s", job_kind("steps"), None)

    status = wait_for(lambda: view.status("j1"), "finished")
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]

    assert status.metrics == {"trained_steps": 2, "steps": 2}
    assert [cp.metrics for cp in status.checkpoints] == [{"loss": 1.0}, {"loss": 0.5}]
    assert [(row["id"], row["state"]) for row in scenario_jobs(queue, "s")] == [("old", "failed"), ("j1", "finished")]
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


@pytest.mark.integration
def test_a_failed_check_can_be_retried_and_only_admitted_jobs_report_execution_metrics(worked):

    queue, component, _worker = worked
    view = JobQueueComponent(StepFacts(), queue)
    invalid = job("bad", invalid=True)
    unreachable = job("unlucky", unreachable=True)
    # Both answers are consumed once. Only the transport failure should spend the retry budget.
    for round_number in (1, 2):
        with pytest.raises(JobCheckPendingError):
            view.submit(invalid)
        assert queue.read(JOBS_QUEUE, "bad") is None
        with pytest.raises(ValueError, match=r"^this component cannot train the job$"):
            submit(view, invalid)
        assert queue.read(JOBS_QUEUE, "bad") is None
        assert component.checked.count("bad") == round_number
        with pytest.raises(JobCheckPendingError):
            view.submit(unreachable)
        with pytest.raises(RuntimeError) as failed:
            submit(view, unreachable)
        assert not isinstance(failed.value, ValueError)
        assert "could not check job unlucky, so nothing was decided about it" in str(failed.value)
        assert "the artifact store did not answer" in str(failed.value)
        assert component.checked.count("unlucky") == queue.attempts_allowed(CHECKS_QUEUE) + round_number - 1
        assert queue.attempts_allowed(CHECKS_QUEUE) > 1
        assert not queue.items(JOBS_QUEUE)
        assert [item.id for item in queue.items(CHECKS_QUEUE)] == [
            JobCheckPayload.of(j).item_id for j in (invalid, unreachable)
        ]

    submit(view, job("boom", fail=True))
    failed = wait_for(lambda: view.status("boom"), "failed")
    # A failed item has no result, so the metrics that the component reported cross the queue in its metadata.
    assert "boom" in failed.error and failed.metrics == {"reached": "start"}

    assert [row["id"] for row in scenario_jobs(queue, "s")] == ["boom"]


@pytest.mark.integration
def test_the_training_service_answers_a_draft_and_an_older_queue_leaves_it_to_the_job_check(worked, monkeypatch):
    queue, component, _worker = worked
    facts = StepFacts()
    monkeypatch.setattr(facts, "modalities", TEXT_AND_IMAGES, raising=False)
    view = JobQueueComponent(facts, queue)

    def answer(draft: JobDraft) -> frozenset[str]:
        with pytest.raises(JobCheckPendingError):
            view.check_draft(draft)
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            with suppress(JobCheckPendingError):
                return view.check_draft(draft)
            time.sleep(0.02)
        raise AssertionError("the training service never answered the draft")

    draft = JobDraft("drafted", "s", {"lr": 1}, "trajectory")
    assert answer(draft) == TEXT_ONLY, "what the component answers, not what the backend's facts state"
    with pytest.raises(ValueError, match=r"^this component cannot train the draft$"):
        answer(replace(draft, parameters={"invalid": True}))
    assert component.checked == [] and not queue.items(JOBS_QUEUE)

    def refuse(work: NewWork) -> None:
        raise WorkRefusedError("a training check is of a job, of an artifact or an archive, not 'draft'")

    monkeypatch.setattr(queue, "append", refuse)
    assert view.check_draft(replace(draft, job_id="other")) == TEXT_AND_IMAGES


@pytest.mark.integration
def test_service_recovery_drops_abandoned_checks_and_admits_waiting_jobs_once(tmp_path):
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
    for _ in range(3):
        with pytest.raises(JobCheckPendingError):
            view.submit(job("waiting"))

    assert len(queue.items(CHECKS_QUEUE)) == 2 and not queue.items(JOBS_QUEUE)
    assert worker.run_once()
    view.submit(job("waiting"))
    with pytest.raises(JobCheckPendingError):
        view.submit(abandoned)
    assert worker.run_once()
    view.submit(abandoned)

    assert component.checked == ["waiting", "abandoned"]
    assert [item.id for item in queue.items(JOBS_QUEUE)] == ["waiting", "abandoned"]
    assert not worker.run_once()
    component.close()


@pytest.mark.integration
def test_resolve_control_starts_against_the_same_snapshot_with_full_and_manifest_only_components(tmp_path):
    view = JobQueueComponent(StepFacts(), memory_coordination().work_queue)
    backends = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    backend = backends("s")
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "model.txt").write_text("w1")
    (tree / "manifest.json").write_text("{}")
    (tree / "weights.bin").write_bytes(b"big")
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
    requested_paths: list[tuple[str | None, tuple[str, ...] | None]] = []

    class NarrowFacts(LocalFacts):
        name = "narrow"
        start_files = ("manifest.json",)

    class NarrowComponent(StepComponent):
        def root_start(self, root: ScenarioRoot) -> str:
            return str(root.local_directory())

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
    component = NarrowComponent(tmp_path / "narrow", facts=NarrowFacts())
    try:
        for submitted in (first, later):
            narrow = replace(submitted, backend="narrow")
            resolved = resolved_job(component, narrow, backends, tmp_path / "staged")
            assert resolved == replace(narrow, start=str(tree))
        assert requested_paths == [(None, ("manifest.json",)), (None, ("manifest.json",))]
    finally:
        component.close()


@pytest.mark.integration
def test_remote_artifact_checks_after_reconnect_leave_the_timeout_final(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    view = JobQueueComponent(StepFacts(), queue, answer_seconds=0.1)
    with pytest.raises(ArtifactError, match="did not check the artifact"):
        view.check_remote_artifact({"path": "known"})
    # The check that nobody answered is cancelled, so a training service that starts later does not run it.
    assert [item.state for item in queue.items(CHECKS_QUEUE)] == ["failed"]

    (timeout,) = queue.items(CHECKS_QUEUE)
    component = StepComponent(tmp_path / "jobs")
    checks = TrainingCheckWorker(
        component,
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        None,
        worker_id="checks",
        poll_seconds=0.02,
    )
    assert not checks.run_once()
    checks.start()
    try:
        view = JobQueueComponent(StepFacts(), queue, answer_seconds=WAIT_SECONDS)
        view.check_remote_artifact({"path": "known"})
        with pytest.raises(ValueError, match=r"^the service holds no lost$"):
            view.check_remote_artifact({"path": "lost"})

        assert queue.read(CHECKS_QUEUE, timeout.id) == timeout
    finally:
        checks.stop()
        component.close()


@pytest.mark.integration
@pytest.mark.parametrize("recreate", [False, True], ids=["lease-expiry", "reused-id"])
@pytest.mark.parametrize("paused", ["step-1", "step-2", "records", "before-records"])
def test_a_stale_upload_cannot_overwrite_the_winners_checkpoints_or_records(tmp_path, monkeypatch, paused, recreate):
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
        nonlocal paused_content
        records = name.endswith(":claimed-records")
        target = "step-1" if paused.endswith("records") else paused
        pause = records == paused.endswith("records") and directory == tmp_path / "first" / "j1" / target
        if records:
            (directory / "worker.txt").write_text(directory.relative_to(tmp_path).parts[0])
        # Pause on either side of the actual store. A check after a shared write cannot undo an overwrite.
        before = paused == "before-records"
        if not before:
            store(name, directory)
        if pause:
            paused_content = name
            first_stored.set()
            assert resume_first.wait(WAIT_SECONDS)
        if before:
            store(name, directory)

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

        if recreate:
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert queue.append(work).created_sequence != original.created_sequence
        else:
            assert queue.maintenance.requeue_expired(now=time.time() + 60)
        assert replacement.run_once()
        view = JobQueueComponent(StepFacts(), queue)

        winner = view.status("j1")
        assert winner.state == "finished"
    finally:
        resume_first.set()
        first_thread.join(WAIT_SECONDS)
        first.stop()
        replacement.stop()

    assert not first_thread.is_alive()

    assert view.status("j1") == winner
    assert [cp.step for cp in winner.checkpoints] == [1, 2]
    for cp in winner.checkpoints:
        assert (backend.contents.materialize(cp.content) / "weights.txt").read_text() == f"step {cp.step}"
    state = JobLoopState("steps:base", (RunningJob("j1", "steps:base"),))
    publication = JobLoop(view, scenario="s").poll(state).result
    snapshot = backend.publish_stored(
        StoredFiles(content=publication.artifact.content),
        metadata={"artifact_id": "trained"},
        expected_parent=backend.current(),
    )
    assert (backend.materialize(snapshot).local_path / "weights.txt").read_text() == "step 1"
    assert (
        backend.contents.materialize(queue.retained_job_records("s", "j1")) / "weights.txt"
    ).read_text() == "step 1"
    selected = queue.retained_job_records("s", "j1")
    assert selected != paused_content
    with pytest.raises(ArtifactError):
        backend.contents.materialize(paused_content)
    deadline = time.time() + 1
    assert discard_ended_content(queue, backends, ended_before=deadline, give_up_before=0.0) == ()
    assert queue.maintenance.delete_final(finished_before=deadline) == 1
    assert queue.retained_job_records("s", "j1") == selected
    assert (backend.contents.materialize(selected) / "worker.txt").read_text() == "replacement"


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    previous=st.lists(
        st.tuples(st.sampled_from(["uploading", "stored", "absent"]), st.booleans()), min_size=1, max_size=4
    ),
    present=st.booleans(),
    failed=st.booleans(),
)
@example(previous=[("stored", True), ("uploading", False)], present=True, failed=False)
@example(previous=[("absent", False), ("stored", True)], present=False, failed=True)
def test_only_the_terminal_claim_selects_records_after_retries_and_takeovers(previous, present, failed):
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.max_attempts[JOBS_QUEUE] = len(previous) + 1
        original = queue.append(queued_step())
        uploads = {}
        lost = []
        for state, expires in [*previous, ("stored" if present else "absent", False)]:
            claim = queue.take(JOBS_QUEUE, "worker", [original.kind])
            key = str(claim.attempt_count)
            for phase in ["uploading", "stored"] if state == "stored" else [state]:
                uploads[key] = phase
                queue.write_metadata(JOBS_QUEUE, "j1", RECORD_UPLOADS_KEY, dict(uploads), lease=claim)
            if len(lost) == len(previous):
                break
            lost.append(claim)
            if expires:
                assert queue.maintenance.requeue_expired(now=queue.current_time() + 600)
            else:
                assert not queue.fail(JOBS_QUEUE, "j1", "worker", "retry", retryable=True, claim=claim).final
            assert queue.retained_job_records("s", "j1") == job_records_content("j1")
        for old in reversed(lost):
            with pytest.raises(WorkLeaseLostError):
                queue.finish(JOBS_QUEUE, "j1", "worker", {}, claim=old)
        if failed:
            assert queue.fail(JOBS_QUEUE, "j1", "worker", "failed", retryable=True, claim=claim).final
        else:
            queue.finish(JOBS_QUEUE, "j1", "worker", {}, claim=claim)
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        expected = job_records_content("j1", created_sequence=original.created_sequence, attempt=len(previous) + 1)
        assert queue.retained_job_records("s", "j1") == (expected if present else None)


@pytest.mark.integration
@pytest.mark.parametrize("error", [ItemFailedError("records skipped"), OSError("provider unavailable")])
def test_a_job_failing_before_record_collection_never_serves_an_older_jobs_files(tmp_path, error):
    with isolated_worker() as (queue, component, worker, patch):
        (tmp_path / "reason.txt").write_text("previous job")
        worker.backends("s").contents.store(job_records_content("j1"), tmp_path)
        queue.max_attempts[JOBS_QUEUE] = 1
        queue.append(queued_step())
        with patch.context() as outage:

            def fail_before_collection(job):
                # An outage can prevent a read while the queue still accepts failure writes.
                outage.setattr(queue, "read", Mock(side_effect=OSError("no answer to read")))
                raise error

            outage.setattr(component, "submit", fail_before_collection)
            outage.setattr(component, "job_records", Mock(side_effect=AssertionError("run may still be active")))
            assert worker.run_once()
        item = queue.read(JOBS_QUEUE, "j1")
        assert item.state == "failed" and str(error) in item.error
        assert queue.retained_job_records("s", "j1") is None
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        assert queue.retained_job_records("s", "j1") is None


@pytest.mark.integration
def test_a_sweep_retries_interrupted_record_uploads_without_discarding_the_winner(tmp_path, monkeypatch):
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = registered_backends(tmp_path / "artifacts")
    contents = backends("s").contents
    original = queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    first = queue.take(JOBS_QUEUE, "worker", [original.kind])
    stale = job_records_content("j1", created_sequence=original.created_sequence, attempt=1)
    queue.write_metadata(JOBS_QUEUE, "j1", RECORD_UPLOADS_KEY, {"1": "uploading"}, lease=first)
    files = tmp_path / "stale"
    files.mkdir()
    contents.store(stale, files)
    # The first worker dies between the store and its acknowledgement.
    assert queue.maintenance.requeue_expired(now=time.time() + 60)
    worker = TrainingJobWorker(
        StepComponent(tmp_path / "jobs"),
        queue,
        SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
        backends,
        checks=ACCEPT_ALL,
        worker_id="worker",
    )
    try:
        assert worker.run_once()
    finally:
        worker.stop()
    selected = queue.retained_job_records("s", "j1")
    assert selected and selected != stale
    # Never discard the winner even when checkpoint metadata also names it.
    checkpoints = queue.read(JOBS_QUEUE, "j1").metadata[STORED_CONTENT_KEY]
    queue.write_metadata(JOBS_QUEUE, "j1", STORED_CONTENT_KEY, [*checkpoints, selected])
    discarded = []
    discard = contents.discard

    def fail_once(name):
        discarded.append(name)
        if name == stale and discarded.count(name) == 1:
            raise OSError("storage unavailable")
        discard(name)

    monkeypatch.setattr(contents, "discard", fail_once)
    deadline = time.time() + 1
    assert discard_ended_content(queue, backends, ended_before=deadline, give_up_before=0) == ("j1",)
    assert discard_ended_content(queue, backends, ended_before=deadline, give_up_before=0) == ()
    assert discarded.count(stale) == 2 and selected not in discarded
    with pytest.raises(ArtifactError):
        contents.materialize(stale)
    assert (contents.materialize(selected) / "weights.txt").read_text() == "step 1"


@pytest.mark.integration
def test_resume_a_legacy_checkpoint_publish_then_sweep_only_uncommitted_files(tmp_path):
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

    # A commit discards its staging name. The sweep reclaims later steps without losing published files or records.
    backend.contents.discard("j1:1")
    assert discard_ended_content(queue, backends, ended_before=item.ended_at, give_up_before=0.0) == ()
    assert backend.contents.materialize(second_entry["content"]).is_dir()
    assert discard_ended_content(queue, backends, ended_before=item.ended_at + 1, give_up_before=0.0) == ()
    with pytest.raises(ArtifactError):
        backend.contents.materialize(second_entry["content"])
    assert (backend.materialize(snapshot).local_path / "weights.txt").read_text() == "legacy step 1"
    assert backend.contents.materialize(queue.retained_job_records("s", "j1")).is_dir()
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
            for marker in self.marker.parent.glob("running*"):
                if marker.read_text() == repr(attempt):
                    marker.unlink()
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


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(adopt=st.booleans(), expired=st.booleans())
def test_a_successful_same_scope_handoff_stops_only_the_predecessor(adopt, expired):
    with (
        TemporaryDirectory() as directory,
        closing(memory_coordination()) as coordination,
        pytest.MonkeyPatch.context() as patch,
    ):
        root = Path(directory)
        queue = coordination.work_queue
        backends = registered_backends(root / "artifacts")
        queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
        original = ExternalSteps(root)
        first = external_worker(root, original, queue, backends)
        original.release.set()

        def handoff(job_id):
            if expired:
                held = queue.read(JOBS_QUEUE, job_id)
                queue.maintenance.requeue_expired(now=held.lease_expires_at + 1)
            else:
                first.begin_stop()
            return JobStatus(job_id, "running", ())

        patch.setattr(original, "status", handoff)
        try:
            assert first.run_once()
        finally:
            first.stop()
        waiting = queue.read(JOBS_QUEUE, "j1")
        assert waiting.state == "queued"
        predecessor = TrainingAttempt("j1", waiting.created_sequence, waiting.attempt_count)
        assert original.marker.read_text() == repr(predecessor)
        replacement = ExternalSteps(root)
        second = external_worker(root, replacement, queue, backends)
        try:
            assert first.run_scope == second.run_scope
            # Adoption transfers ownership of the same run. A fresh run gets a separate marker.
            if not adopt:
                replacement.marker = root / "running-fresh"
            replacement.release.set()

            def finished(job_id):
                assert not replacement.calls and not queue.training_stops.pending(predecessor)
                return JobStatus(job_id, "finished", ())

            patch.setattr(replacement, "status", finished)
            assert second.run_once()
            winner = queue.read(JOBS_QUEUE, "j1")
            assert winner.state == "finished"
            successor = TrainingAttempt("j1", winner.created_sequence, winner.attempt_count)
            assert queue.training_stops.pending(predecessor) or replacement.calls
            wait_until(lambda: second.health_snapshot()["training_stops_pending"] == 0)
            assert replacement.calls == [predecessor]
            assert original.marker.exists() == adopt
            assert replacement.marker.read_text() == repr(successor)
        finally:
            second.stop()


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


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.lists(st.sampled_from(["unconfirmed", "lost_reply"]), max_size=3), st.booleans())
@example(["unconfirmed"], False)
@example(["lost_reply"], False)
@example([], True)
@example(["lost_reply", "unconfirmed"], True)
def test_refusal_publishes_records_only_for_confirmed_attempts_across_restarts(outages, cancel):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        records = root / "records"
        records.mkdir()
        (records / "reason.txt").write_text("refused")
        with closing(SQLiteCoordinationDatabase(root / "c")) as database:
            queue = SQLWorkQueue(database, lease_seconds=30)
            worker, component = refused_external_job(root, queue, patch)
            locked = noted_row_locks(patch, queue)
            now = queue.current_time()
            patch.setattr(database, "current_time", lambda: now)
            stop, store = component.stop_attempt, worker.store_content
            reads, uploads = [], []

            def confirm_on_retry(attempt):
                nonlocal now
                assert not locked
                index = len(component.calls)
                if index < len(outages):
                    # Move the queue clock to the next delivery without sleeping in the worker.
                    now += 2**index
                    component.reply = outages[index] == "lost_reply"
                    if stop(attempt):
                        raise ConnectionError("lost reply")
                    return False
                if cancel:
                    assert queue.cancel(JOBS_QUEUE, "j1", "cancelled").cancelled
                component.reply = True
                return stop(attempt)

            def after_stop(job_id):
                reads.append((job_id, component.marker.exists(), queue.training_stops.pending(component.calls[-1])))
                return records

            def save(item, name, directory):
                uploads.append(name)
                store(item, name, directory)

            patch.setattr(component, "stop_attempt", confirm_on_retry)
            patch.setattr(component, "job_records", after_stop)
            patch.setattr(worker, "store_content", save)
            try:
                assert worker.run_once()
                item = queue.read(JOBS_QUEUE, "j1")
                wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
                attempt = TrainingAttempt("j1", item.created_sequence, item.attempt_count)
                assert component.calls == [attempt] * (len(outages) + 1)
                assert item.metadata[RECORD_UPLOADS_KEY] == {str(item.attempt_count): "absent" if cancel else "stored"}
                if cancel:
                    assert item.cancelled and not reads and not uploads
                else:
                    assert item.state == "failed" and "refused checkpoint 2" in item.error
                    assert reads == [("j1", False, False)]
                    assert uploads == [
                        job_records_content("j1", created_sequence=item.created_sequence, attempt=item.attempt_count)
                    ]
                assert queue.maintenance.delete_final(finished_before=now + 1) == 1
            finally:
                worker.stop()

        with closing(SQLiteCoordinationDatabase(root / "c")) as reopened:
            restored = SQLWorkQueue(reopened)
            assert not restored.training_stops.pending(attempt)
            selected = restored.retained_job_records("s", "j1")
            if cancel:
                assert selected == job_records_content("j1")
            else:
                assert selected == uploads[0]
                assert (worker.backends("s").contents.materialize(selected) / "reason.txt").read_text() == "refused"


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.booleans(), st.lists(st.sampled_from(["unconfirmed", "lost_ack"]), min_size=1, max_size=4))
@example(False, ["unconfirmed", "lost_ack"])
@example(True, ["lost_ack", "unconfirmed", "lost_ack"])
def test_delayed_external_submission_and_offline_cancel_are_fenced_across_worker_restarts(recreate, outages):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        backends = registered_backends(root / "artifacts")
        now = 100

        @contextmanager
        def restart():
            with closing(SQLiteCoordinationDatabase(root / "c")) as database, pytest.MonkeyPatch.context() as patch:
                patch.setattr(database, "current_time", lambda: now)
                queue = SQLWorkQueue(database, lease_seconds=30)
                component = ExternalSteps(root)
                worker = external_worker(root, component, queue, backends)
                try:
                    yield queue, component, worker, patch
                finally:
                    component.release.set()
                    worker.stop()

        # Stop delivery must run even while the training thread is blocked inside submit_attempt.
        with restart() as (queue, original, worker, _):
            first = queue.append(queued_step())
            worker.start()
            assert original.submitting.wait(WAIT_SECONDS)
            assert queue.cancel(JOBS_QUEUE, "j1", "cancelled").cancelled
            predecessor = TrainingAttempt("j1", first.created_sequence, 1)
            wait_until(original.fence(predecessor).exists)
            wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
        assert original.calls == [predecessor] and not original.marker.exists()

        with restart() as (queue, current, worker, _):
            if recreate:
                assert queue.maintenance.delete_final(finished_before=now + 1) == 1
                queue.append(queued_step())
            else:
                queue.retry(JOBS_QUEUE, "j1")
            current.release.set()
            worker.start()
            wait_until(current.marker.exists)
        assert not current.calls

        # Neither worker is online when the second cancellation and retention sweep commit.
        with restart() as (queue, _, worker, _):
            cancelled = queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            attempt = TrainingAttempt("j1", cancelled.created_sequence, cancelled.attempt_count)
            assert attempt != predecessor and current.marker.read_text() == repr(attempt)
            assert queue.maintenance.delete_final(finished_before=now + 1) == 1
            assert worker.health_snapshot()["training_stops_pending"] == 1

        stopped = False
        for index, outage in enumerate(outages):
            with restart() as (queue, replacement, worker, patch):
                assert queue.read(JOBS_QUEUE, "j1") is None
                replacement.reply = outage == "lost_ack"
                if replacement.reply:
                    patch.setattr(queue.training_stops, "acknowledge", Mock(side_effect=ConnectionError("lost reply")))
                    with pytest.raises(ConnectionError, match="lost reply"):
                        worker.stop_worker.run_round()
                    stopped = True
                else:
                    worker.stop_worker.run_round()
                worker.stop_worker.run_round()
                assert replacement.calls == [attempt]
                assert replacement.fence(attempt).exists() == stopped
                assert replacement.marker.exists() != stopped
                snapshot = worker.health_snapshot()
                assert snapshot["training_stops_pending"] == 1
                assert snapshot["training_stops_repeated"] == int(index > 0)
            now += 2**index

        with restart() as (queue, final, worker, _):
            worker.start()
            wait_until(lambda: worker.health_snapshot()["training_stops_pending"] == 0)
            assert final.calls == [attempt] and not final.marker.exists()
        with restart() as (queue, replay, worker, _):
            now += 60
            worker.stop_worker.run_round()
            assert not replay.calls and not queue.training_stops.pending(attempt)
            assert replay.fence(predecessor).exists() and replay.fence(attempt).exists()


class HeldSteps(StepComponent):
    """Saves the two checkpoints of ``StepComponent`` and keeps the job running until ``release`` is set."""

    def __init__(self, jobs_root: Path) -> None:
        super().__init__(jobs_root)
        self.release = threading.Event()

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        result = super().run(job, directory)
        self.release.wait(WAIT_SECONDS)
        return result


@pytest.mark.integration
@pytest.mark.parametrize(
    "takeover",
    [
        "cancel",
        "cancel-after-takeover",
        "cancel-after-loss",
        "same-worker",
        "shared-directory",
        "remote",
        "remote-later",
        "remote-same-id",
    ],
)
def test_the_run_directory_decides_which_resources_survive_takeover(tmp_path, monkeypatch, takeover):
    queue = memory_coordination(lease_seconds=30).work_queue
    queue.append(NewWork(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(job("j1")).to_json()))
    first = HeldSteps(tmp_path / "jobs")
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    backends = registered_backends(tmp_path / "artifacts")
    worker = TrainingJobWorker(
        first,
        queue,
        store,
        backends,
        checks=ACCEPT_ALL,
        worker_id="training",
        poll_seconds=0.01,
        slots=1 if takeover.startswith("remote") else 2,
    )
    remote = takeover.startswith("remote")
    shared = takeover == "shared-directory"
    if shared:
        alias = tmp_path / "mount"
        alias.symlink_to(first.jobs_root, target_is_directory=True)
        replacement = HeldSteps(alias)
    elif remote:
        replacement = StepComponent(tmp_path / "replacement")
    else:
        replacement = first
    assert (first.run_scope != replacement.run_scope) == remote
    worker_id = "other" if shared or takeover in ("remote", "remote-later") else "training"
    successor = (
        worker
        if replacement is first
        else TrainingJobWorker(
            replacement, queue, store, backends, checks=ACCEPT_ALL, worker_id=worker_id, poll_seconds=0.01
        )
    )
    taken = []

    def hand_off(job_id):
        if taken:
            return {"step": 1}
        if takeover == "cancel":
            queue.cancel(JOBS_QUEUE, job_id, "cancelled")
            return {"step": 1}
        assert queue.maintenance.requeue_expired(now=time.time() + 60)
        if remote:
            if takeover != "remote-later":
                assert successor.run_once()
        else:
            taken.append(queue.take(JOBS_QUEUE, worker_id, [job_kind("steps")], run_scope=replacement.run_scope))
            if takeover == "cancel-after-takeover":
                queue.cancel(JOBS_QUEUE, job_id, "cancelled")
        return {"step": 1}

    released = []
    monkeypatch.setattr(first, "job_progress", hand_off)
    monkeypatch.setattr(first, "release_job_resources", lambda jid: released.append(("first", jid)))
    if replacement is not first:
        monkeypatch.setattr(replacement, "release_job_resources", lambda jid: released.append(("replacement", jid)))
    try:
        if remote:
            assert worker.run_once()
        else:
            original = queue.take(JOBS_QUEUE, "training", [job_kind("steps")])
            worker.run_taken(original)
        if takeover in ("cancel-after-loss", "remote-later", "same-worker", "shared-directory"):
            # While a local run could still be adopted it must outlive repeated cleanup polls.
            worker.check_lost_runs()
            assert first.status("j1").state == "running" and not released
            if takeover == "cancel-after-loss":
                queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            elif takeover == "remote-later":
                assert successor.run_once()
            else:
                first.release.set()
                if shared:
                    assert replacement.status("j1").state != "failed"
                successor.run_taken(taken[0])

        assert not worker.run_once()
        worker.check_lost_runs()
        assert not worker.lost_runs and not worker.releasing_runs
        cancelled = takeover.startswith("cancel")
        if cancelled or remote:
            assert first.status("j1").error == "cancelled"
            assert released == [("first", "j1")]
        else:
            assert not released
        if cancelled:
            assert queue.read(JOBS_QUEUE, "j1").cancelled
        else:
            assert replacement.status("j1").state == "finished"
            item = queue.read(JOBS_QUEUE, "j1")
            assert item.state == "finished" and [cp["step"] for cp in item.progress] == [1, 2]
            assert (
                backends("s").contents.materialize(queue.retained_job_records("s", "j1")) / "weights.txt"
            ).read_text() == "step 1"
    finally:
        first.release.set()
        worker.stop()
        if isinstance(replacement, HeldSteps):
            replacement.release.set()
        if successor is not worker:
            successor.stop()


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


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    st.sampled_from(["expiration", "recreation", "storage"]),
    st.integers(0, 3),
    st.sampled_from(["local", "remote", "cancel", "delete"]),
)
@example("expiration", 0, "cancel")
@example("expiration", 0, "delete")
@example("expiration", 0, "local")
@example("expiration", 0, "remote")
@example("recreation", 0, "cancel")
@example("recreation", 0, "local")
@example("storage", 0, "cancel")
@example("storage", 0, "local")
@example("recreation", 2, "remote")
@example("storage", 2, "local")
def test_a_finished_run_survives_only_a_successful_local_adoption(interruption, retries, final):
    with isolated_worker() as (queue, component, worker, monkeypatch):
        queue.append(queued_step())
        locked = noted_row_locks(monkeypatch, queue)
        released: list[tuple[str, bool, bool, bool]] = []
        finish, store_records = queue.finish, worker.store_records

        def job_resources(job_id: str) -> tuple[str, bool]:
            return job_id, bool(locked)

        def release_job_resources(resources: tuple[str, bool]) -> None:
            released.append((*resources, bool(locked), worker.lost_runs_lock.locked()))

        def unavailable_store(item, ended):
            if item.attempt_count <= retries + 1:
                raise OSError("no space left")
            store_records(item, ended)

        def recreate():
            current = queue.read(JOBS_QUEUE, "j1")
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert queue.append(queued_step()).created_sequence != current.created_sequence

        def settle():
            if final in ("local", "remote"):
                scope = component.run_scope if final == "local" else "other"
                queue.take(JOBS_QUEUE, "other", [job_kind("steps")], run_scope=scope)
                finish(JOBS_QUEUE, "j1", "other", {})
            else:
                queue.cancel(JOBS_QUEUE, "j1", "cancelled")
                if final == "delete":
                    queue.maintenance.delete_final(finished_before=time.time() + 1)

        def race_finish(*args, **kwargs):
            monkeypatch.setattr(queue, "finish", finish)
            if interruption == "recreation":
                recreate()
            else:
                for _ in range(retries):
                    assert queue.maintenance.requeue_expired(now=time.time() + 60)
                    assert queue.take(JOBS_QUEUE, "other", [job_kind("steps")])
                if final in ("local", "remote"):
                    assert queue.maintenance.requeue_expired(now=time.time() + 60)
                settle()
            return finish(*args, **kwargs)

        monkeypatch.setattr(component, "job_resources", job_resources)
        monkeypatch.setattr(component, "release_job_resources", release_job_resources)
        if interruption == "storage":
            # Exhaust the budget for a permanent fault, otherwise allow another attempt to adopt the run.
            queue.max_attempts[JOBS_QUEUE] = retries + (1 if final == "cancel" else 2)
            monkeypatch.setattr(worker, "store_records", unavailable_store)
        else:
            queue.max_attempts[JOBS_QUEUE] = retries + 2
            monkeypatch.setattr(queue, "finish", race_finish)
        assert worker.run_once()
        if interruption != "expiration":
            for _ in range(retries):
                assert queue.read(JOBS_QUEUE, "j1").state == "queued" and not released
                if interruption == "storage":
                    assert worker.run_once()
                else:
                    recreate()
                    worker.check_lost_runs()
            if interruption != "storage" or final != "cancel":
                assert queue.read(JOBS_QUEUE, "j1").state == "queued" and not released
                if final == "local":
                    assert worker.run_once()
                else:
                    settle()
                assert not worker.run_once()
        current = queue.read(JOBS_QUEUE, "j1")
        if final == "delete":
            assert current is None
        else:
            assert current.state == ("failed" if final == "cancel" else "finished")
        is_released = final != "local"
        # The worker chooses the resources while it holds the queue row. It releases them without the row and its lock.
        expected = [("j1", True, False, False)] if is_released else []
        assert released == expected and component.status("j1").state == "finished"
        # A later check releases nothing again, and the worker has forgotten the run.
        worker.check_lost_runs()
        assert released == expected and not worker.lost_runs


@pytest.mark.integration
def test_reentrant_cleanup_delays_release_but_cannot_consume_the_next_jobs_resources(caplog):
    with isolated_worker() as (queue, component, worker, monkeypatch):
        queue.append(queued_step("j1"))
        queue.append(queued_step("j2"))
        locked = noted_row_locks(monkeypatch, queue)
        released: list[str] = []

        def release_job_resources(job_id: str) -> None:
            assert not locked and not worker.lost_runs_lock.locked()
            assert worker.releasing_runs == {job_id}
            released.append(job_id)
            if len(released) == 2:
                # Another slot loses an attempt of the same run meanwhile, and does not release the run too.
                worker.check_lost_runs(lost)
            if len(released) < 3:
                raise OSError("the driver did not stop")

        monkeypatch.setattr(component, "release_job_resources", release_job_resources)
        lost = queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope)
        queue.cancel(JOBS_QUEUE, lost.id, "cancelled")
        worker.check_lost_runs(lost)
        assert released == ["j1"] and worker.lost_runs == {"j1"}
        assert "could not clean up the run of job j1" in caplog.text

        # The release fails again before the worker takes the next job, and succeeds at a poll of that job.
        assert worker.run_once()
        assert queue.read(JOBS_QUEUE, "j2").state == "finished"
        assert released == ["j1"] * 3 and not worker.lost_runs

        assert not worker.releasing_runs
        worker.check_lost_runs()
        assert released == ["j1"] * 3
        assert [row["state"] for row in scenario_jobs(queue, "s")] == ["failed", "finished"]
        assert worker.backends("s").contents.materialize(queue.retained_job_records("s", "j2")).is_dir()


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.integers(1, 4), st.integers(1, 4), st.booleans())
@example(1, 1, True)
@example(1, 1, False)
@example(2, 1, True)
@example(3, 2, True)
def test_outages_preserve_the_run_until_lease_expiration_exhausts_the_attempt_budget(budget, outages, has_run_scope):
    with isolated_worker() as (queue, component, worker, monkeypatch):
        queue.max_attempts[JOBS_QUEUE] = budget
        queue.append(queued_step())
        if not has_run_scope:
            worker.run_scope = None
        released: list[str] = []
        monkeypatch.setattr(component, "release_job_resources", released.append)
        for attempt in range(1, min(budget, outages) + 1):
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
            assert queue.read(JOBS_QUEUE, "j1").attempt_count == attempt
        recovered = budget > outages
        assert worker.run_once() == recovered
        item = queue.read(JOBS_QUEUE, "j1")
        assert item.state == ("finished" if recovered else "failed")
        assert item.attempt_count == min(budget, outages + 1)
        worker.check_lost_runs()
        assert released == ([] if recovered else ["j1"])
        assert not worker.lost_runs
        assert component.status("j1").state == "finished"


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=5))
@example([True])
@example([False])
@example([True, False, True])
def test_a_retry_at_the_row_lock_protects_each_new_attempt_until_final_cancellation(adoptions):
    with isolated_worker(HeldSteps) as (queue, component, worker, monkeypatch):
        queue.append(queued_step())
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

        lost = queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope)
        component.submit(job("j1"))

        for is_adopted in adoptions:
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            monkeypatch.setattr(queue, "locked_item", retry_then_lock)
            worker.check_lost_runs(lost)
            assert queue.read(JOBS_QUEUE, "j1").state == ("assigned" if is_adopted else "queued")
            assert component.status("j1").state == "running" and not released and worker.lost_runs == {"j1"}

            worker.check_lost_runs()
            assert not released
        queue.cancel(JOBS_QUEUE, "j1", "cancelled")
        worker.check_lost_runs()
        assert component.status("j1").error == "cancelled" and released == ["j1"] and not worker.lost_runs


@pytest.mark.integration
def test_cancel_before_claim_and_during_record_storage_then_close_once():
    with isolated_worker() as (queue, component, worker, monkeypatch):
        backend = worker.backends("s")
        store = backend.contents.store
        # Let the component finish before the worker first polls it, so no checkpoint has been published.
        submit = component.submit

        def submit_and_finish(job):
            submit(job)
            wait_for(lambda: component.status(job.job_id), "finished")

        def store_and_cancel(name, directory):
            store(name, directory)
            if name == upload:
                queue.cancel(JOBS_QUEUE, "j1", "cancelled")

        monkeypatch.setattr(backend.contents, "store", store_and_cancel)
        monkeypatch.setattr(component, "submit", submit_and_finish)
        view = JobQueueComponent(StepFacts(), queue)
        queue.append(queued_step("waiting"))
        view.cancel("waiting")
        assert view.status("waiting").state == "failed" and view.status("waiting").error == "cancelled"

        assert not worker.run_once()
        original = queue.append(queued_step())
        upload = job_records_content("j1", created_sequence=original.created_sequence, attempt=1)
        assert worker.run_once()
        assert queue.read(JOBS_QUEUE, "j1").error == "cancelled"
        with pytest.raises(ArtifactError):
            backend.contents.materialize(upload)
    assert component.closed_count == 1


@pytest.mark.property
@settings(max_examples=2, deadline=None)
@given(st.integers(0, 5))
@example(0)
@example(1)
@example(3)
def test_checkpoint_refusal_keeps_the_admitted_prefix_and_records_through_release_retries(failed_release_count):
    checks = RefuseSecondStep()
    with isolated_worker(HeldSteps, checks=checks) as (queue, component, worker, monkeypatch):
        backends = worker.backends
        queue.append(
            NewWork(
                JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(replace(job("j1"), component="w")).to_json()
            )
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
        records = backends("s").contents.materialize(queue.retained_job_records("s", "j1"))
        assert (records / "weights.txt").read_text() == "step 1"

        # Cleanup is idempotent once it succeeds, even as idle polls keep running.
        for retry in range(1, failed_release_count + 2):
            assert not worker.run_once()
            assert released == [("j1", "cancelled", False)] * min(1 + retry, failed_release_count + 1)
            assert queue.read(JOBS_QUEUE, "j1") == item
            assert (records / "weights.txt").read_text() == "step 1"
        assert not worker.lost_runs and not worker.releasing_runs


@pytest.mark.integration
def test_archive_blocks_the_next_check_while_old_records_remain_readable(tmp_path):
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
    records = backends("s").contents.materialize(queue.retained_job_records("s", "j1"))
    assert (records / "weights.txt").read_text() == "step 1"

    # A deleted scenario: control only asks, however long the training service was away.
    view.archive_scenario("s")
    (asked,) = queue.items(CHECKS_QUEUE)
    assert (asked.scenario, asked.payload) == ("s", {"check": "archive"}) and component.archived == []

    with pytest.raises(JobCheckPendingError):
        view.submit(job("next"))
    archive, check = queue.items(CHECKS_QUEUE)
    assert archive.serial_key == check.serial_key == "scenario:s"
    checks = TrainingCheckWorker(component, queue, data_store, None, worker_id="instance-1")
    other = TrainingCheckWorker(component, queue, data_store, None, worker_id="instance-2")
    held = checks.take_next()
    assert held.id == archive.id
    assert other.take_next() is None
    checks.run_taken(held)
    assert component.archived == ["s"] and queue.read(CHECKS_QUEUE, asked.id).state == "finished"
    successor = other.take_next()
    assert successor.id == check.id
    other.run_taken(successor)
    view.submit(job("next"))
    assert queue.read(JOBS_QUEUE, "next").state == "queued"
    assert (
        backends("s").contents.materialize(queue.retained_job_records("s", "j1")) / "weights.txt"
    ).read_text() == "step 1"
    worker.stop()


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.integers(4, 12))
@example(4)
@example(8)
def test_archive_backoff_is_capped_and_isolated_from_permanent_failures(deferrals):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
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

        for count in range(1, deferrals + 1):
            clock["wall"] += checks.max_deferral_seconds
            assert checks.run_once()
            waiting = queue.read(CHECKS_QUEUE, archive_item_id("busy", "steps"))
            assert (waiting.state, waiting.error) == ("queued", "another service trains")
            assert waiting.deferred_attempt_count == count and queue.has_attempts_left(waiting)

            expected_delay = min(checks.max_deferral_seconds, checks.first_deferral_seconds * 2 ** (count - 1))
            assert waiting.available_at == clock["wall"] + expected_delay
            clock["wall"] = waiting.available_at - 0.01
            assert not checks.run_once()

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

        assert queue.read(CHECKS_QUEUE, failed.id) == failed
        assert not checks.run_once()
        component.close()


@pytest.mark.integration
def test_content_cleanup_honors_explicit_holds_and_keeps_each_jobs_records(worked):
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

    assert (
        discard_ended_content(queue, worker.backends, ended_before=ended_at + 1, give_up_before=0.0, held={"j2"}) == ()
    )
    with pytest.raises(ArtifactError):
        backend.contents.materialize(contents[1])
    for name in contents[2:]:
        assert backend.contents.materialize(name).is_dir()
    assert discard_ended_content(queue, worker.backends, ended_before=ended_at + 1, give_up_before=0.0) == ()
    for name in contents:
        with pytest.raises(ArtifactError):
            backend.contents.materialize(name)

    for job_id in ("j1", "j2"):
        assert (
            backend.contents.materialize(queue.retained_job_records("s", job_id)) / "weights.txt"
        ).read_text() == "step 1"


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
    assert item is not None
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
            finished = queue.read(JOBS_QUEUE, "j1")
            assert finished is not None and finished.state == "finished"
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


@pytest.mark.integration
@pytest.mark.parametrize("is_reachable", [True, False], ids=("scenario exists", "artifact store away"))
def test_a_push_failure_survives_registration_errors_and_retries_without_duplicate_steps(is_reachable):
    with isolated_worker() as (queue, _component, worker, patch):
        queue.append(queued_step())
        backends = worker.backends

        def fails(*_: object) -> None:
            if not is_reachable:
                outage.setattr(backends, "has_archived_registration", lookup_fails)
            raise ArtifactPublicationError("command failed: git push")

        def lookup_fails(scenario: str) -> bool:
            raise ArtifactPublicationError("command failed: git ls-remote")

        with patch.context() as outage:
            outage.setattr(backends("s").contents, "store", fails)
            assert worker.run_once()
        failed = queue.read(JOBS_QUEUE, "j1")
        assert "git push" in failed.error and "ls-remote" not in failed.error
        assert failed.state == "queued" and failed.attempt_count == 1
        assert backends.has_registration("s")
        assert worker.run_once()
        item = queue.read(JOBS_QUEUE, "j1")
        assert item.state == "finished" and item.attempt_count == 2
        assert [cp["step"] for cp in item.progress] == [1, 2]
        for cp in item.progress:
            assert backends("s").contents.materialize(cp["content"]).is_dir()


@pytest.mark.integration
def test_the_sweep_reclaims_an_unrecorded_upload_but_skips_empty_jobs_and_payloads(tmp_path, monkeypatch):
    queue = memory_coordination(lease_seconds=30).work_queue
    backends = registered_backends(tmp_path / "artifacts")

    queue.append(queued_step())

    def lose_claim(queue_name, item_id, worker_id, entry, *, number, claim):
        queue.cancel(queue_name, item_id, "cancelled")
        raise WorkLeaseLostError(f"job {item_id} is no longer held by {worker_id}")

    monkeypatch.setattr(queue, "append_progress", lose_claim)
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
    assert (item.state, item.progress) == ("failed", ())
    (content,) = item.metadata[STORED_CONTENT_KEY]
    # The worker discarded what it could not record.
    with pytest.raises(ArtifactError):
        backends("s").contents.materialize(content)
    # A worker that stopped hard between the store and the record discards nothing: the sweep finds the name.
    files = tmp_path / "files"
    files.mkdir()
    backends("s").contents.store(content, files)

    class NoStore(TestArtifactBackend):
        def build_backend(self, scenario: str):
            raise AssertionError("a job with no stored content needs no artifact store")

    empty = queue.append(queued_step("empty"))
    queue.cancel(JOBS_QUEUE, empty.id, "cancelled")
    cutoff = queue.read(JOBS_QUEUE, empty.id).ended_at + 1
    assert discard_ended_content(queue, NoStore(), ended_before=cutoff, give_up_before=0.0, held={"j1"}) == ()
    assert backends("s").contents.materialize(content).is_dir()
    items = Mock(wraps=queue.items)
    monkeypatch.setattr(queue, "items", items)
    assert discard_ended_content(queue, backends, ended_before=cutoff, give_up_before=0.0) == ()
    items.assert_called_once_with(JOBS_QUEUE, states=FINAL_STATES, payload=False)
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


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(st.integers(2, 3600))
@example(100)
def test_retention_retries_unreachable_stores_without_blocking_other_queues(retention):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(root)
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
        for item_id in ("ended", "waits"):
            queue.append(NewWork("samples", item_id, "math", "record_selection", {}), now=0)
        queue.cancel("samples", "ended", "cancelled")
        ended_times = [
            item.ended_at
            for item in (queue.read(JOBS_QUEUE, "a"), queue.read(JOBS_QUEUE, "b"), queue.read(CHECKS_QUEUE, "other"))
        ]
        assert all(ended is not None for ended in ended_times)
        ended_at = max(ended for ended in ended_times if ended is not None)

        sweeper = EndedWorkSweeper(queue, backends, retention_seconds=retention)

        def sweep(now: float) -> int:
            monkeypatch.setattr(queue.database, "current_time", lambda: now)
            return sweeper.sweep()

        assert sweep(ended_at + retention) == 0
        assert sweep(ended_at + retention + 1) == 3
        assert [item.id for item in queue.items("samples")] == ["waits"]
        assert [item.id for item in queue.items(JOBS_QUEUE)] == ["a"] and not queue.items(CHECKS_QUEUE)
        with pytest.raises(ArtifactError):
            stores("up").contents.materialize("b:1")
        # The next sweep after the store is back discards the content and deletes the item.
        backends.down = False

        assert sweep(ended_at + retention + 2) == 1 and not queue.items(JOBS_QUEUE)
        with pytest.raises(ArtifactError):
            stores("down").contents.materialize("a:1")

        # A store that never comes back: the item goes after one more retention time, so no item lives forever.
        backends.down = True
        queue.append(NewWork(JOBS_QUEUE, "c", "down", job_kind("steps"), JobPayload.of(job("c")).to_json()), now=0)
        queue.write_metadata(JOBS_QUEUE, "c", STORED_CONTENT_KEY, ["c:1"])
        queue.cancel(JOBS_QUEUE, "c", "cancelled")
        ended_at = queue.read(JOBS_QUEUE, "c").ended_at

        assert sweep(ended_at + retention + 1) == 0
        assert sweep(ended_at + 2 * retention) == 0
        assert sweep(ended_at + 2 * retention + 1) == 1
        assert [item.id for item in queue.items("samples")] == ["waits"]


@pytest.mark.integration
def test_a_pending_request_protects_its_checkpoint_across_failed_and_recovered_deletions(tmp_path, monkeypatch):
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
    reclaim = Mock(wraps=stores.reclaim_discarded)
    monkeypatch.setattr(stores, "reclaim_discarded", reclaim)
    sweeper = EndedWorkSweeper(queue, stores, retention_seconds=100.0)
    monkeypatch.setattr(queue.database, "current_time", lambda: ended_at + 1000)

    with monkeypatch.context() as outage:
        outage.setattr(
            queue.maintenance, "delete_final", Mock(side_effect=ConnectionError("the store did not answer"))
        )
        assert sweeper.sweep() == 0
    reclaim.assert_called_once_with()
    assert [item.id for item in queue.items(JOBS_QUEUE)] == ["job-pending", "job-recorded"]
    with pytest.raises(ArtifactError):
        stores("s").contents.materialize("recorded:1")
    sweeper.sweep()
    assert [item.id for item in queue.items(JOBS_QUEUE)] == ["job-pending"]
    assert stores("s").contents.materialize("pending:1").is_dir()
    with pytest.raises(ArtifactError):
        stores("s").contents.materialize("recorded:1")

    queue.cancel(TRAINING_REQUESTS_QUEUE, "pending", "consumed")
    sweeper.sweep()
    assert not queue.items(JOBS_QUEUE)

    with pytest.raises(ArtifactError):
        stores("s").contents.materialize("pending:1")
    assert sweeper.sweep() == 0
    assert reclaim.call_count == 4


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    st.integers(1, 8),
    st.floats(min_value=1e-8, max_value=1.0),
    st.lists(st.sampled_from([None, "j1", "j2", "j3", "missing"]), max_size=10),
)
@example(2, 1e-5, ["j1", None, "missing", "j1"])
@example(1, 0.5, ["j2", "j1", "j3", "j1", "j3"])
def test_training_listings_round_trip_requests_and_survive_tracker_replays(count, rate, events):
    with TemporaryDirectory() as root, closing(memory_coordination(lease_seconds=300)) as coordination:
        tmp_path = Path(root)
        queue = coordination.work_queue
        request = TrainingRequest(
            "prefer tests", "session-1", "artifact-1", id="r1", parameters={"learning_rate": rate}
        )
        sample = policy_trajectory("s-j1", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")
        data = JobData("s:request:r1", (sample,) * count, request=request)
        parameters = {"objective": "sft", "learning_rate": rate}
        instructed = TrainingJob("j1", "steps", "steps:base", job_data_ref(data), parameters, scenario="s")
        summary = JobRequestSummary("r1", "prefer tests", {"learning_rate": rate})
        queue.append(
            NewWork(
                JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(instructed, summary).to_json(), serial_key="s"
            ),
            now=0,
        )

        queued = job_json(queue.read(JOBS_QUEUE, "j1"))
        assert queued["parameters"] == parameters
        assert (queued["sample_count"], queued["sample_kind"]) == (count, "trajectory")
        assert queued["request"] == {"id": "r1", "text": "prefer tests", "parameters": {"learning_rate": rate}}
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
                NewWork(
                    JOBS_QUEUE, value.job_id, "s", job_kind("steps"), JobPayload.of(value).to_json(), serial_key="s"
                )
            )
        listed = {listed_job["id"]: listed_job for listed_job in scenario_jobs(queue, "s")}
        assert "sources" not in listed["j2"]
        assert "sources" not in queued
        assert (listed["j2"]["request"], listed["j2"]["sample_kind"], listed["j2"]["parameters"]) == (None, "task", {})
        assert (listed["j3"]["sample_count"], listed["j3"]["sample_kind"]) == (0, None)

        for key in ("parameters", "request", "sample_kind", "sample_count", "created_at"):
            assert running[key] == ended[key] == listed["j1"][key] == queued[key]
        JobExperimentRecorder(RunTracker(open_run=False), queue).record(job_event("j1"))
        JobExperimentRecorder(ExperimentTracker(), queue).record(job_event("j1"))
        assert scenario_jobs(queue, "s")[0]["experiment"] is None
        tracker = RunTracker()
        recorder = JobExperimentRecorder(tracker, queue)

        tagged = set()
        expected_run = {
            "tracker": "wandb",
            "project": "reef",
            "entity": "team",
            "run_id": "run-s",
            "url": "https://wandb.ai/team/reef/runs/run-s",
        }
        for index, job_id in enumerate(events):
            before = {item.id: item.changed_sequence for item in queue.items(JOBS_QUEUE)}
            event = job_event(job_id)
            recorder.record(event)
            assert len(tracker.events) == index + 1 and tracker.events[-1] == event
            written = {item.id for item in queue.items(JOBS_QUEUE) if item.changed_sequence != before[item.id]}
            assert written == ({job_id} & set(listed)) - tagged
            tagged.update(written)
            for row in scenario_jobs(queue, "s"):
                expected = expected_run if row["id"] in tagged else None
                assert row == {**listed[row["id"]], "experiment": expected}
        with pytest.raises(TypeError):
            JobExperimentRecorder(recorder, queue)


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


@pytest.mark.integration
def test_request_cancellation_then_scenario_deletion_isolate_other_work_and_skip_ended_payloads(worked, monkeypatch):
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

    # The automatic job completes while two more jobs arrive, before the scenario is deleted.
    assert view.status("automatic").state == "running"
    payloads = {job_id: JobPayload.of(job(job_id)) for job_id in ("running", "queued", "elsewhere")}
    for job_id, payload in payloads.items():
        scenario = "other" if job_id == "elsewhere" else "s"
        queue.append(NewWork(JOBS_QUEUE, job_id, scenario, job_kind("steps"), payload.to_json()))
    kinds = [job_kind("steps")]
    queue.take(JOBS_QUEUE, "w", kinds)
    ended = queue.finish(JOBS_QUEUE, "automatic", "w", {"metrics": {}})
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
    assert queue.read(JOBS_QUEUE, "automatic") == ended and queue.read(JOBS_QUEUE, "elsewhere").state == "queued"
    assert cancel_scenario_jobs(queue, "s") == 0

    assert requests.failures() == {"r1": REQUEST_CANCELLED_ERROR}
    assert queue.read(JOBS_QUEUE, "late").error == REQUEST_CANCELLED_ERROR
    assert queue.read(JOBS_QUEUE, "kept").error == REQUEST_CANCELLED_ERROR


@pytest.mark.property
@settings(max_examples=9, deadline=None)
@given(st.sampled_from(["queued", "assigned", "running"]), st.integers(2, 10000))
@example("queued", 2)
@example("running", 50)
@example("assigned", 7)
def test_task_files_and_data_expire_only_after_the_last_job_releases_them(state, age):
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

        peer = JobPayload.of(replace(job("peer"), data=data))
        queue.append(NewWork(JOBS_QUEUE, "peer", "s", job_kind("steps"), peer.to_json()))
        queue.cancel(JOBS_QUEUE, "j", "stopped")
        if not queue.read(JOBS_QUEUE, "j").final:
            queue.finish(JOBS_QUEUE, "j", "w", {"metrics": {}})
        clock += age
        maintain_training_data(store, queue)

        assert data.read().data_id == "data" and task_path.is_dir()
        queue.cancel(JOBS_QUEUE, "peer", "stopped")
        clock += age
        maintain_training_data(store, queue)
        assert not directory.exists()
        assert not task_path.exists()


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(delay=st.integers(2, 10000), shared_key=st.booleans(), during_queue_read=st.booleans())
@example(delay=2, shared_key=False, during_queue_read=False)
@example(delay=2, shared_key=True, during_queue_read=False)
@example(delay=3, shared_key=False, during_queue_read=True)
@example(delay=3, shared_key=True, during_queue_read=True)
@example(delay=3, shared_key=False, during_queue_read=False)
def test_a_long_sweep_renews_distinct_directories_and_protects_concurrent_arrivals(
    delay, shared_key, during_queue_read
):
    with (
        TemporaryDirectory() as root,
        closing(memory_coordination()) as coordination,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(Path(root), files, job_directory_ttl_seconds=min(2, delay - 1))) as store,
        pytest.MonkeyPatch.context() as patch,
    ):
        clock = time.time()
        patch.setattr(time, "time", lambda: clock)
        queue = coordination.work_queue
        sample = policy_trajectory("s-j", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1")

        def submit(name, count):
            data = store.job_directories.write(JobData(name, (sample,) * count))
            payload = JobPayload.of(replace(job(name), data=data))
            if shared_key:
                # Two ordered encodings may have the same canonical key but distinct directory leases.
                physical = payload.data.get("directory_key", data.key)
                payload = replace(payload, data={**payload.data, "key": "a" * 64, "directory_key": physical})
            queue.append(NewWork(JOBS_QUEUE, name, "s", job_kind("steps"), payload.to_json()))

            return data.path

        original = submit("a", 1)
        sibling = submit("b", 2)
        assert original != sibling
        stale = store.job_directories.write(JobData("stale", (sample,) * 3)).path
        clock += delay
        arrivals = []

        def arrive():
            nonlocal clock
            if not arrivals:
                clock += 1
                arrivals.append(submit("late", 4))
                clock += delay

        renew = store.job_directories.open

        def slow_renewal(reference):
            nonlocal clock
            clock += delay
            result = renew(reference)
            if not during_queue_read:
                arrive()
            return result

        if during_queue_read:
            items = queue.items

            def slow_read(*args, **kwargs):
                result = items(*args, **kwargs)
                arrive()
                return result

            patch.setattr(queue, "items", slow_read)
        patch.setattr(store.job_directories, "open", slow_renewal)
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

        assert sibling.is_dir()
        queue.cancel(JOBS_QUEUE, "a", "stopped")
        clock += delay
        maintain_training_data(store, queue)
        assert not original.exists() and sibling.is_dir()

"""The sweep of training jobs: archives, deleted scenarios, uploads and retention."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactError, ArtifactPublicationError
from reef.artifact.backend import ArtifactBackend, StoredFiles
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.git_lfs_clone import remove_workspace
from reef.artifact.git_lfs_contents import GitLFSContents
from reef.control.data_access import maintain_training_data
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.core.work.jobs import (
    JobPayload,
    JobRequestSummary,
    StoredCheckpoint,
)
from reef.core.work.queue import FINAL_STATES, NewWork
from reef.core.work.training import (
    CHECKS_QUEUE,
    JOBS_QUEUE,
    RECORD_UPLOADS_KEY,
    STORED_CONTENT_KEY,
    job_kind,
    job_records_content,
)
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE, request_work
from reef.data.client import RemoteWorkQueue
from reef.execution.workers import ItemDeferredError
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data import store as data_module
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import (
    JobCheckPendingError,
)
from reef.train.service.job_queue import (
    SCENARIO_DELETED_ERROR,
    JobQueueComponent,
    archive_item_id,
)
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker, discard_ended_content
from tests.support.artifact_backend_plugin import TestArtifactBackend
from tests.support.coordination import memory_coordination
from tests.support.job_queue import (
    ACCEPT_ALL,
    HeldSteps,
    StepComponent,
    StepFacts,
    isolated_worker,
    job,
    queued_step,
    registered_backends,
    submit,
    wait_for,
)
from tests.support.trajectories import policy_trajectory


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
    selected = queue.job_records.retained("s", "j1")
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
    queue.append_progress(JOBS_QUEUE, "j1", "training-0", StoredCheckpoint.of(first).to_json(), number=0)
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
    assert backend.contents.materialize(queue.job_records.retained("s", "j1")).is_dir()
    worker.stop()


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
    records = backends("s").contents.materialize(queue.job_records.retained("s", "j1"))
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
        backends("s").contents.materialize(queue.job_records.retained("s", "j1")) / "weights.txt"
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
            backend.contents.materialize(queue.job_records.retained("s", job_id)) / "weights.txt"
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


def test_a_training_worker_refuses_a_queue_that_cannot_lock_its_jobs(tmp_path):
    with closing(RemoteWorkQueue("https://data.example.test", token="example")) as queue:
        assert queue.job_locks is None
        with pytest.raises(ValueError, match="lock its jobs"):
            TrainingJobWorker(
                StepComponent(tmp_path / "jobs"),
                queue,
                SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks")),
                registered_backends(tmp_path / "artifacts"),
                checks=ACCEPT_ALL,
                worker_id="worker",
            )

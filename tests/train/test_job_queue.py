"""Training jobs through the jobs queue: control adds them, a training worker runs them on the component."""

from __future__ import annotations

import shutil
import threading
import time
from contextlib import closing, suppress
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactError
from reef.artifact.backend import StoredFiles
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.trainers.job_loop import JobLoop, JobLoopState, RunningJob
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import InternalError
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.training_jobs import SavedCheckpoint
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
from reef.core.work.queue import NewWork
from reef.core.work.training import (
    CHECKS_QUEUE,
    JOBS_QUEUE,
    RECORD_UPLOADS_KEY,
    STORED_CONTENT_KEY,
    ExperimentRun,
    job_kind,
    job_records_content,
)
from reef.core.work.training_requests import REQUEST_CANCELLED_ERROR
from reef.execution.workers import ItemFailedError
from reef.observability.base import ExperimentTracker, TrainingExperimentContext, TrainingExperimentEvent
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.protocol.training.modalities import TEXT_AND_IMAGES, TEXT_ONLY
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkRefusedError
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import (
    JobCheckPendingError,
    JobDraft,
    ScenarioRoot,
    SnapshotStart,
)
from reef.train.service.job_queue import (
    SCENARIO_DELETED_ERROR,
    UNASKED_CHECK_ERROR,
    UNASKED_CHECK_SECONDS,
    JobExperimentRecorder,
    JobQueueComponent,
    cancel_request_jobs,
    cancel_scenario_jobs,
    checkpoint_content,
    job_json,
    resolved_job,
    scenario_jobs,
    unended_jobs,
)
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker, discard_ended_content
from reef.train.software import TRAINING_SOFTWARE_KEY, training_software
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref
from tests.support.job_queue import (
    ACCEPT_ALL,
    WAIT_SECONDS,
    HeldSteps,
    RefuseSecondStep,
    StepComponent,
    StepFacts,
    isolated_worker,
    job,
    noted_row_locks,
    queued_step,
    registered_backends,
    submit,
    wait_for,
)
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory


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
        entries.append(StoredCheckpoint.of(saved).to_json())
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
        assert [StoredCheckpoint.of(c).to_json() for c in view.status("j1").checkpoints] == expected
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
                JOBS_QUEUE, "j1", "worker", StoredCheckpoint.of(checkpoint).to_json(), number=number, claim=claim
            )
        status = JobQueueComponent(StepFacts(), queue).status("j1")
        assert status.state == "failed" and "conflicting saved checkpoints" in status.error
        assert job_json(queue.read(JOBS_QUEUE, "j1"))["checkpoints"] == [StoredCheckpoint.of(saved).to_json()]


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
    current = StoredCheckpoint.of(SavedCheckpoint(2, "/old/step-2", None, content="old:2")).to_json()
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

    software = {TRAINING_SOFTWARE_KEY: training_software(("reef",))}
    assert status.metrics == {"trained_steps": 2, "steps": 2}
    assert [cp.metrics for cp in status.checkpoints] == [{"loss": 1.0, **software}, {"loss": 0.5, **software}]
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
    # The commit keeps the software after the item is gone.
    assert publication.metrics[TRAINING_SOFTWARE_KEY] == training_software(("reef",))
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
        backend.contents.materialize(queue.job_records.retained("s", "j1")) / "weights.txt"
    ).read_text() == "step 1"
    selected = queue.job_records.retained("s", "j1")
    assert selected != paused_content
    with pytest.raises(ArtifactError):
        backend.contents.materialize(paused_content)
    deadline = time.time() + 1
    assert discard_ended_content(queue, backends, ended_before=deadline, give_up_before=0.0) == ()
    assert queue.maintenance.delete_final(finished_before=deadline) == 1
    assert queue.job_records.retained("s", "j1") == selected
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
            assert queue.job_records.retained("s", "j1") == job_records_content("j1")
        for old in reversed(lost):
            with pytest.raises(WorkLeaseLostError):
                queue.finish(JOBS_QUEUE, "j1", "worker", {}, claim=old)
        if failed:
            assert queue.fail(JOBS_QUEUE, "j1", "worker", "failed", retryable=True, claim=claim).final
        else:
            queue.finish(JOBS_QUEUE, "j1", "worker", {}, claim=claim)
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        expected = job_records_content("j1", created_sequence=original.created_sequence, attempt=len(previous) + 1)
        assert queue.job_records.retained("s", "j1") == (expected if present else None)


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
        assert queue.job_records.retained("s", "j1") is None
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        assert queue.job_records.retained("s", "j1") is None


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
        records = backends("s").contents.materialize(queue.job_records.retained("s", "j1"))
        assert (records / "weights.txt").read_text() == "step 1"

        # Cleanup is idempotent once it succeeds, even as idle polls keep running.
        for retry in range(1, failed_release_count + 2):
            assert not worker.run_once()
            assert released == [("j1", "cancelled", False)] * min(1 + retry, failed_release_count + 1)
            assert queue.read(JOBS_QUEUE, "j1") == item
            assert (records / "weights.txt").read_text() == "step 1"
        assert not worker.lost_runs and not worker.releasing_runs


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

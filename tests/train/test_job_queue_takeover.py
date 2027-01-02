"""Training jobs across worker restarts, takeovers, stops and cancellation."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactError
from reef.core.training_jobs import JobStatus, SavedCheckpoint, TrainingAttempt
from reef.core.work.jobs import (
    JobPayload,
)
from reef.core.work.queue import NewWork, WorkItem
from reef.core.work.training import (
    JOBS_QUEUE,
    RECORD_UPLOADS_KEY,
    job_kind,
    job_records_content,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import (
    RecoverableTrainingComponent,
)
from reef.train.service.job_queue import (
    JobQueueComponent,
    scenario_jobs,
)
from reef.train.service.worker import TrainingJobWorker
from tests.support.coordination import memory_coordination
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
    wait_for,
)
from tests.support.polling import wait_until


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


def wait_until_no_stop_is_pending(worker):
    """Wait as an operator does: a zero counts only when the worker counted it after this call."""
    called_at = time.monotonic()

    def settled():
        snapshot = worker.health_snapshot()
        age = snapshot["training_stops_age_seconds"]
        return snapshot["training_stops_pending"] == 0 and age < time.monotonic() - called_at - 0.001

    wait_until(settled)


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
            wait_until_no_stop_is_pending(second)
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
            wait_until_no_stop_is_pending(worker)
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
                wait_until_no_stop_is_pending(worker)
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
            selected = restored.job_records.retained("s", "j1")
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
            wait_until_no_stop_is_pending(worker)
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
            assert worker.health_snapshot()["training_stops_pending"] is None
            assert worker.stop_worker.count() == worker.health_snapshot()["training_stops_pending"] == 1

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
                # A store that does not answer is no reason to restart this process.
                healthy = snapshot["healthy"]
                patch.setattr(queue.training_stops, "counts", Mock(side_effect=ConnectionError("store down")))
                with pytest.raises(ConnectionError, match="store down"):
                    worker.stop_worker.run_round()
                snapshot = worker.health_snapshot()
                assert snapshot["training_stops_pending"] is None and snapshot["healthy"] is healthy
            now += 2**index

        with restart() as (queue, final, worker, _):
            worker.start()
            wait_until_no_stop_is_pending(worker)
            assert final.calls == [attempt] and not final.marker.exists()
            # The stop worker that ends by itself is a fault, and one that was told to stop is not.
            worker.stop_worker.begin_stop()
            wait_until(lambda: not worker.stop_worker.thread.is_alive())
            assert worker.health_snapshot()["healthy"] is False
            worker.begin_stop()
            assert worker.health_snapshot()["healthy"] is True
        with restart() as (queue, replay, worker, _):
            now += 60
            worker.stop_worker.run_round()
            assert not replay.calls and not queue.training_stops.pending(attempt)
            assert replay.fence(predecessor).exists() and replay.fence(attempt).exists()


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
                backends("s").contents.materialize(queue.job_records.retained("s", "j1")) / "weights.txt"
            ).read_text() == "step 1"
    finally:
        first.release.set()
        worker.stop()
        if isinstance(replacement, HeldSteps):
            replacement.release.set()
        if successor is not worker:
            successor.stop()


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
        assert worker.backends("s").contents.materialize(queue.job_records.retained("s", "j2")).is_dir()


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
                    for part, operation in ((queue, "fail"), (queue, "read"), (queue.job_locks, "hold")):
                        outage.setattr(part, operation, Mock(side_effect=OSError(f"no answer to {operation}")))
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
        hold = queue.job_locks.hold

        @contextmanager
        def retry_then_lock(job_id: str) -> Iterator[WorkItem | None]:
            monkeypatch.setattr(queue.job_locks, "hold", hold)
            assert queue.retry(JOBS_QUEUE, "j1").state == "queued"
            if is_adopted:
                # Another service shares the jobs directory, and so the run.
                assert queue.take(JOBS_QUEUE, "other", [job_kind("steps")], run_scope=component.run_scope) is not None
            with hold(job_id) as current:
                yield current

        lost = queue.take(JOBS_QUEUE, "training", [job_kind("steps")], run_scope=component.run_scope)
        component.submit(job("j1"))

        for is_adopted in adoptions:
            queue.cancel(JOBS_QUEUE, "j1", "cancelled")
            monkeypatch.setattr(queue.job_locks, "hold", retry_then_lock)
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

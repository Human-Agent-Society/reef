"""LocalJobComponent: durable submission, one job at a time or concurrent jobs, cancellation, close and resume after a
restart."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE, RUN_LOCK_FILE, LocalJobComponent
from tests.support.local_jobs import WAIT_SECONDS, GatedComponent, close_during_run, on_host, training_job, wait_ended
from tests.support.polling import wait_until


def result_write_fails_once(monkeypatch, component: LocalJobComponent, job_id: str) -> list[float]:
    """The first write of ``job_id``'s result raises ``ENOSPC``; later writes of any file go through."""
    directory = component.job_directory(job_id)
    original = local_jobs.write_json
    attempts: list[float] = []

    def write(path: Path, value: Any) -> None:
        if path == directory / RESULT_FILE:
            attempts.append(time.monotonic())
            if len(attempts) == 1:
                raise OSError(28, "No space left on device")
        original(path, value)

    monkeypatch.setattr(local_jobs, "write_json", write)
    return attempts


@pytest.fixture
def make_component() -> Iterator[Callable[..., GatedComponent]]:
    made: list[GatedComponent] = []

    def build(jobs_root: Path, **options: Any) -> GatedComponent:
        component = GatedComponent(jobs_root, **options)
        made.append(component)
        return component

    yield build
    for component in made:
        component.allow_save.set()
        component.close()


@pytest.mark.integration
@pytest.mark.parametrize("concurrent", [False, True], ids=["serial", "concurrent"])
def test_retry_writes_the_original_result_once_and_the_worker_keeps_serving(
    tmp_path, make_component, monkeypatch, concurrent
):
    """#3302: a full disk must neither replay the training run nor strand the next job."""
    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    component = make_component(tmp_path, checkpoint_count=2, gated=True, concurrent=concurrent)
    attempts = result_write_fails_once(monkeypatch, component, "a")
    component.start_jobs()
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    component.submit(training_job("b"))
    assert (component.job_directory("a") / JOB_FILE).is_file()
    if concurrent:
        # Hold both runs before the first checkpoint.
        wait_until(lambda: component.runs == ["a", "b"])
        assert component.status("b").state == "running"
    assert component.status("a").state == "running"
    assert not (component.job_directory("a") / RESULT_FILE).exists()
    component.allow_save.set()
    wait_ended(component, "a")
    wait_ended(component, "b")

    first, retry = attempts
    assert retry - first >= local_jobs.RETRY_SECONDS
    status = component.status("a")
    assert (status.state, status.error) == ("finished", None)
    for step, checkpoint in enumerate(status.checkpoints, start=1):
        path = str(component.job_directory("a") / f"step-{step}")
        assert checkpoint == SavedCheckpoint(step, path, path, {"loss": 1.0 / step})
    assert len(status.checkpoints) == 2
    assert status.metrics == {"trained_steps": 2, "steps": 2}
    assert component.runs == ["a", "b"]
    assert component.status("b").state == "finished"


@pytest.mark.integration
@pytest.mark.parametrize("start_first", [False, True])
def test_duplicate_submissions_before_during_and_after_execution_run_exactly_once(
    tmp_path, make_component, start_first
):
    component = make_component(tmp_path, gated=True)
    if start_first:
        component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("a"))
    if not start_first:
        component.start_jobs()
    wait_until(lambda: component.runs == ["a"])
    component.submit(training_job("a"))
    component.allow_save.set()
    wait_ended(component, "a")
    finished = component.status("a")
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    wait_ended(component, "b")
    assert component.runs == ["a", "b"]
    assert component.status("a") == finished


@pytest.mark.integration
def test_a_rejected_job_leaves_no_claim_and_can_run_once_its_backend_supports_the_input(tmp_path, make_component):
    component = make_component(tmp_path)
    with pytest.raises(KeyError):
        component.status("missing")
    component.start_jobs()

    with pytest.raises(ValueError, match="cannot train"):
        component.submit(training_job("a", invalid=True))

    assert not (component.job_directory("a") / JOB_FILE).exists()
    assert list(component.queue) == []
    with pytest.raises(KeyError):
        component.status("a")
    # The refused job left nothing to run: the next job is the only run.
    component.submit(training_job("b"))
    wait_ended(component, "b")
    assert component.runs == ["b"]
    for absent in ("a", "missing"):
        with pytest.raises(KeyError):
            component.status(absent)
        assert not (component.job_directory(absent) / JOB_FILE).exists()

    job = training_job("a")
    with_images = replace(job, data=replace(job.data, modalities=frozenset({"text", "image"})))
    with pytest.raises(ValueError, match=r"hold \['image'\], and the gated backend trains on \['text'\]"):
        component.submit(with_images)
    assert not component.job_directory("a").exists()
    component.facts.modalities = frozenset({"text", "image"})
    component.submit(with_images)
    wait_ended(component, "a")
    assert component.status("a").state == "finished"
    assert component.runs == ["b", "a"]
    assert read_json(component.job_directory("a") / JOB_FILE)["data"]["modalities"] == ["image", "text"]


@pytest.mark.integration
@pytest.mark.parametrize("concurrent", [False, True])
def test_a_retry_owns_the_original_result_until_publication_and_rejects_duplicate_claims(
    tmp_path, make_component, monkeypatch, concurrent
):
    # The serial worker keeps the result at the head of its queue. A concurrent one lets the next run finish.
    previous = make_component(tmp_path)
    job = training_job("a")
    previous.submit(job)
    previous.close()
    component = make_component(tmp_path, gated=True, concurrent=concurrent)
    result = component.job_directory("a") / RESULT_FILE
    attempts = []
    blocked = threading.Event()
    blocked.set()

    def refuse_result(path, value):
        if path == result:
            attempts.append(value)
            if blocked.is_set():
                raise OSError(28, "No space left on device")
        write_json(path, value)

    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    monkeypatch.setattr(local_jobs, "write_json", refuse_result)
    component.start_jobs(resume_existing=False)
    component.submit(job)
    assert component.started.wait(WAIT_SECONDS)
    component.submit(job)
    with component.jobs_lock:
        assert component.active_jobs == {"a"} and not component.queue and not component.adopted_submissions
    component.submit(training_job("b"))
    component.allow_save.set()
    if concurrent:
        wait_ended(component, "b")

    def duplicate_during_retry():
        with component.jobs_lock:
            if len(attempts) < 2 or "a" not in (component.active_jobs if concurrent else component.queue):
                return False
            component.submit(job)
            assert component.active_jobs == ({"a"} if concurrent else set())
            assert list(component.queue) == ([] if concurrent else ["a", "b"])
            assert component.runs == (["a", "b"] if concurrent else ["a"])
            assert set(component.adopted_submissions) == (set() if concurrent else {"b"})
            return True

    wait_until(duplicate_during_retry)
    assert component.job_thread.is_alive()
    assert not result.exists() and component.status("a").state == "running"
    blocked.clear()
    wait_ended(component, "a")
    wait_ended(component, "b")
    component.submit(job)
    component.close()
    assert not component.active_jobs and not component.queue
    assert not component.unwritten_results and not component.adopted_submissions
    assert component.runs == ["a", "b"]
    assert component.status("a").state == component.status("b").state == "finished"
    assert attempts == [{"state": "finished", "metrics": {"trained_steps": 1, "steps": 1}}] * len(attempts)
    assert read_json(result) == attempts[0]


@pytest.mark.integration
@pytest.mark.parametrize("takeover", ["restart", "submit"])
def test_closing_during_a_save_hands_only_the_durable_prefix_to_the_next_worker(
    tmp_path, make_component, monkeypatch, takeover
):
    worker = make_component(tmp_path, checkpoint_count=2, gated=True)
    attempts = result_write_fails_once(monkeypatch, worker, "a")
    if takeover == "submit":
        successor = make_component(tmp_path, checkpoint_count=2)
        successor.start_jobs(resume_existing=False)
    job = training_job("a")
    worker.start_jobs(resume_existing=False)
    worker.submit(job)
    assert worker.started.wait(WAIT_SECONDS)
    close_during_run(worker, "a")
    directory = worker.job_directory("a")
    assert not attempts and not (directory / RESULT_FILE).exists()
    assert (directory / CHECKPOINTS_FILE).is_file()
    assert worker.status("a").state == "running"
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(training_job("b"))
    assert not worker.job_directory("b").exists()

    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.01)
    if takeover == "submit":
        assert not successor.runs and not successor.queue
        successor.submit(job)
    else:
        successor = make_component(tmp_path, checkpoint_count=2)
        successor.start_jobs()
    wait_ended(successor, "a")
    successor.close()
    assert len(attempts) == 2
    assert successor.runs == ["a"] and successor.resumed_from == {"a": 1}
    assert not successor.adopted_submissions and not successor.unwritten_results
    assert successor.status("a").state == "finished"
    assert [checkpoint.step for checkpoint in successor.status("a").checkpoints] == [1, 2]


@pytest.mark.integration
def test_cancellation_fences_a_late_save_and_both_kinds_of_queued_submission_across_restart(tmp_path, make_component):
    previous = make_component(tmp_path)
    adopted = training_job("adopted")
    previous.submit(adopted)
    previous.close()
    worker = make_component(tmp_path, gated=True, checkpoint_count=3)
    active = training_job("active")
    fresh = training_job("fresh")
    worker.submit(active)
    worker.submit(fresh)
    worker.submit(adopted)
    worker.submit(training_job("next"))
    assert "adopted" in worker.adopted_submissions
    worker.cancel("fresh")
    worker.cancel("adopted")
    assert list(worker.queue) == ["active", "next"]
    assert set(worker.adopted_submissions) == {"active", "next"}
    worker.start_jobs()
    assert worker.started.wait(WAIT_SECONDS)
    directory = worker.job_directory("active")
    assert not worker.stopping(directory)
    worker.cancel("active")
    assert worker.stopping(directory)
    assert worker.status("active") == JobStatus("active", "failed", error="cancelled")
    worker.allow_save.set()
    wait_ended(worker, "next")
    worker.close()
    assert worker.runs == ["active", "next"]
    assert not worker.adopted_submissions
    restarted = make_component(tmp_path)
    restarted.start_jobs()
    for job in (active, fresh, adopted):
        restarted.submit(job)
        assert restarted.status(job.job_id) == JobStatus(job.job_id, "failed", error="cancelled")
    restarted.submit(training_job("last"))
    wait_ended(restarted, "last")
    assert restarted.runs == ["last"]


def start_lock_holder(lock_path: Path) -> subprocess.Popen[str]:
    """Start a subprocess that holds an exclusive flock on ``lock_path`` until stdin receives a command."""
    script = (
        "import fcntl, json, os, sys\n"
        "from pathlib import Path\n"
        "lock_path = Path(sys.argv[1])\n"
        "fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o660)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('locked', flush=True)\n"
        "command = sys.stdin.readline().strip()\n"
        "if command == 'finish':\n"
        "    target = lock_path.with_name('result.json')\n"
        "    tmp = lock_path.with_name('result.json.tmp')\n"
        "    tmp.write_text(json.dumps({'state': 'finished', 'metrics': {'owner': 1}}), encoding='utf-8')\n"
        "    os.replace(tmp, target)\n"
        "os.close(fd)\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "locked"
    return process


def release_lock_holder(process: subprocess.Popen[str], command: str = "release") -> None:
    if process.poll() is None:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.write(f"{command}\n")
            process.stdin.flush()
            process.stdin.close()
        process.wait(timeout=WAIT_SECONDS)


def assert_used_submission(worker, job):
    job_id = job.job_id
    assert worker.status(job_id).state == "finished"
    assert worker.seen_data[job_id] == job.data.path
    assert worker.seen_task_paths[job_id] == job.data.task_paths
    assert worker.seen_starts[job_id] == job.start
    assert job_id not in worker.adopted_submissions
    record = read_json(worker.job_directory(job_id) / JOB_FILE)
    assert record is not None
    assert record["start"] == job.start
    assert record["data"] == {
        **job.data.to_dict(),
        "path": str(job.data.path),
        "task_paths": list(map(str, job.data.task_paths)),
    }


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
@pytest.mark.parametrize("ending", ["finish", "release", "crash", "cancel", "close"])
def test_a_contender_can_only_publish_after_the_lock_owner_leaves_an_unfinished_job(
    tmp_path, make_component, ending, monkeypatch
):
    import fcntl

    contended = threading.Event()
    flock = fcntl.flock

    def observe(descriptor, operation):
        try:
            return flock(descriptor, operation)
        except BlockingIOError:
            if operation & fcntl.LOCK_NB:
                contended.set()
            raise

    monkeypatch.setattr(fcntl, "flock", observe)
    first = make_component(tmp_path)
    job = training_job("a")
    first.submit(on_host(job, tmp_path / "first", tasks=0))
    first.close()
    directory = first.job_directory("a")
    before = read_json(directory / JOB_FILE)
    holder = start_lock_holder(directory / RUN_LOCK_FILE)
    try:
        contender = make_component(tmp_path)
        adopted = on_host(job, tmp_path / "second", tasks=2)
        contender.start_jobs(resume_existing=False)
        contender.submit(adopted)
        contender.submit(training_job("b"))
        wait_until(lambda: "a" in contender.active_jobs)
        assert contended.wait(WAIT_SECONDS)
        assert not contender.started.is_set()
        assert not contender.runs and read_json(directory / JOB_FILE) == before
        if ending == "close":
            closer = threading.Thread(target=contender.close)
            closer.start()
            closer.join(WAIT_SECONDS)
            assert not closer.is_alive() and holder.poll() is None
            assert not contender.runs and not contender.active_jobs and not contender.adopted_submissions.get("a")
            assert not (directory / RESULT_FILE).exists() and read_json(directory / JOB_FILE) == before
            release_lock_holder(holder)
            contender = make_component(tmp_path)
            contender.submit(adopted)
            contender.start_jobs()
        elif ending == "cancel":
            contender.cancel("a")
            wait_ended(contender, "b")
            assert holder.poll() is None
        elif ending == "crash":
            holder.kill()
            holder.wait(timeout=WAIT_SECONDS)
        else:
            release_lock_holder(holder, ending)
        wait_ended(contender, "a")
        wait_ended(contender, "b")
        contender.close()
        assert not contender.active_jobs and not contender.adopted_submissions
        assert contender.status("b").state == "finished"
        if ending in ("finish", "cancel"):
            assert contender.runs == ["b"] and read_json(directory / JOB_FILE) == before
            expected = (
                JobStatus("a", "finished", metrics={"owner": 1})
                if ending == "finish"
                else JobStatus("a", "failed", error="cancelled")
            )
            assert contender.status("a") == expected
        else:
            assert contender.runs == ["a", "b"]
            assert_used_submission(contender, adopted)
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=WAIT_SECONDS)


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
def test_two_live_workers_share_one_result_then_switch_roles_on_the_next_claim(tmp_path, make_component):
    first = make_component(tmp_path, checkpoint_count=2, gated=True)
    second = make_component(tmp_path, checkpoint_count=2, gated=True)
    first.start_jobs(resume_existing=False)
    second.start_jobs(resume_existing=False)
    for name, owner, other in (("a", first, second), ("b", second, first)):
        job = training_job(name)
        owner.allow_save.clear()
        owner.started.clear()
        owner.submit(on_host(job, tmp_path / "owner"))
        assert owner.started.wait(WAIT_SECONDS)
        other.started.clear()
        other.submit(on_host(job, tmp_path / "other"))
        wait_until(lambda name=name, other=other: name in other.active_jobs)
        assert not other.started.wait(0.2) and name not in other.runs
        owner.allow_save.set()
        wait_ended(owner, name)
        wait_until(lambda owner=owner, other=other: not owner.active_jobs and not other.active_jobs)
        assert not other.adopted_submissions
        assert owner.status(name) == other.status(name)
        assert [checkpoint.step for checkpoint in other.status(name).checkpoints] == [1, 2]
        assert_used_submission(owner, on_host(job, tmp_path / "owner"))
    assert first.runs == ["a"] and second.runs == ["b"]


@pytest.mark.integration
def test_a_queued_resumption_and_a_fresh_job_keep_this_hosts_paths_across_a_competing_rewrite(
    tmp_path, make_component
):
    original = make_component(tmp_path)
    resumed, fresh = training_job("resumed"), training_job("fresh")
    original.submit(training_job("blocker"))
    original.submit(on_host(resumed, tmp_path / "original"))
    original.close()
    for timestamp, name in enumerate(["blocker", "resumed"], start=1_000_000_000):
        os.utime(original.job_directory(name) / JOB_FILE, (timestamp, timestamp))
    worker = make_component(tmp_path, gated=True, checkpoint_count=2)
    worker.start_jobs()
    assert worker.started.wait(WAIT_SECONDS)
    with worker.jobs_lock:
        assert list(worker.queue) == ["resumed"] and not worker.adopted_submissions
    host = tmp_path / "local"
    worker.submit(on_host(resumed, host))
    worker.submit(on_host(fresh, host))
    with worker.jobs_lock:
        assert list(worker.queue) == ["resumed", "fresh"]
        assert set(worker.adopted_submissions) == {"resumed", "fresh"}

    competitor = make_component(tmp_path, gated=True)
    competitor.start_jobs(resume_existing=False)
    remote = on_host(fresh, tmp_path / "remote")
    competitor.submit(remote)
    assert competitor.started.wait(WAIT_SECONDS)
    close_during_run(competitor, "fresh")
    directory = worker.job_directory("fresh")
    assert not (directory / RESULT_FILE).exists()
    rewritten = read_json(directory / JOB_FILE)
    assert rewritten["start"] == remote.start and rewritten["data"]["path"] == str(remote.data.path)

    worker.submit(on_host(fresh, host))
    worker.allow_save.set()
    wait_ended(worker, "fresh")
    assert worker.runs == ["blocker", "resumed", "fresh"]
    assert worker.resumed_from == {"blocker": 0, "resumed": 0, "fresh": 1}
    assert_used_submission(worker, on_host(resumed, host))
    assert_used_submission(worker, on_host(fresh, host))


@pytest.mark.integration
@pytest.mark.parametrize("action", ["cancel", "close"])
def test_a_failing_adoption_cannot_revive_a_withdrawn_claim_and_a_restart_observes_the_winner(
    tmp_path, make_component, monkeypatch, action
):
    previous = make_component(tmp_path)
    job = training_job("a")
    previous.submit(on_host(job, tmp_path / "previous"))
    previous.close()
    current = make_component(tmp_path)
    directory = current.job_directory("a")
    original = read_json(directory / JOB_FILE)
    publishing = threading.Event()
    finish = threading.Event()
    retries = []

    def fail_publication(directory, submitted):
        publishing.set()
        if not finish.wait(WAIT_SECONDS):
            raise TimeoutError("publication was never released")
        raise OSError("temporary storage error")

    monkeypatch.setattr(current, "publish_adopted_job", fail_publication)
    monkeypatch.setattr(current, "retry_job", lambda *args, **kwargs: retries.append(args))
    current.start_jobs(resume_existing=False)
    current.submit(on_host(job, tmp_path / "current"))
    assert publishing.wait(WAIT_SECONDS)
    try:
        if action == "cancel":
            current.cancel("a")
        else:
            closer = threading.Thread(target=current.close)
            closer.start()
            wait_until(lambda: current.stopping(directory))
    finally:
        finish.set()
    if action == "close":
        closer.join(WAIT_SECONDS)
        assert not closer.is_alive()
    wait_until(lambda: not current.active_jobs)
    current.close()
    assert not retries and not current.queue and not current.runs and not current.adopted_submissions
    assert read_json(directory / JOB_FILE) == original
    restarted = make_component(tmp_path)
    if action == "cancel":
        assert current.status("a") == JobStatus("a", "failed", error="cancelled")
    else:
        assert not (directory / RESULT_FILE).exists() and current.status("a").state == "running"
    restarted.start_jobs()
    restarted.submit(training_job("b"))
    wait_ended(restarted, "b")
    assert restarted.runs == (["b"] if action == "cancel" else ["a", "b"])
    if action == "close":
        assert_used_submission(restarted, on_host(job, tmp_path / "previous"))


@pytest.mark.integration
@pytest.mark.parametrize(
    "failure",
    [
        "publish_job_file",
        pytest.param("open_run_lock", marks=pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")),
    ],
)
def test_an_unstartable_job_yields_to_ready_work_without_losing_its_submission(
    tmp_path, make_component, monkeypatch, failure
):

    first = make_component(tmp_path)
    base_job = training_job("a")
    first.submit(on_host(base_job, tmp_path / "first", tasks=0))
    first.close()
    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    second = make_component(tmp_path)
    job_a_dir = second.job_directory("a")
    blocked = threading.Event()
    blocked.set()
    failed = threading.Event()
    attempts = 0
    if failure == "publish_job_file":
        original_write = local_jobs.write_json

        def fail_job_file(path: Path, value: Any) -> None:
            nonlocal attempts
            if path == job_a_dir / JOB_FILE and blocked.is_set():
                attempts += 1
                failed.set()
                raise OSError("persistent job file error")
            original_write(path, value)

        monkeypatch.setattr(local_jobs, "write_json", fail_job_file)
    else:
        original_open = os.open

        def fail_run_lock(path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
            nonlocal attempts
            if isinstance(path, (str, os.PathLike)) and Path(path) == job_a_dir / RUN_LOCK_FILE and blocked.is_set():
                attempts += 1
                failed.set()
                raise PermissionError(13, "Permission denied")
            return original_open(path, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(os, "open", fail_run_lock)

    adopted = on_host(base_job, tmp_path / "second")
    second.submit(adopted)
    second.submit(training_job("b"))
    second.submit(training_job("c"))
    second.start_jobs(resume_existing=False)

    assert failed.wait(WAIT_SECONDS)
    wait_ended(second, "c")
    assert second.status("b").state == second.status("c").state == "finished"
    assert second.runs == ["b", "c"] and attempts >= 1
    assert not (job_a_dir / RESULT_FILE).exists() and second.status("a").state == "running"

    def job_a_waiting_with_adoption():
        with second.jobs_lock:
            return attempts >= 2 and "a" in second.adopted_submissions and list(second.queue) == ["a"]

    wait_until(job_a_waiting_with_adoption)
    second.submit(adopted)
    blocked.clear()
    wait_ended(second, "a")
    second.close()
    assert not second.active_jobs and not second.queue and not second.adopted_submissions
    assert second.runs == ["b", "c", "a"]
    assert_used_submission(second, adopted)


@pytest.mark.integration
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
def test_restart_after_process_death_during_result_write_keeps_all_saved_steps(tmp_path, make_component):
    script = """
from pathlib import Path
import sys
import threading
from reef.train import local_jobs
from tests.support.local_jobs import GatedComponent, training_job

root = Path(sys.argv[1])
worker = GatedComponent(root, checkpoint_count=2)
original = local_jobs.write_json
def pause_result(path, value):
    if path == worker.job_directory("a") / local_jobs.RESULT_FILE:
        (root / "publishing").touch()
        threading.Event().wait()
    original(path, value)
local_jobs.write_json = pause_result
worker.start_jobs(resume_existing=False)
worker.submit(training_job("a"))
threading.Event().wait()
"""
    worker = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], cwd=Path(__file__).resolve().parents[2])
    successor = make_component(tmp_path, checkpoint_count=2)
    directory = successor.job_directory("a")
    try:
        wait_until(
            lambda: (tmp_path / "publishing").exists() or worker.poll() is not None, timeout_seconds=WAIT_SECONDS
        )
        assert worker.poll() is None
        assert not (directory / RESULT_FILE).exists()
        saved = (directory / CHECKPOINTS_FILE).read_bytes()
    finally:
        worker.kill()
        worker.wait(timeout=WAIT_SECONDS)
    successor.start_jobs()
    wait_ended(successor, "a")
    successor.close()
    assert successor.resumed_from == {"a": 2}
    assert successor.status("a").state == "finished"
    assert [checkpoint.step for checkpoint in successor.status("a").checkpoints] == [1, 2]
    assert (directory / CHECKPOINTS_FILE).read_bytes() == saved

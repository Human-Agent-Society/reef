"""LocalJobComponent: durable submission, one job at a time or concurrent jobs, cancellation, close and resume after a
restart."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.core.training_jobs import SavedCheckpoint
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataReader, LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.local_jobs import (
    CHECKPOINTS_FILE,
    JOB_FILE,
    RESULT_FILE,
    RETRY_SECONDS,
    RUN_LOCK_FILE,
    JobPublicationError,
    LocalJobComponent,
    saved_checkpoints,
)

WAIT_SECONDS = 60.0


def result_write_fails_once(monkeypatch, component: LocalJobComponent, job_id: str) -> None:
    """The first write of ``job_id``'s result raises ``ENOSPC``; later writes of any file go through."""
    directory = component.job_directory(job_id)
    original = local_jobs.write_json
    refused: list[Path] = []

    def write(path: Path, value: Any) -> None:
        if path == directory / RESULT_FILE and not refused:
            refused.append(path)
            raise OSError(28, "No space left on device")
        original(path, value)

    monkeypatch.setattr(local_jobs, "write_json", write)


class GatedFacts(LocalFacts):
    """The facts of ``GatedComponent``: ``concurrent_jobs`` is ``concurrent``."""

    name = "gated"

    def __init__(self, concurrent: bool) -> None:
        self.concurrent_jobs = concurrent


class GatedComponent(LocalJobComponent):
    """Saves ``checkpoint_count`` checkpoints per job; while ``gate`` is clear, each save waits for it.

    ``started`` is set once a run begins. A job with ``{"fail": true}`` raises in
    ``run``, and one with ``{"fail_with_metrics": true}`` raises with its metrics; a job with
    ``{"invalid": true}`` fails ``check_job``. ``runs`` lists
    the run job IDs in order, and ``resumed_from`` the checkpoints each run found.
    """

    def __init__(
        self, jobs_root: Path, *, checkpoint_count: int = 1, gated: bool = False, concurrent: bool = False
    ) -> None:
        super().__init__(GatedFacts(concurrent), jobs_root)
        self.checkpoint_count = checkpoint_count
        self.gate = threading.Event()
        if not gated:
            self.gate.set()
        self.started = threading.Event()
        self.runs: list[str] = []
        self.resumed_from: dict[str, int] = {}
        self.seen_data: dict[str, Path] = {}
        self.seen_task_paths: dict[str, tuple[Path, ...]] = {}
        self.seen_starts: dict[str, str] = {}

    def root_start(self, root: ScenarioRoot) -> str:
        return "gated:base"

    def import_start(self, artifact_dir: Path) -> str:
        return str(artifact_dir)

    def check_job(self, job: TrainingJob) -> None:
        if job.parameters.get("invalid"):
            raise ValueError("this component cannot train the job")

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        self.runs.append(job.job_id)
        self.seen_data[job.job_id] = job.data.path
        self.seen_task_paths[job.job_id] = job.data.task_paths
        self.seen_starts[job.job_id] = job.start
        self.started.set()
        earlier = self.saved(directory)
        self.resumed_from[job.job_id] = len(earlier)
        if job.parameters.get("fail"):
            raise RuntimeError("boom")
        if job.parameters.get("fail_with_metrics"):
            raise JobFailedWithMetricsError("refused", {"rollout_rewards": {"add": [1.0]}})
        for step in range(len(earlier) + 1, self.checkpoint_count + 1):
            if not self.gate.wait(WAIT_SECONDS):
                raise TimeoutError("the test never opened the gate")
            path = str(directory / f"step-{step}")
            self.save_checkpoint(directory, SavedCheckpoint(step, path, path, {"loss": 1.0 / step}))
            if self.stopping(directory):
                break
        return {"steps": len(self.saved(directory))}


def training_job(job_id: str, **parameters: bool) -> TrainingJob:
    data = JobData(job_id, (policy_trajectory(f"s-{job_id}", (1, 2, 3), (1, 1), (-0.1, -0.2), 1.0, artifact_id="v1"),))
    return TrainingJob(job_id, "gated", "gated:base", job_data_ref(data), parameters, scenario="s")


def wait_ended(component: LocalJobComponent, job_id: str) -> None:
    wait_until(lambda: component.status(job_id).state != "running", timeout_seconds=WAIT_SECONDS)


@pytest.fixture
def make_component() -> Iterator[Callable[..., GatedComponent]]:
    made: list[GatedComponent] = []

    def build(jobs_root: Path, **options: Any) -> GatedComponent:
        component = GatedComponent(jobs_root, **options)
        made.append(component)
        return component

    yield build
    for component in made:
        component.gate.set()
        component.close()


@pytest.mark.unit
def test_a_failed_result_write_is_tried_again_before_the_next_job(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path, checkpoint_count=2)
    component.start_jobs()
    result_write_fails_once(monkeypatch, component, "a")
    component.submit(training_job("a"))
    component.submit(training_job("b"))

    # The write failed; the job thread lives on and writes the same result after its retry delay.
    wait_ended(component, "a")
    wait_ended(component, "b")

    status = component.status("a")
    assert (status.state, status.error) == ("finished", None)
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]
    assert status.metrics == {"steps": 2}
    assert component.runs == ["a", "b"]
    assert component.status("b").state == "finished"


@pytest.mark.unit
def test_a_failed_result_write_keeps_the_job_running_until_the_retry(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path, gated=True, checkpoint_count=3)
    component.start_jobs()
    result_write_fails_once(monkeypatch, component, "a")
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    # The gate holds the run before its first checkpoint: the job is running and has no result yet.
    assert component.status("a").state == "running"
    assert not (component.job_directory("a") / RESULT_FILE).exists()

    # Let the run end in its failed result write; the result lands after the retry delay, without a restart.
    component.gate.set()
    wait_ended(component, "a")
    assert component.runs == ["a"], "a job that ended must not run again"
    assert component.status("a").state == "finished"


@pytest.mark.unit
def test_a_failed_result_write_waits_the_retry_seconds_before_the_next_try(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path, gated=True)
    component.start_jobs()
    result_write_fails_once(monkeypatch, component, "a")
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    component.gate.set()
    # The run ends in its failed result write. The job is now waiting for its retry delay: still no result.
    wait_until(
        lambda: component.runs == ["a"] and not (component.job_directory("a") / RESULT_FILE).exists(),
        timeout_seconds=WAIT_SECONDS,
    )
    component.gate.set()
    wait_ended(component, "a")
    assert component.runs == ["a"], "a job that ended must not run again"
    assert component.status("a").state == "finished"


@pytest.mark.unit
def test_a_failed_result_write_of_a_concurrent_component_is_tried_again(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path, gated=True, concurrent=True)
    component.start_jobs()
    result_write_fails_once(monkeypatch, component, "a")
    component.submit(training_job("a"))

    assert component.started.wait(WAIT_SECONDS)
    component.gate.set()
    wait_ended(component, "a")
    assert component.runs == ["a"], "a job that ended must not run again"
    assert component.status("a").state == "finished"


@pytest.mark.unit
def test_submitted_job_is_durable_runs_and_finishes_with_checkpoints(tmp_path, make_component):
    component = make_component(tmp_path, checkpoint_count=2, gated=True)
    component.start_jobs()
    component.submit(training_job("a"))

    assert (component.job_directory("a") / JOB_FILE).is_file()
    assert component.started.wait(WAIT_SECONDS)
    assert component.status("a").state == "running"
    component.gate.set()
    wait_ended(component, "a")

    status = component.status("a")
    assert status.state == "finished"
    assert status.error is None
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]
    assert status.checkpoints[1].path == str(component.job_directory("a") / "step-2")
    assert status.checkpoints[0].metrics == {"loss": 1.0}
    assert status.metrics == {"steps": 2}


@pytest.mark.unit
def test_a_result_write_error_does_not_end_the_job_thread(tmp_path, make_component, monkeypatch):
    """#3302: one failed write of a result leaves the job running; the thread writes it again and then runs the other jobs."""
    component = make_component(tmp_path)
    result_write_fails_once(monkeypatch, component, "a")
    component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("b"))

    wait_ended(component, "a")
    wait_ended(component, "b")

    assert component.runs == ["a", "b"]
    assert component.status("a").state == "finished"
    assert component.status("b").state == "finished"


@pytest.mark.unit
def test_a_result_write_error_keeps_the_job_at_the_front_of_the_queue(tmp_path, make_component, monkeypatch):
    """While the disk stays full, the write is tried again after the retry delay and the other jobs wait behind it."""
    component = make_component(tmp_path, gated=True)
    blocked = threading.Event()
    blocked.set()
    refused: list[Path] = []

    def refuse_result(path, value):
        if path.name == RESULT_FILE and blocked.is_set():
            refused.append(path)
            raise OSError("no space left on device")
        write_json(path, value)

    monkeypatch.setattr(local_jobs, "write_json", refuse_result)
    component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    assert component.started.wait(WAIT_SECONDS)
    component.gate.set()

    def retried_and_requeued() -> bool:
        with component.jobs_lock:
            return len(refused) >= 2 and component.runs == ["a"] and list(component.queue) == ["a", "b"]

    wait_until(retried_and_requeued, timeout_seconds=2 * RETRY_SECONDS + WAIT_SECONDS)
    assert component.status("a").state == "running"

    blocked.clear()
    component.gate.set()
    wait_ended(component, "a")
    wait_ended(component, "b")
    assert (component.status("a").state, component.status("b").state) == ("finished", "finished")


@pytest.mark.unit
def test_a_failed_result_write_keeps_the_error_of_a_failed_run(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path)
    result_write_fails_once(monkeypatch, component, "a")
    component.start_jobs()
    component.submit(training_job("a", fail_with_metrics=True))
    wait_ended(component, "a")

    status = component.status("a")
    assert (status.state, status.error) == ("failed", "JobFailedWithMetricsError: refused")
    assert status.metrics == {"rollout_rewards": {"add": [1.0]}}
    assert component.runs == ["a"]


@pytest.mark.unit
def test_a_result_write_error_does_not_resubmit_a_closed_component(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path, checkpoint_count=2, gated=True)
    result_write_fails_once(monkeypatch, component, "a")
    component.start_jobs()
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    directory = component.job_directory("a")

    closer = threading.Thread(target=component.close)
    closer.start()
    wait_until(lambda: component.stopping(directory), timeout_seconds=WAIT_SECONDS)
    component.gate.set()
    closer.join(WAIT_SECONDS)

    assert not closer.is_alive()
    assert component.job_thread is None or not component.job_thread.is_alive()


@pytest.mark.unit
def test_failing_run_ends_failed_with_the_error_text(tmp_path, make_component):
    component = make_component(tmp_path)
    component.start_jobs()
    component.submit(training_job("a", fail=True))
    wait_ended(component, "a")

    status = component.status("a")
    assert status.state == "failed"
    assert status.error == "RuntimeError: boom"
    assert status.metrics == {}


@pytest.mark.unit
def test_a_run_that_fails_with_metrics_reports_them(tmp_path, make_component):
    component = make_component(tmp_path)
    component.start_jobs()
    component.submit(training_job("a", fail_with_metrics=True))
    wait_ended(component, "a")

    status = component.status("a")
    assert (status.state, status.error) == ("failed", "JobFailedWithMetricsError: refused")
    assert status.metrics == {"rollout_rewards": {"add": [1.0]}}


@pytest.mark.unit
def test_resubmitting_a_job_id_runs_it_once(tmp_path, make_component):
    component = make_component(tmp_path, gated=True)
    component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("a"))
    component.gate.set()
    wait_ended(component, "a")
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    wait_ended(component, "b")

    assert component.runs == ["a", "b"]


@pytest.mark.unit
def test_job_submitted_before_start_jobs_runs_once(tmp_path, make_component):
    component = make_component(tmp_path)
    component.submit(training_job("a"))
    component.start_jobs()
    wait_ended(component, "a")
    component.submit(training_job("b"))
    wait_ended(component, "b")

    assert component.runs == ["a", "b"]


@pytest.mark.unit
def test_status_of_an_unknown_job_raises_key_error(tmp_path, make_component):
    component = make_component(tmp_path)

    with pytest.raises(KeyError):
        component.status("missing")


@pytest.mark.unit
def test_rejected_job_raises_and_records_nothing(tmp_path, make_component):
    component = make_component(tmp_path)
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


@pytest.mark.unit
def test_a_job_cancelled_while_it_waits_never_runs(tmp_path, make_component):
    component = make_component(tmp_path)
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    component.cancel("a")
    assert list(component.queue) == ["b"]
    component.start_jobs()
    wait_ended(component, "b")

    assert component.runs == ["b"]
    status = component.status("a")
    assert (status.state, status.error, status.checkpoints) == ("failed", "cancelled", ())


@pytest.mark.unit
def test_cancel_keeps_a_result_another_service_published_during_the_write(tmp_path, make_component, monkeypatch):
    component = make_component(tmp_path)
    component.submit(training_job("a"))
    directory = component.job_directory("a")
    sync = os.fsync

    def finish_elsewhere(fd):
        monkeypatch.setattr(os, "fsync", sync)
        write_json(directory / RESULT_FILE, {"state": "finished", "metrics": {}})
        sync(fd)

    monkeypatch.setattr(os, "fsync", finish_elsewhere)
    component.cancel("a")
    assert component.status("a").state == "finished"
    assert sorted(path.name for path in directory.iterdir()) == [JOB_FILE, RESULT_FILE]


@pytest.mark.unit
def test_a_component_with_concurrent_jobs_runs_its_jobs_at_the_same_time(tmp_path, make_component):
    component = make_component(tmp_path, gated=True, concurrent=True)
    component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    # Both runs begin while the gate holds each before its first checkpoint.
    wait_until(lambda: sorted(component.runs) == ["a", "b"], timeout_seconds=WAIT_SECONDS)
    assert (component.status("a").state, component.status("b").state) == ("running", "running")
    component.gate.set()
    wait_ended(component, "a")
    wait_ended(component, "b")
    assert (component.status("a").state, component.status("b").state) == ("finished", "finished")


@pytest.mark.unit
def test_status_of_an_ended_job_lists_its_last_checkpoint_when_the_job_ends_during_the_read(
    tmp_path, make_component, monkeypatch
):
    component = make_component(tmp_path)
    component.submit(training_job("a"))
    directory = component.job_directory("a")
    first = str(directory / "step-1")
    last = str(directory / "step-2")
    component.save_checkpoint(directory, SavedCheckpoint(1, first, first))
    original_read = local_jobs.read_json
    job_ended = False

    def read_then_end_the_job(path: Path) -> Any:
        nonlocal job_ended
        value = original_read(path)
        if not job_ended:
            # The job thread saves its last checkpoint, then its result, between the two reads of status.
            job_ended = True
            component.save_checkpoint(directory, SavedCheckpoint(2, last, last))
            write_json(directory / RESULT_FILE, {"state": "finished", "metrics": {}})
        return value

    monkeypatch.setattr(local_jobs, "read_json", read_then_end_the_job)
    statuses = [component.status("a"), component.status("a")]

    assert statuses[-1].state == "finished"
    for status in statuses:
        assert status.state == "running" or status.checkpoints[-1].step == 2


@pytest.mark.unit
def test_cancelled_running_job_stops_and_keeps_the_cancelled_result(tmp_path, make_component):
    component = make_component(tmp_path, checkpoint_count=3, gated=True)
    component.start_jobs()
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    directory = component.job_directory("a")
    assert not component.stopping(directory)

    component.cancel("a")

    assert component.stopping(directory)
    status = component.status("a")
    assert (status.state, status.error) == ("failed", "cancelled")
    component.gate.set()
    # The next job runs only after the cancelled run returned and its result was handled.
    component.submit(training_job("b"))
    wait_ended(component, "b")
    status = component.status("a")
    assert (status.state, status.error, status.metrics) == ("failed", "cancelled", {})
    # The save after the cancel is dropped: the checkpoint list stays as the cancel's result found it.
    assert status.checkpoints == ()


@pytest.mark.unit
def test_a_failed_result_write_keeps_the_thread_and_runs_the_job_again(tmp_path, make_component, monkeypatch):
    """One failed write of ``result.json``, for example on a full disk, does not end the job thread: the job runs
    again from its checkpoints, and the other jobs run too."""
    component = make_component(tmp_path, checkpoint_count=1)
    result_write_fails_once(monkeypatch, component, "a")
    component.start_jobs()
    component.submit(training_job("a"))
    component.submit(training_job("b"))
    wait_ended(component, "a")
    wait_ended(component, "b")

    assert component.status("a").state == "finished"
    assert component.status("b").state == "finished"
    assert component.runs == ["a", "b"]


@pytest.mark.unit
def test_a_failed_result_write_leaves_the_job_running_for_a_restart(tmp_path, make_component, monkeypatch):
    """The retry leaves the job without a result while the write fails, so another service or a restart can take it."""
    component = make_component(tmp_path, checkpoint_count=1)

    def refuse_result(path, value):
        if path.name == RESULT_FILE:
            raise OSError("no space left on device")
        write_json(path, value)

    monkeypatch.setattr(local_jobs, "write_json", refuse_result)
    component.start_jobs()
    component.submit(training_job("a"))
    # The job thread survived the failed write and waits for the retry, with the job still unfinished.
    wait_until(lambda: component.runs == ["a"] and list(component.queue) == ["a"], timeout_seconds=WAIT_SECONDS)
    assert component.status("a").state == "running"
    assert component.job_thread.is_alive()
    assert not (component.job_directory("a") / RESULT_FILE).exists()

    # The disk has space again; the retry finishes the job without a restart.
    monkeypatch.setattr(local_jobs, "write_json", write_json)
    wait_ended(component, "a")

    assert component.status("a").state == "finished"


@pytest.mark.unit
def test_restarted_component_resumes_unfinished_jobs_in_submission_order(tmp_path, make_component):
    previous = make_component(tmp_path)
    for job_id in ("a", "b", "c", "done"):
        previous.submit(training_job(job_id))
    (previous.job_directory("done") / RESULT_FILE).write_text('{"state": "finished", "metrics": {}}')
    earlier_path = str(previous.job_directory("b") / "step-1")
    previous.save_checkpoint(previous.job_directory("b"), SavedCheckpoint(1, earlier_path, earlier_path))
    # Submission order c, a, b, by the job files' modification times.
    for order, job_id in enumerate(("c", "a", "b")):
        os.utime(previous.job_directory(job_id) / JOB_FILE, (1_000_000 + order, 1_000_000 + order))
    previous.close()

    restarted = make_component(tmp_path, checkpoint_count=2)
    restarted.start_jobs()
    for job_id in ("a", "b", "c"):
        wait_ended(restarted, job_id)

    assert restarted.runs == ["c", "a", "b"]
    assert restarted.resumed_from == {"c": 0, "a": 0, "b": 1}
    assert [checkpoint.step for checkpoint in restarted.status("b").checkpoints] == [1, 2]
    assert restarted.status("done").state == "finished"


@pytest.mark.unit
def test_close_mid_job_leaves_it_to_resume_and_refuses_new_jobs(tmp_path, make_component):
    component = make_component(tmp_path, checkpoint_count=2, gated=True)
    component.start_jobs()
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    directory = component.job_directory("a")

    closer = threading.Thread(target=component.close)
    closer.start()
    wait_until(lambda: component.stopping(directory), timeout_seconds=WAIT_SECONDS)
    component.gate.set()
    closer.join(WAIT_SECONDS)

    assert not closer.is_alive()
    assert not (directory / RESULT_FILE).exists()
    assert (directory / CHECKPOINTS_FILE).is_file()
    assert component.status("a").state == "running"
    with pytest.raises(RuntimeError, match="closed"):
        component.submit(training_job("b"))

    restarted = make_component(tmp_path, checkpoint_count=2)
    restarted.start_jobs()
    wait_ended(restarted, "a")
    assert restarted.resumed_from == {"a": 1}
    assert restarted.status("a").state == "finished"


@pytest.mark.unit
def test_a_backend_that_trains_on_text_refuses_a_job_with_images(tmp_path, make_component):
    component = make_component(tmp_path)
    job = training_job("a")
    with_images = replace(job, data=replace(job.data, modalities=frozenset({"text", "image"})))
    with pytest.raises(ValueError, match=r"hold \['image'\], and the gated backend trains on \['text'\]"):
        component.submit(with_images)
    assert not component.job_directory("a").exists()
    component.facts.modalities = frozenset({"text", "image"})
    component.submit(with_images)
    assert component.job_directory("a").exists()


@pytest.mark.unit
def test_submit_takes_over_an_unfinished_job_recorded_by_another_process(tmp_path, make_component):
    first = make_component(tmp_path, checkpoint_count=2, gated=True)
    second = make_component(tmp_path, checkpoint_count=2)
    first.start_jobs(resume_existing=False)
    second.start_jobs(resume_existing=False)

    first.submit(training_job("a"))
    assert first.started.wait(WAIT_SECONDS)
    closer = threading.Thread(target=first.close)
    closer.start()
    wait_until(lambda: first.stopping(first.job_directory("a")), timeout_seconds=WAIT_SECONDS)
    first.gate.set()
    closer.join(WAIT_SECONDS)
    assert not closer.is_alive()
    assert not (first.job_directory("a") / RESULT_FILE).exists()
    assert second.runs == []
    assert list(second.queue) == []

    second.submit(training_job("a"))
    wait_ended(second, "a")

    assert second.runs == ["a"]
    assert second.resumed_from == {"a": 1}
    assert second.adopted_submissions == {}
    status = second.status("a")
    assert status.state == "finished"
    assert [checkpoint.step for checkpoint in status.checkpoints] == [1, 2]


@pytest.mark.unit
def test_start_jobs_without_resume_existing_leaves_recorded_jobs_until_submit(tmp_path, make_component):
    previous = make_component(tmp_path)
    previous.submit(training_job("a"))
    previous.close()

    current = make_component(tmp_path)
    current.submit(training_job("b"))
    current.start_jobs(resume_existing=False)
    wait_ended(current, "b")
    current.submit(training_job("c"))
    wait_ended(current, "c")

    assert current.runs == ["b", "c"]
    assert current.status("a").state == "running"

    current.submit(training_job("a"))
    wait_ended(current, "a")
    assert current.runs == ["b", "c", "a"]
    assert current.status("a").state == "finished"


@pytest.mark.unit
def test_submit_uses_the_adopting_process_job_data_and_start_and_updates_job_file(tmp_path, make_component):
    first = make_component(tmp_path)
    first_data = tmp_path / "host-a-data"
    first_tasks = (tmp_path / "host-a-task-0",)
    base_job = replace(
        training_job("a"),
        request_id="req-1",
        component="policy",
        previous_job_id="prev-0",
        train_from_artifact_id="art-0",
        model="org/model",
    )
    first.submit(
        replace(
            base_job,
            start="/host-a/starts/base",
            data=replace(base_job.data, reader=LocalJobData(first_data, first_tasks)),
        )
    )
    first.close()

    second = make_component(tmp_path)
    second_data = tmp_path / "host-b-data"
    second_tasks = (tmp_path / "host-b-task-0",)
    second_start = "/host-b/starts/base"
    second.start_jobs(resume_existing=False)
    second.submit(
        replace(
            base_job,
            start=second_start,
            data=replace(base_job.data, reader=LocalJobData(second_data, second_tasks)),
        )
    )
    wait_ended(second, "a")

    assert second.seen_data == {"a": second_data}
    assert second.seen_task_paths == {"a": second_tasks}
    assert second.seen_starts == {"a": second_start}
    assert second.adopted_submissions == {}
    assert second.status("a").state == "finished"
    recorded = read_json(second.job_directory("a") / JOB_FILE)
    assert recorded is not None
    assert recorded["start"] == second_start
    assert recorded["data"]["path"] == str(second_data)
    assert recorded["data"]["task_paths"] == [str(path) for path in second_tasks]
    assert recorded["scenario"] == "s"
    assert recorded["parameters"] == {}
    assert recorded["request_id"] == "req-1"
    assert recorded["component"] == "policy"
    assert recorded["previous_job_id"] == "prev-0"
    assert recorded["train_from_artifact_id"] == "art-0"
    assert recorded["model"] == "org/model"


@pytest.mark.unit
def test_cancel_of_a_queued_adopted_job_clears_adopted_submissions(tmp_path, make_component):
    previous = make_component(tmp_path)
    previous.submit(training_job("a"))
    previous.close()

    current = make_component(tmp_path)
    current.submit(training_job("a"))
    assert "a" in current.adopted_submissions
    current.cancel("a")

    assert list(current.queue) == []
    assert current.adopted_submissions == {}
    status = current.status("a")
    assert (status.state, status.error) == ("failed", "cancelled")


@pytest.mark.unit
@pytest.mark.parametrize("concurrent", [False, True])
def test_duplicate_submit_of_an_active_or_retrying_job_is_idempotent(
    tmp_path, make_component, monkeypatch, concurrent
):
    previous = make_component(tmp_path)
    previous.submit(training_job("a"))
    previous.close()

    component = make_component(tmp_path, gated=True, concurrent=concurrent)
    blocked = threading.Event()
    blocked.set()
    refused: list[Path] = []

    def refuse_result(path: Path, value: Any) -> None:
        if path.name == RESULT_FILE and blocked.is_set():
            refused.append(path)
            raise OSError(28, "No space left on device")
        write_json(path, value)

    monkeypatch.setattr(local_jobs, "write_json", refuse_result)
    component.start_jobs(resume_existing=False)
    component.submit(training_job("a"))
    assert component.started.wait(WAIT_SECONDS)
    with component.jobs_lock:
        assert "a" in component.active_jobs
        assert list(component.queue) == []
        assert component.adopted_submissions == {}

    # Duplicate submit while the job runs does not queue it or retain adopted submission state.
    component.submit(training_job("a"))
    with component.jobs_lock:
        assert "a" in component.active_jobs
        assert list(component.queue) == []
        assert component.adopted_submissions == {}

    component.gate.set()
    if concurrent:
        wait_until(lambda: bool(refused) and "a" in component.active_jobs, timeout_seconds=WAIT_SECONDS)
    else:
        wait_until(lambda: bool(refused) and list(component.queue) == ["a"], timeout_seconds=WAIT_SECONDS)
    # Duplicate submit while waiting to retry the result write does not queue a second run.
    component.submit(training_job("a"))
    with component.jobs_lock:
        if concurrent:
            assert "a" in component.active_jobs
            assert list(component.queue) == []
        else:
            assert "a" not in component.active_jobs
            assert list(component.queue) == ["a"]
        assert component.adopted_submissions == {}

    blocked.clear()
    wait_ended(component, "a")
    assert component.runs == ["a"]
    with component.jobs_lock:
        assert component.active_jobs == set()
    assert component.status("a").state == "finished"

    component.submit(training_job("a"))
    with component.jobs_lock:
        assert list(component.queue) == []
        assert component.adopted_submissions == {}
    assert component.runs == ["a"]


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


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
@pytest.mark.parametrize("owner_finishes", [False, True])
def test_run_job_waits_for_cross_process_run_lock(tmp_path, make_component, owner_finishes):
    first = make_component(tmp_path)
    base_job = training_job("a")
    first.submit(
        replace(
            base_job,
            start="/host-a/starts/base",
            data=replace(base_job.data, reader=LocalJobData(tmp_path / "host-a-data", ())),
        )
    )
    first.close()

    directory = first.job_directory("a")
    holder = start_lock_holder(directory / RUN_LOCK_FILE)
    try:
        second = make_component(tmp_path)
        second.start_jobs(resume_existing=False)
        second.submit(
            replace(
                base_job,
                start="/host-b/starts/base",
                data=replace(base_job.data, reader=LocalJobData(tmp_path / "host-b-data", ())),
            )
        )
        wait_until(lambda: "a" in second.active_jobs, timeout_seconds=WAIT_SECONDS)
        # While another process holds the run lock, the adopting worker neither runs nor rewrites job.json.
        assert not second.started.wait(0.2)
        assert second.runs == []
        before = read_json(directory / JOB_FILE)
        assert before is not None
        assert before["start"] == "/host-a/starts/base"
        assert before["data"]["path"] == str(tmp_path / "host-a-data")

        release_lock_holder(holder, "finish" if owner_finishes else "release")
        wait_ended(second, "a")
        wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)

        assert second.adopted_submissions == {}
        after = read_json(directory / JOB_FILE)
        assert after is not None
        if owner_finishes:
            assert second.runs == []
            assert second.status("a").metrics == {"owner": 1}
            assert after["start"] == "/host-a/starts/base"
            assert after["data"]["path"] == str(tmp_path / "host-a-data")
        else:
            assert second.runs == ["a"]
            assert second.seen_starts == {"a": "/host-b/starts/base"}
            assert second.seen_data == {"a": tmp_path / "host-b-data"}
            assert after["start"] == "/host-b/starts/base"
            assert after["data"]["path"] == str(tmp_path / "host-b-data")
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=WAIT_SECONDS)


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
def test_cancel_stops_waiting_for_another_process_run_lock(tmp_path, make_component):
    first = make_component(tmp_path)
    first.submit(training_job("a"))
    first.close()

    holder = start_lock_holder(first.job_directory("a") / RUN_LOCK_FILE)
    try:
        second = make_component(tmp_path)
        second.start_jobs(resume_existing=False)
        second.submit(training_job("a"))
        second.submit(training_job("b"))
        wait_until(lambda: "a" in second.active_jobs, timeout_seconds=WAIT_SECONDS)

        second.cancel("a")
        wait_ended(second, "b")
        wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)

        assert holder.poll() is None
        assert second.runs == ["b"]
        assert second.adopted_submissions == {}
        status = second.status("a")
        assert (status.state, status.error) == ("failed", "cancelled")
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=WAIT_SECONDS)


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
def test_close_stops_waiting_for_another_process_run_lock(tmp_path, make_component):
    first = make_component(tmp_path)
    first.submit(training_job("a"))
    first.close()

    holder = start_lock_holder(first.job_directory("a") / RUN_LOCK_FILE)
    try:
        second = make_component(tmp_path)
        second.start_jobs(resume_existing=False)
        second.submit(training_job("a"))
        wait_until(lambda: "a" in second.active_jobs, timeout_seconds=WAIT_SECONDS)

        closer = threading.Thread(target=second.close)
        closer.start()
        closer.join(timeout=WAIT_SECONDS)

        assert not closer.is_alive()
        assert holder.poll() is None
        assert second.runs == []
        assert second.adopted_submissions == {}
        assert second.active_jobs == set()
        assert not (first.job_directory("a") / RESULT_FILE).exists()
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=WAIT_SECONDS)


@pytest.mark.unit
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")
def test_second_component_waits_until_live_run_on_shared_jobs_root_finishes(tmp_path, make_component):
    first = make_component(tmp_path, checkpoint_count=2, gated=True)
    second = make_component(tmp_path, checkpoint_count=2)
    first.start_jobs(resume_existing=False)
    second.start_jobs(resume_existing=False)

    first.submit(training_job("a"))
    assert first.started.wait(WAIT_SECONDS)
    second.submit(training_job("a"))
    wait_until(lambda: "a" in second.active_jobs, timeout_seconds=WAIT_SECONDS)
    assert not second.started.wait(0.2)
    assert second.runs == []

    first.gate.set()
    wait_ended(first, "a")
    wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)

    assert first.runs == ["a"]
    assert second.runs == []
    assert second.adopted_submissions == {}
    assert [checkpoint.step for checkpoint in second.status("a").checkpoints] == [1, 2]
    assert second.status("a").state == "finished"


@pytest.mark.unit
def test_queued_fresh_job_keeps_its_own_data_and_start_after_another_process_rewrites_job_file(
    tmp_path, make_component
):
    first = make_component(tmp_path, gated=True)
    second = make_component(tmp_path, gated=True)
    first.start_jobs(resume_existing=False)
    second.start_jobs(resume_existing=False)

    first.submit(training_job("blocker"))
    assert first.started.wait(WAIT_SECONDS)

    base_job = training_job("a")
    host_a_data = tmp_path / "host-a-data"
    host_a_tasks = (tmp_path / "host-a-task-0",)
    host_a_start = "/host-a/starts/base"
    job_a_host_a = replace(
        base_job,
        start=host_a_start,
        data=replace(base_job.data, reader=LocalJobData(host_a_data, host_a_tasks)),
    )
    first.submit(job_a_host_a)
    with first.jobs_lock:
        assert list(first.queue) == ["a"]

    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    assert second.started.wait(WAIT_SECONDS)
    closer = threading.Thread(target=second.close)
    closer.start()
    wait_until(lambda: second.stopping(second.job_directory("a")), timeout_seconds=WAIT_SECONDS)
    second.gate.set()
    closer.join(WAIT_SECONDS)
    assert not closer.is_alive()
    assert not (first.job_directory("a") / RESULT_FILE).exists()
    rewritten = read_json(first.job_directory("a") / JOB_FILE)
    assert rewritten is not None
    assert rewritten["start"] == host_b_start
    assert rewritten["data"]["path"] == str(host_b_data)

    # Claiming the queued job again keeps this process's own paths instead of adopting B's rewritten job.json.
    first.submit(job_a_host_a)
    first.gate.set()
    wait_ended(first, "a")

    assert first.seen_data["a"] == host_a_data
    assert first.seen_task_paths["a"] == host_a_tasks
    assert first.seen_starts["a"] == host_a_start
    assert first.adopted_submissions == {}
    after = read_json(first.job_directory("a") / JOB_FILE)
    assert after is not None
    assert after["start"] == host_a_start
    assert after["data"]["path"] == str(host_a_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_a_tasks]


@pytest.mark.unit
def test_submit_records_data_and_start_for_a_job_already_queued_by_resume(tmp_path, make_component):
    first = make_component(tmp_path)
    base_job = training_job("a")
    host_a_data = tmp_path / "host-a-data"
    host_a_tasks = (tmp_path / "host-a-task-0",)
    host_a_start = "/host-a/starts/base"
    first.submit(training_job("blocker"))
    first.submit(
        replace(
            base_job,
            start=host_a_start,
            data=replace(base_job.data, reader=LocalJobData(host_a_data, host_a_tasks)),
        )
    )
    first.close()
    os.utime(first.job_directory("blocker") / JOB_FILE, (1_000_000_000, 1_000_000_000))
    os.utime(first.job_directory("a") / JOB_FILE, (1_000_000_001, 1_000_000_001))

    second = make_component(tmp_path, gated=True)
    second.start_jobs(resume_existing=True)
    assert second.started.wait(WAIT_SECONDS)
    with second.jobs_lock:
        assert list(second.queue) == ["a"]
        assert second.adopted_submissions == {}

    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    with second.jobs_lock:
        assert "a" in second.adopted_submissions
    second.gate.set()
    wait_ended(second, "a")

    assert second.seen_data["a"] == host_b_data
    assert second.seen_task_paths["a"] == host_b_tasks
    assert second.seen_starts["a"] == host_b_start
    assert second.adopted_submissions == {}
    after = read_json(second.job_directory("a") / JOB_FILE)
    assert after is not None
    assert after["start"] == host_b_start
    assert after["data"]["path"] == str(host_b_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]


@pytest.mark.unit
def test_submit_failure_reading_adopted_job_data_leaves_job_unended_for_retry(tmp_path, make_component):
    class FailingReader(JobDataReader):
        def job_directory(self, uri: str) -> Path:
            raise OSError("storage unavailable")

        def job_task_paths(self, directory: Path) -> tuple[Path, ...]:
            return ()

    first = make_component(tmp_path)
    base_job = training_job("a")
    host_a_data = tmp_path / "host-a-data"
    host_a_start = "/host-a/starts/base"
    first.submit(
        replace(
            base_job,
            start=host_a_start,
            data=replace(base_job.data, reader=LocalJobData(host_a_data, ())),
        )
    )
    first.close()

    second = make_component(tmp_path)
    second.start_jobs(resume_existing=False)
    with pytest.raises(OSError, match="storage unavailable"):
        second.submit(replace(base_job, data=replace(base_job.data, reader=FailingReader())))

    assert second.runs == []
    assert list(second.queue) == []
    assert second.adopted_submissions == {}
    assert not (second.job_directory("a") / RESULT_FILE).exists()
    assert second.status("a").state == "running"
    recorded = read_json(second.job_directory("a") / JOB_FILE)
    assert recorded is not None
    assert recorded["start"] == host_a_start
    assert recorded["data"]["path"] == str(host_a_data)

    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    wait_ended(second, "a")

    assert second.seen_data == {"a": host_b_data}
    assert second.seen_task_paths == {"a": host_b_tasks}
    assert second.seen_starts == {"a": host_b_start}
    assert second.status("a").state == "finished"
    after = read_json(second.job_directory("a") / JOB_FILE)
    assert after is not None
    assert after["start"] == host_b_start
    assert after["data"]["path"] == str(host_b_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]


@pytest.mark.unit
@pytest.mark.parametrize("concurrent", [False, True])
def test_failed_adopted_job_file_publication_retries_with_adopting_data_and_start(
    tmp_path, make_component, monkeypatch, concurrent
):
    first = make_component(tmp_path)
    base_job = replace(
        training_job("a"),
        request_id="req-4",
        component="policy",
        previous_job_id="prev-3",
        train_from_artifact_id="art-2",
        model="org/model",
    )
    host_a_data = tmp_path / "host-a-data"
    host_a_tasks = (tmp_path / "host-a-task-0",)
    host_a_start = "/host-a/starts/base"
    first.submit(
        replace(
            base_job,
            start=host_a_start,
            data=replace(base_job.data, reader=LocalJobData(host_a_data, host_a_tasks)),
        )
    )
    first.close()

    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    second = make_component(tmp_path, concurrent=concurrent)
    directory = second.job_directory("a")
    failed_once = False
    original_write = local_jobs.write_json

    def fail_first_job_file(path: Path, value: Any) -> None:
        nonlocal failed_once
        if path == directory / JOB_FILE and not failed_once:
            failed_once = True
            raise OSError("temporary storage error")
        original_write(path, value)

    monkeypatch.setattr(local_jobs, "write_json", fail_first_job_file)
    retried = threading.Event()
    retry_snapshot: dict[str, Any] = {}
    original_retry = second.retry_job

    def observe_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        with second.jobs_lock:
            has_adopted = job_id in second.adopted_submissions
            is_active = job_id in second.active_jobs
        retry_snapshot.update(
            {
                "exc_type": type(exc),
                "has_adopted": has_adopted,
                "is_active": is_active,
                "has_result": (directory / RESULT_FILE).exists(),
                "state": second.status(job_id).state,
                "runs": list(second.runs),
            }
        )
        retried.set()
        original_retry(job_id, exc, wait_first=wait_first)

    monkeypatch.setattr(second, "retry_job", observe_retry)
    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.start_jobs(resume_existing=False)
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    assert retried.wait(WAIT_SECONDS)
    assert retry_snapshot == {
        "exc_type": JobPublicationError,
        "has_adopted": True,
        "is_active": True,
        "has_result": False,
        "state": "running",
        "runs": [],
    }

    wait_ended(second, "a")
    wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)
    assert second.runs == ["a"]
    assert second.seen_data == {"a": host_b_data}
    assert second.seen_task_paths == {"a": host_b_tasks}
    assert second.seen_starts == {"a": host_b_start}
    assert second.adopted_submissions == {}
    assert second.status("a").state == "finished"
    after = read_json(directory / JOB_FILE)
    assert after is not None
    assert after["start"] == host_b_start
    assert after["data"]["path"] == str(host_b_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]
    assert after["request_id"] == "req-4"
    assert after["component"] == "policy"
    assert after["previous_job_id"] == "prev-3"
    assert after["train_from_artifact_id"] == "art-2"
    assert after["model"] == "org/model"


@pytest.mark.unit
def test_failed_job_file_read_retries_with_adopting_data_and_start(tmp_path, make_component, monkeypatch):
    first = make_component(tmp_path)
    base_job = replace(
        training_job("a"),
        request_id="req-5",
        component="policy",
        previous_job_id="prev-4",
        train_from_artifact_id="art-3",
        model="org/model",
    )
    host_a_data = tmp_path / "host-a-data"
    host_a_tasks = (tmp_path / "host-a-task-0",)
    host_a_start = "/host-a/starts/base"
    first.submit(
        replace(
            base_job,
            start=host_a_start,
            data=replace(base_job.data, reader=LocalJobData(host_a_data, host_a_tasks)),
        )
    )
    first.close()

    monkeypatch.setattr(local_jobs, "RETRY_SECONDS", 0.05)
    second = make_component(tmp_path)
    directory = second.job_directory("a")
    failed_once = False
    original_read = local_jobs.read_json

    def fail_first_job_file_read(path: Path) -> dict[str, Any] | None:
        nonlocal failed_once
        if path == directory / JOB_FILE and not failed_once:
            failed_once = True
            raise OSError("temporary read error")
        return original_read(path)

    monkeypatch.setattr(local_jobs, "read_json", fail_first_job_file_read)
    retried = threading.Event()
    retry_snapshot: dict[str, Any] = {}
    original_retry = second.retry_job

    def observe_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        with second.jobs_lock:
            has_adopted = job_id in second.adopted_submissions
            is_active = job_id in second.active_jobs
        retry_snapshot.update(
            {
                "exc_type": type(exc),
                "has_adopted": has_adopted,
                "is_active": is_active,
                "has_result": (directory / RESULT_FILE).exists(),
                "state": second.status(job_id).state,
                "runs": list(second.runs),
            }
        )
        retried.set()
        original_retry(job_id, exc, wait_first=wait_first)

    monkeypatch.setattr(second, "retry_job", observe_retry)
    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.start_jobs(resume_existing=False)
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    assert retried.wait(WAIT_SECONDS)
    assert retry_snapshot == {
        "exc_type": JobPublicationError,
        "has_adopted": True,
        "is_active": True,
        "has_result": False,
        "state": "running",
        "runs": [],
    }

    wait_ended(second, "a")
    wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)
    assert second.runs == ["a"]
    assert second.seen_data == {"a": host_b_data}
    assert second.seen_task_paths == {"a": host_b_tasks}
    assert second.seen_starts == {"a": host_b_start}
    assert second.adopted_submissions == {}
    assert second.status("a").state == "finished"
    after = read_json(directory / JOB_FILE)
    assert after is not None
    assert after["start"] == host_b_start
    assert after["data"]["path"] == str(host_b_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]
    assert after["request_id"] == "req-5"
    assert after["component"] == "policy"
    assert after["previous_job_id"] == "prev-4"
    assert after["train_from_artifact_id"] == "art-3"
    assert after["model"] == "org/model"


@pytest.mark.unit
@pytest.mark.parametrize("action", ["cancel", "close"])
def test_failed_adopted_job_file_publication_after_cancel_or_close_does_not_restore_submission(
    tmp_path, make_component, monkeypatch, action
):
    first = make_component(tmp_path)
    base_job = training_job("a")
    first.submit(
        replace(
            base_job,
            start="/host-a/starts/base",
            data=replace(base_job.data, reader=LocalJobData(tmp_path / "host-a-data", ())),
        )
    )
    first.close()

    second = make_component(tmp_path)
    attempted = threading.Event()
    retried = threading.Event()

    def stop_and_fail(directory: Path, submitted: Mapping[str, Any]) -> None:
        if action == "cancel":
            second.cancel("a")
        else:
            with second.jobs_lock:
                second.closed = True
                second.jobs_lock.notify_all()
        attempted.set()
        raise OSError("temporary storage error")

    def unexpected_retry(job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        retried.set()

    monkeypatch.setattr(second, "publish_adopted_job", stop_and_fail)
    monkeypatch.setattr(second, "retry_job", unexpected_retry)
    second.start_jobs(resume_existing=False)
    second.submit(
        replace(
            base_job,
            start="/host-b/starts/base",
            data=replace(base_job.data, reader=LocalJobData(tmp_path / "host-b-data", ())),
        )
    )
    assert attempted.wait(WAIT_SECONDS)
    wait_until(lambda: second.active_jobs == set() and not second.queue, timeout_seconds=WAIT_SECONDS)

    assert not retried.is_set()
    assert second.runs == []
    assert second.adopted_submissions == {}
    if action == "cancel":
        status = second.status("a")
        assert (status.state, status.error) == ("failed", "cancelled")
    else:
        assert not (second.job_directory("a") / RESULT_FILE).exists()
        assert second.status("a").state == "running"


@pytest.mark.unit
@pytest.mark.parametrize(
    "failure",
    [
        "publish_job_file",
        pytest.param("open_run_lock", marks=pytest.mark.skipif(os.name == "nt", reason="requires POSIX fcntl.flock")),
    ],
)
def test_persistent_start_failure_moves_job_behind_other_queued_jobs(tmp_path, make_component, monkeypatch, failure):
    first = make_component(tmp_path)
    base_job = training_job("a")
    first.submit(
        replace(
            base_job,
            start="/host-a/starts/base",
            data=replace(base_job.data, reader=LocalJobData(tmp_path / "host-a-data", ())),
        )
    )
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

    host_b_data = tmp_path / "host-b-data"
    host_b_tasks = (tmp_path / "host-b-task-0",)
    host_b_start = "/host-b/starts/base"
    second.submit(
        replace(
            base_job,
            start=host_b_start,
            data=replace(base_job.data, reader=LocalJobData(host_b_data, host_b_tasks)),
        )
    )
    second.submit(training_job("b"))
    second.start_jobs(resume_existing=False)

    assert failed.wait(WAIT_SECONDS)
    wait_ended(second, "b")
    assert second.status("b").state == "finished"
    assert second.runs == ["b"]
    assert attempts >= 1
    assert not (job_a_dir / RESULT_FILE).exists()
    assert second.status("a").state == "running"

    def job_a_waiting_with_adoption() -> bool:
        with second.jobs_lock:
            return "a" in second.adopted_submissions and list(second.queue) == ["a"]

    wait_until(job_a_waiting_with_adoption, timeout_seconds=WAIT_SECONDS)

    blocked.clear()
    wait_ended(second, "a")
    wait_until(lambda: second.active_jobs == set(), timeout_seconds=WAIT_SECONDS)
    assert second.runs == ["b", "a"]
    assert second.status("a").state == "finished"
    assert second.seen_data["a"] == host_b_data
    assert second.seen_task_paths["a"] == host_b_tasks
    assert second.seen_starts["a"] == host_b_start
    assert second.adopted_submissions == {}
    after = read_json(job_a_dir / JOB_FILE)
    assert after is not None
    assert after["start"] == host_b_start
    assert after["data"]["path"] == str(host_b_data)
    assert after["data"]["task_paths"] == [str(path) for path in host_b_tasks]


@pytest.mark.unit
def test_adopted_job_resolves_saved_checkpoint_paths_on_new_mount(tmp_path):
    class ReadingComponent(LocalJobComponent):
        def __init__(self, jobs_root: Path, *, stop_after_first: bool = False) -> None:
            super().__init__(GatedFacts(False), jobs_root)
            self.stop_after_first = stop_after_first
            self.read_payloads: list[str] = []

        def root_start(self, root: ScenarioRoot) -> str:
            return "gated:base"

        def import_start(self, artifact_dir: Path) -> str:
            return str(artifact_dir)

        def check_job(self, job: TrainingJob) -> None:
            return

        def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
            earlier = self.saved(directory)
            if earlier:
                self.read_payloads.append((Path(earlier[-1].path) / "weights").read_text(encoding="utf-8"))
                self.read_payloads.append((Path(earlier[-1].artifact_path) / "weights").read_text(encoding="utf-8"))
            next_step = len(earlier) + 1
            step_dir = directory / f"step-{next_step}"
            step_dir.mkdir(parents=True, exist_ok=True)
            (step_dir / "weights").write_text(f"step-{next_step}", encoding="utf-8")
            self.save_checkpoint(directory, SavedCheckpoint(next_step, str(step_dir), str(step_dir), {}))
            if self.stop_after_first:
                with self.jobs_lock:
                    self.closed = True
                    self.jobs_lock.notify_all()
            return {"steps": next_step}

    mount_a = tmp_path / "mount-a" / "shared"
    first = ReadingComponent(mount_a / "jobs", stop_after_first=True)
    first.start_jobs(resume_existing=False)
    first.submit(training_job("a"))
    wait_until(lambda: bool(first.saved(first.job_directory("a"))), timeout_seconds=WAIT_SECONDS)
    first.close()
    assert not (first.job_directory("a") / RESULT_FILE).exists()
    original_recorded = read_json(first.job_directory("a") / CHECKPOINTS_FILE)
    assert original_recorded is not None
    assert original_recorded["checkpoints"][0]["directory"] == str(mount_a / "jobs" / "a")

    mount_b = tmp_path / "hosts" / "b" / "mnt" / "shared"
    mount_b.parent.mkdir(parents=True)
    shutil.move(str(mount_a), str(mount_b))
    assert not mount_a.exists()

    second = ReadingComponent(mount_b / "jobs")
    try:
        job_dir_b = second.job_directory("a")
        expected_step_1 = str(job_dir_b / "step-1")
        expected_step_2 = str(job_dir_b / "step-2")
        assert second.saved(job_dir_b)[0].path == expected_step_1
        assert second.saved(job_dir_b)[0].artifact_path == expected_step_1
        assert second.status("a").checkpoints[0].path == expected_step_1

        second.start_jobs(resume_existing=False)
        second.submit(training_job("a"))
        wait_ended(second, "a")

        status = second.status("a")
        assert (status.state, status.error) == ("finished", None)
        assert second.read_payloads == ["step-1", "step-1"]
        assert [(c.step, c.path, c.artifact_path) for c in status.checkpoints] == [
            (1, expected_step_1, expected_step_1),
            (2, expected_step_2, expected_step_2),
        ]
        updated_recorded = read_json(job_dir_b / CHECKPOINTS_FILE)
        assert updated_recorded is not None
        assert [entry["directory"] for entry in updated_recorded["checkpoints"]] == [
            str(mount_a / "jobs" / "a"),
            str(job_dir_b),
        ]
    finally:
        second.close()


@pytest.mark.unit
def test_legacy_checkpoint_paths_resolve_without_recorded_directory(tmp_path):
    shared_root = tmp_path / "hosts" / "b" / "mnt" / "shared"
    directory = shared_root / "jobs" / "job-1"
    per_job_ckpt = directory / "step-1"
    per_job_ckpt.mkdir(parents=True)
    sibling_ckpt = shared_root / "reef-starts" / "rollout_0"
    sibling_ckpt.mkdir(parents=True)
    existing_external = tmp_path / "existing-external" / "ckpt"
    existing_external.mkdir(parents=True)
    missing_external = "/unrelated/missing/ckpt"

    write_json(
        directory / CHECKPOINTS_FILE,
        {
            "checkpoints": [
                {
                    "step": 1,
                    "path": "/host-a/shared/jobs/job-1/step-1",
                    "artifact_path": "/host-a/shared/jobs/job-1/step-1",
                    "metrics": {},
                },
                {
                    "step": 2,
                    "path": "/host-a/shared/reef-starts/rollout_0",
                    "artifact_path": "/host-a/shared/reef-starts/rollout_0",
                    "metrics": {},
                },
                {
                    "step": 3,
                    "path": "/host-a/other-mount/reef-starts/rollout_0",
                    "artifact_path": "/host-a/other-mount/reef-starts/rollout_0",
                    "metrics": {},
                },
                {
                    "step": 4,
                    "path": str(existing_external),
                    "artifact_path": str(existing_external),
                    "metrics": {},
                },
                {
                    "step": 5,
                    "path": missing_external,
                    "artifact_path": missing_external,
                    "metrics": {},
                },
            ]
        },
    )

    resolved = saved_checkpoints(directory)
    assert [(c.step, c.path, c.artifact_path) for c in resolved] == [
        (1, str(per_job_ckpt), str(per_job_ckpt)),
        (2, str(sibling_ckpt), str(sibling_ckpt)),
        (3, str(sibling_ckpt), str(sibling_ckpt)),
        (4, str(existing_external), str(existing_external)),
        (5, missing_external, missing_external),
    ]


@pytest.mark.unit
def test_legacy_checkpoint_path_rejects_empty_suffix_matches(tmp_path):
    shared_root = tmp_path / "new" / "0"
    directory = shared_root / "jobs" / "0"
    per_job_ckpt = directory / "0"
    per_job_ckpt.mkdir(parents=True)
    hf_ckpt = shared_root / "hf" / "0"
    hf_ckpt.mkdir(parents=True)

    write_json(
        directory / CHECKPOINTS_FILE,
        {
            "checkpoints": [
                {"step": 1, "path": "/old/0/hf/0", "artifact_path": "/old/0/hf/0", "metrics": {}},
                {"step": 2, "path": "/old/0/jobs/0/0", "artifact_path": "/old/0/jobs/0/0", "metrics": {}},
                {"step": 3, "path": "/old/other/hf/0", "artifact_path": "/old/other/hf/0", "metrics": {}},
                {"step": 4, "path": "/old/missing/0", "artifact_path": "/old/missing/hf", "metrics": {}},
                {"step": 5, "path": "/old/jobs/0", "artifact_path": "/old/jobs/0", "metrics": {}},
            ]
        },
    )

    resolved = saved_checkpoints(directory)
    assert [(c.step, c.path, c.artifact_path) for c in resolved] == [
        (1, str(hf_ckpt), str(hf_ckpt)),
        (2, str(per_job_ckpt), str(per_job_ckpt)),
        (3, str(hf_ckpt), str(hf_ckpt)),
        (4, "/old/missing/0", "/old/missing/hf"),
        (5, "/old/jobs/0", "/old/jobs/0"),
    ]


@pytest.mark.unit
def test_save_checkpoint_preserves_legacy_entry_metadata_across_second_relocation(tmp_path, make_component):
    base = tmp_path.resolve()
    backing = base / "backing"
    mount_a = base / "mount-a" / "shared"
    mount_b = base / "mount-b" / "shared"
    mount_a.parent.mkdir(parents=True)
    mount_b.parent.mkdir(parents=True)
    backing.mkdir()
    mount_a.symlink_to(backing)
    mount_b.symlink_to(backing)

    job_dir_a = mount_a / "jobs" / "a"
    step_1 = job_dir_a / "step-1"
    step_1.mkdir(parents=True)
    (step_1 / "weights").write_text("step-1", encoding="utf-8")
    write_json(
        job_dir_a / CHECKPOINTS_FILE,
        {
            "checkpoints": [
                {
                    "step": 1,
                    "path": str(step_1),
                    "artifact_path": str(step_1),
                    "metrics": {},
                }
            ]
        },
    )

    component = make_component(mount_b / "jobs")
    try:
        job_dir_b = mount_b / "jobs" / "a"
        step_2 = job_dir_b / "step-2"
        step_2.mkdir(parents=True)
        (step_2 / "weights").write_text("step-2", encoding="utf-8")
        component.save_checkpoint(job_dir_b, SavedCheckpoint(2, str(step_2), str(step_2), {}))
    finally:
        component.close()

    raw = read_json(backing / "jobs" / "a" / CHECKPOINTS_FILE)
    assert raw is not None
    assert "directory" not in raw["checkpoints"][0]
    assert raw["checkpoints"][0]["path"] == str(step_1)
    assert raw["checkpoints"][1]["directory"] == str(job_dir_b)

    mount_a.unlink()
    mount_b.unlink()
    mount_c = base / "hosts" / "c" / "mnt" / "shared"
    mount_c.parent.mkdir(parents=True)
    mount_c.symlink_to(backing)

    job_dir_c = mount_c / "jobs" / "a"
    resolved = saved_checkpoints(job_dir_c)
    assert [(c.step, c.path, c.artifact_path) for c in resolved] == [
        (1, str(job_dir_c / "step-1"), str(job_dir_c / "step-1")),
        (2, str(job_dir_c / "step-2"), str(job_dir_c / "step-2")),
    ]
    assert (Path(resolved[0].path) / "weights").read_text(encoding="utf-8") == "step-1"
    assert (Path(resolved[1].path) / "weights").read_text(encoding="utf-8") == "step-2"


@pytest.mark.unit
def test_adopting_job_with_different_paths_preserves_resume_submission_order(tmp_path, make_component):
    first = make_component(tmp_path)
    base_job = training_job("a")
    first.submit(base_job)
    first.submit(training_job("b"))
    job_a_dir = first.job_directory("a")
    job_b_dir = first.job_directory("b")
    os.utime(job_a_dir / JOB_FILE, (1_000_000_000, 1_000_000_000))
    os.utime(job_b_dir / JOB_FILE, (1_000_000_010, 1_000_000_010))
    first.close()

    for hop in (1, 2):
        adopter = make_component(tmp_path, checkpoint_count=2, gated=True)
        try:
            adopter.start_jobs(resume_existing=False)
            adopter.submit(
                replace(
                    base_job,
                    start=f"/host-{hop}/starts/base",
                    data=replace(
                        base_job.data,
                        reader=LocalJobData(tmp_path / f"host-{hop}-data", (tmp_path / f"host-{hop}-task",)),
                    ),
                )
            )
            assert adopter.started.wait(WAIT_SECONDS)
            updated = read_json(job_a_dir / JOB_FILE)
            assert updated is not None
            assert updated["submitted_at_ns"] == 1_000_000_000 * 1_000_000_000
            assert (job_a_dir / JOB_FILE).stat().st_mtime > 1_000_000_010
            closer = threading.Thread(target=adopter.close)
            closer.start()
            wait_until(lambda current=adopter: current.stopping(job_a_dir), timeout_seconds=WAIT_SECONDS)
            adopter.gate.set()
            closer.join(WAIT_SECONDS)
            assert not closer.is_alive()
            assert not (job_a_dir / RESULT_FILE).exists()
        finally:
            adopter.close()

    restarted = make_component(tmp_path)
    try:
        restarted.start_jobs(resume_existing=True)
        wait_ended(restarted, "a")
        wait_ended(restarted, "b")
        assert restarted.runs == ["a", "b"]
    finally:
        restarted.close()

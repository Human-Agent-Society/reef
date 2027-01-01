"""LocalJobComponent: durable submission, one job at a time or concurrent jobs, cancellation, close and resume after a
restart."""

from __future__ import annotations

import os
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
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import write_json
from reef.train import local_jobs
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.local_jobs import CHECKPOINTS_FILE, JOB_FILE, RESULT_FILE, RETRY_SECONDS, LocalJobComponent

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

    def root_start(self, root: ScenarioRoot) -> str:
        return "gated:base"

    def import_start(self, artifact_dir: Path) -> str:
        return str(artifact_dir)

    def check_job(self, job: TrainingJob) -> None:
        if job.parameters.get("invalid"):
            raise ValueError("this component cannot train the job")

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        self.runs.append(job.job_id)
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

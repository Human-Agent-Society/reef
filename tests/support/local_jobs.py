"""A local trainer that records the files it sees and can pause before its next checkpoint."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from tests.support.job_data import job_data_ref
from tests.support.polling import wait_until
from tests.support.training_deployment import LocalFacts
from tests.support.trajectories import policy_trajectory

from reef.core.training_jobs import SavedCheckpoint
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.train.component import JobFailedWithMetricsError, ScenarioRoot
from reef.train.local_jobs import LocalJobComponent

WAIT_SECONDS = 60.0


class GatedFacts(LocalFacts):
    """The facts of ``GatedComponent``: ``concurrent_jobs`` is ``concurrent``."""

    name = "gated"

    def __init__(self, concurrent: bool) -> None:
        self.concurrent_jobs = concurrent


class GatedComponent(LocalJobComponent):
    """Saves ``checkpoint_count`` checkpoints per job. Each save waits for ``allow_save``.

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
        self.allow_save = threading.Event()
        if not gated:
            self.allow_save.set()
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
            if not self.allow_save.wait(WAIT_SECONDS):
                raise TimeoutError("the test never allowed a save")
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


def on_host(job: TrainingJob, host: Path, tasks: int = 1) -> TrainingJob:
    """The same submission from another service with a different local start, job data and task paths."""
    reader = LocalJobData(host / "data", tuple(host / f"task-{i}" for i in range(tasks)))
    return replace(job, start=str(host / "starts" / "base"), data=replace(job.data, reader=reader))


def close_during_run(worker: GatedComponent, job_id: str) -> None:
    """Finish the in-flight save only after the worker has stopped accepting new jobs."""
    closer = threading.Thread(target=worker.close)
    closer.start()
    try:
        wait_until(lambda: worker.stopping(worker.job_directory(job_id)), timeout_seconds=WAIT_SECONDS)
    finally:
        worker.allow_save.set()
        closer.join(WAIT_SECONDS)
    assert not closer.is_alive()
    assert worker.job_thread is None or not worker.job_thread.is_alive()
    assert all(not thread.is_alive() for thread in worker.concurrent_threads)

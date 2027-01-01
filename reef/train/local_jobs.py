"""Training components that run their jobs in a thread of this process and keep each job in a directory.

``LocalJobComponent`` is the base of the Tinker and Slime components. It owns
the job bookkeeping that the ``TrainingComponent`` contract asks for: a job is
durable once ``submit`` returns, jobs run one at a time in submission order (or at once, for a component
whose facts have ``concurrent_jobs``),
``status`` reads a job from its files, and a restarted component resumes each
job that has not ended. A subclass trains one job in :meth:`run`.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from abc import abstractmethod
from collections import deque
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.storage.data.job_data import JobDataRef, LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.component import JobFailedWithMetricsError, TrainingBackendFacts, TrainingComponent

logger = logging.getLogger(__name__)

#: How long the job thread waits before it runs a job again whose result could not be written.
RETRY_SECONDS = 5.0

#: The submitted job, which a restarted component resumes from.
JOB_FILE = "job.json"
#: The job's end: its state, metrics and error. A job without it has not ended.
RESULT_FILE = "result.json"
#: The checkpoints a job saved so far, in step order.
CHECKPOINTS_FILE = "checkpoints.json"


def saved_checkpoints(directory: Path) -> tuple[SavedCheckpoint, ...]:
    """The checkpoints that the job in ``directory`` saved so far (``LocalJobComponent.save_checkpoint``); none for
    a directory that does not exist yet."""
    value = read_json(directory / CHECKPOINTS_FILE)
    if value is None:
        return ()
    return tuple(
        SavedCheckpoint(entry["step"], entry["path"], entry["artifact_path"], entry["metrics"])
        for entry in value["checkpoints"]
    )


def submitted_job(job_id: str, backend: str, submitted: Mapping[str, Any]) -> TrainingJob:
    """The ``TrainingJob`` that ``LocalJobComponent.submit`` wrote as ``JOB_FILE`` of the job ``job_id``."""
    data = submitted["data"]
    return TrainingJob(
        job_id,
        backend,
        submitted["start"],
        JobDataRef.from_dict(data, LocalJobData(Path(data["path"]), tuple(Path(path) for path in data["task_paths"]))),
        submitted["parameters"],
        scenario=submitted["scenario"],
        request_id=submitted.get("request_id"),
        component=submitted.get("component"),
        previous_job_id=submitted.get("previous_job_id"),
        train_from_artifact_id=submitted.get("train_from_artifact_id"),
        model=submitted.get("model"),
    )


class LocalJobComponent(TrainingComponent):
    """A training component that runs its jobs in threads of its own process: one job at a time, or every submitted
    job at once when its facts have ``concurrent_jobs``.

    ``facts`` are the component's ``TrainingBackendFacts`` (``TrainingComponent``).
    ``jobs_root`` holds one directory per job, named by the job ID, with
    ``job.json`` (the submitted job, whose data is the reference of its job data directory with its local
    ``path`` and the local ``task_paths`` of its tasks), ``checkpoints.json`` (the checkpoints
    saved so far, each ``{"step", "path", "artifact_path", "metrics"}``) and,
    once the job ended, ``result.json`` (``{"state", "metrics", "error"?}``).
    ``jobs_root/.run-scope`` holds the ``run_scope`` of the directory, a UUID that the first reader writes.
    A job's metrics and its checkpoints' metrics must encode as JSON. The job
    thread writes a job's last checkpoint before its result, so a job with a
    result has its complete checkpoint list. The process that runs the jobs
    calls :meth:`start_jobs` (``reef.train.service.worker.TrainingJobWorker.start``);
    until then no job runs.
    """

    def __init__(self, facts: TrainingBackendFacts, jobs_root: Path) -> None:
        super().__init__(facts)
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.jobs_lock = threading.Condition()
        self.queue: deque[str] = deque()
        self.closed = False
        self.job_thread: threading.Thread | None = None
        #: The threads of the jobs that a component with ``concurrent_jobs`` runs beside its job thread.
        self.concurrent_threads: list[threading.Thread] = []
        #: The results of ended jobs, by job ID, whose write failed. The retry writes them; the job does not run again.
        self.unwritten_results: dict[str, dict[str, Any]] = {}

    @property
    def run_scope(self) -> str:
        """The UUID of the directory that holds this component's job and cancellation files.

        Workers that mount the same jobs directory read the same value, including across hosts and restarts.
        The first hard link publishes a complete value even when two processes open the directory together.
        """
        marker = self.jobs_root / ".run-scope"
        if not marker.exists():
            with tempfile.NamedTemporaryFile(dir=self.jobs_root, mode="w", encoding="ascii") as candidate:
                candidate.write(uuid.uuid4().hex)
                candidate.flush()
                os.fsync(candidate.fileno())
                with suppress(FileExistsError):
                    os.link(candidate.name, marker)
                fsync_dir(self.jobs_root)
        return uuid.UUID(marker.read_text(encoding="ascii")).hex

    def start_jobs(self) -> None:
        """Run the jobs that have not ended, in submission order: those a previous process left and those submitted.

        A second call changes nothing.
        """
        if self.job_thread is not None:
            return
        with self.jobs_lock:
            unfinished = [
                path
                for path in self.jobs_root.iterdir()
                if (path / JOB_FILE).is_file() and not (path / RESULT_FILE).exists()
            ]
            # Every queued job has a job file and no result, so the directory listing is the whole queue.
            # The job files' modification times keep the submission order.
            self.queue = deque(
                path.name for path in sorted(unfinished, key=lambda path: (path / JOB_FILE).stat().st_mtime)
            )
        self.job_thread = threading.Thread(target=self.run_jobs, name=f"reef-{self.facts.name}-jobs", daemon=True)
        self.job_thread.start()

    def job_directory(self, job_id: str) -> Path:
        return self.jobs_root / job_id

    # -- What a subclass provides

    @abstractmethod
    def check_job(self, job: TrainingJob) -> None:
        """Raise ``ValueError`` for a job this component cannot train; ``submit`` then records nothing."""

    @abstractmethod
    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        """Train ``job`` to its end and return its metrics; record each checkpoint with :meth:`save_checkpoint`.

        A resumed job finds the checkpoints it saved before in :meth:`saved`
        and continues after them. Raising ends the job as failed: with the metrics of a
        ``JobFailedWithMetricsError``, else with none.
        """

    def stop_running(self) -> None:
        """Stop jobs that are currently running when the component closes, before joining the job thread."""
        return

    def close_resources(self) -> None:
        """Release what the subclass owns, after the job thread stopped."""
        return

    # -- Helpers for run

    def saved(self, directory: Path) -> tuple[SavedCheckpoint, ...]:
        """The checkpoints the job in ``directory`` saved so far."""
        return saved_checkpoints(directory)

    def save_checkpoint(self, directory: Path, checkpoint: SavedCheckpoint) -> None:
        """Record a complete checkpoint: once this returns, ``status`` reports it.

        A job that has ended, which only a cancel does while the job runs, records nothing: its checkpoint list
        was complete when its result was written.
        """
        with self.jobs_lock:
            if (directory / RESULT_FILE).exists():
                logger.info("%s dropped checkpoint %d of an ended job", self.facts.name, checkpoint.step)
                return
            entries = [
                {
                    "step": saved.step,
                    "path": saved.path,
                    "artifact_path": saved.artifact_path,
                    "metrics": dict(saved.metrics),
                }
                for saved in (*self.saved(directory), checkpoint)
            ]
            write_json(directory / CHECKPOINTS_FILE, {"checkpoints": entries})

    def stopping(self, directory: Path) -> bool:
        """Whether the job in ``directory`` should stop at its next save: it was cancelled or the component closes."""
        with self.jobs_lock:
            return self.closed or (directory / RESULT_FILE).exists()

    # -- TrainingComponent

    def submit(self, job: TrainingJob) -> None:
        directory = self.job_directory(job.job_id)
        with self.jobs_lock:
            if self.closed:
                raise RuntimeError(f"the {self.facts.name} training component is closed")
            if (directory / JOB_FILE).exists():
                return
            self.check_modalities(job)
            self.check_job(job)
            write_json(
                directory / JOB_FILE,
                {
                    "scenario": job.scenario,
                    "start": job.start,
                    # The job's process has no data store, so the file names the local copies.
                    "data": {
                        **job.data.to_dict(),
                        "path": str(job.data.path),
                        "task_paths": [str(path) for path in job.data.task_paths],
                    },
                    "parameters": dict(job.parameters),
                    "request_id": job.request_id,
                    "component": job.component,
                    "previous_job_id": job.previous_job_id,
                    "train_from_artifact_id": job.train_from_artifact_id,
                    "model": job.model,
                },
            )
            self.queue.append(job.job_id)
            self.jobs_lock.notify_all()

    def status(self, job_id: str) -> JobStatus:
        directory = self.job_directory(job_id)
        if not (directory / JOB_FILE).exists():
            raise KeyError(job_id)
        # The result first: the job thread writes it after the last checkpoint, so the list read next is complete.
        result = read_json(directory / RESULT_FILE)
        checkpoints = self.saved(directory)
        if result is None:
            return JobStatus(job_id, "running", checkpoints)
        return JobStatus(job_id, result["state"], checkpoints, metrics=result["metrics"], error=result.get("error"))

    def cancel(self, job_id: str) -> None:
        """A queued job never starts; a running job ends at its next save; an unknown or ended job stays as it is."""
        directory = self.job_directory(job_id)
        with self.jobs_lock:
            if not (directory / JOB_FILE).exists() or (directory / RESULT_FILE).exists():
                return
            # A second service can finish the job while we write. Keep whichever result was published first.
            with tempfile.NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as result:
                json.dump({"state": "failed", "metrics": {}, "error": "cancelled"}, result)
                result.flush()
                os.fsync(result.fileno())
                with suppress(FileExistsError):
                    os.link(result.name, directory / RESULT_FILE)
            fsync_dir(directory)
            if job_id in self.queue:
                self.queue.remove(job_id)

    def close(self) -> None:
        with self.jobs_lock:
            if self.closed:
                return
            self.closed = True
            self.jobs_lock.notify_all()
        self.stop_running()
        if self.job_thread is not None:
            self.job_thread.join()
        for thread in self.concurrent_threads:
            thread.join()
        self.close_resources()

    # -- The job thread

    def run_jobs(self) -> None:
        """The job thread: take the queued jobs in order until the component closes. It runs each job itself, so one
        at a time; a component with ``concurrent_jobs`` gets a thread for each job, so they run at once."""
        while True:
            with self.jobs_lock:
                while not self.queue and not self.closed:
                    self.jobs_lock.wait()
                if self.closed:
                    return
                job_id = self.queue.popleft()
                if self.facts.concurrent_jobs:
                    thread = threading.Thread(
                        target=self.run_job_with_retry,
                        args=(job_id,),
                        name=f"reef-{self.facts.name}-job-{job_id[:8]}",
                        daemon=True,
                    )
                    self.concurrent_threads = [*(live for live in self.concurrent_threads if live.is_alive()), thread]
                    thread.start()
                    continue
            try:
                self.run_job(job_id)
            except OSError as exc:
                self.retry_job(job_id, exc)

    def retry_job(self, job_id: str, exc: OSError, *, wait_first: bool = False) -> None:
        """Put a job whose result could not be written back in the queue, after a short delay.

        The retry writes the result that the run gave (``unwritten_results``), and the other jobs wait no longer than
        this retry. The thread lives on, so the worker keeps its lease and the queue never stalls.
        """
        logger.error(
            "%s could not write the result of training job %s; it tries again", self.facts.name, job_id, exc_info=exc
        )
        with self.jobs_lock:
            if self.closed:
                return
            if wait_first:
                self.jobs_lock.wait_for(lambda: self.closed, timeout=RETRY_SECONDS)
                if not self.closed:
                    self.queue.appendleft(job_id)
                    self.jobs_lock.notify_all()
            else:
                self.queue.appendleft(job_id)
                self.jobs_lock.notify_all()
                self.jobs_lock.wait_for(lambda: self.closed, timeout=RETRY_SECONDS)

    def run_job_with_retry(self, job_id: str) -> None:
        """Run a job of a component with ``concurrent_jobs``; a failed result write is tried again after a delay."""
        try:
            self.run_job(job_id)
        except OSError as exc:
            self.retry_job(job_id, exc, wait_first=True)

    def run_job(self, job_id: str) -> None:
        """Run the job ``job_id`` to its end and write its result; a job that a cancel ended never starts."""
        directory = self.job_directory(job_id)
        with self.jobs_lock:
            cancelled = (directory / RESULT_FILE).exists()
        result = self.unwritten_results.get(job_id)
        if result is None and not cancelled:
            try:
                submitted = read_json(directory / JOB_FILE)
                if submitted is None:
                    raise RuntimeError(f"training job {job_id} has no job file")
                job = submitted_job(job_id, self.facts.name, submitted)
                result = {"state": "finished", "metrics": dict(self.run(job, directory))}
            except Exception as exc:
                logger.exception("%s training job %s failed", self.facts.name, job_id)
                metrics = exc.metrics if isinstance(exc, JobFailedWithMetricsError) else {}
                result = {"state": "failed", "metrics": metrics, "error": f"{type(exc).__name__}: {exc}"}
        with self.jobs_lock:
            if result is not None:
                self.unwritten_results[job_id] = result
            # A job of a closed component did not end: a restart resumes it.
            if not self.closed and result is not None and not (directory / RESULT_FILE).exists():
                write_json(directory / RESULT_FILE, result)
            self.unwritten_results.pop(job_id, None)

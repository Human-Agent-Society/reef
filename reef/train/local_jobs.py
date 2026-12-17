"""Training components that run their jobs in a thread of this process and keep each job in a directory.

``LocalJobComponent`` is the base of the Tinker and Slime components. It owns
the job bookkeeping that the ``TrainingComponent`` contract asks for: a job is
durable once ``submit`` returns, jobs run one at a time in submission order (or at once, for a subclass with
``concurrent_jobs``),
``status`` reads a job from its files, and a restarted component resumes each
job that has not ended. A subclass trains one job in :meth:`run`.
"""

from __future__ import annotations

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

from reef.protocol.training import local
from reef.protocol.training.jobs import JobPayload
from reef.storage.data.job_data import JobDataRef, LocalJobData
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.component import JobFailedWithMetricsError, JobStatus, SavedCheckpoint, TrainingComponent, TrainingJob

logger = logging.getLogger(__name__)

JOB_FILE = local.JOB_FILE
RESULT_FILE = local.RESULT_FILE
CHECKPOINTS_FILE = local.CHECKPOINTS_FILE


def saved_checkpoints(directory: Path) -> tuple[SavedCheckpoint, ...]:
    """The checkpoints that the job in ``directory`` saved so far (``LocalJobComponent.save_checkpoint``); none for
    a directory that does not exist yet."""
    value = read_json(directory / CHECKPOINTS_FILE)
    return local.decode_checkpoints(value)


def submitted_job(job_id: str, backend: str, submitted: Mapping[str, Any]) -> TrainingJob:
    """The ``TrainingJob`` that ``LocalJobComponent.submit`` wrote as ``JOB_FILE`` of the job ``job_id``."""
    submission = local.Submission.from_dict(backend, submitted)
    job = submission.payload
    reader = LocalJobData(submission.path, submission.task_paths)
    return TrainingJob(
        job_id,
        backend,
        job.start,
        JobDataRef.from_dict(job.data, reader),
        job.parameters,
        scenario=submission.scenario,
        request_id=submission.request_id,
        component=job.component,
        previous_job_id=job.previous_job_id,
        train_from_artifact_id=job.train_from_artifact_id,
        model=job.model,
    )


class LocalJobComponent(TrainingComponent):
    """A training component that runs its jobs in threads of its own process: one job at a time, or every submitted
    job at once when the subclass has ``concurrent_jobs``.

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

    def __init__(self, jobs_root: Path) -> None:
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.jobs_lock = threading.Condition()
        self.queue: deque[str] = deque()
        self.closed = False
        self.job_thread: threading.Thread | None = None
        #: The threads of the jobs that a component with ``concurrent_jobs`` runs beside its job thread.
        self.concurrent_threads: list[threading.Thread] = []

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
        self.job_thread = threading.Thread(target=self.run_jobs, name=f"reef-{self.name}-jobs", daemon=True)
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
                logger.info("%s dropped checkpoint %d of an ended job", self.name, checkpoint.step)
                return
            saved = (*self.saved(directory), checkpoint)
            write_json(directory / CHECKPOINTS_FILE, local.encode_checkpoints(saved))

    def stopping(self, directory: Path) -> bool:
        """Whether the job in ``directory`` should stop at its next save: it was cancelled or the component closes."""
        with self.jobs_lock:
            return self.closed or (directory / RESULT_FILE).exists()

    # -- TrainingComponent

    def submit(self, job: TrainingJob) -> None:
        directory = self.job_directory(job.job_id)
        with self.jobs_lock:
            if self.closed:
                raise RuntimeError(f"the {self.name} training component is closed")
            if (directory / JOB_FILE).exists():
                return
            self.check_job(job)
            submission = local.Submission(
                JobPayload.of(job), job.scenario, job.request_id, job.data_dir, job.data.task_paths
            )
            write_json(directory / JOB_FILE, submission.to_dict())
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
        return local.decode_result(job_id, checkpoints, result)

    def cancel(self, job_id: str) -> None:
        """A queued job never starts; a running job ends at its next save; an unknown or ended job stays as it is."""
        directory = self.job_directory(job_id)
        with self.jobs_lock:
            if not (directory / JOB_FILE).exists() or (directory / RESULT_FILE).exists():
                return
            write_json(directory / RESULT_FILE, local.encode_result({}, error="cancelled"))
            if job_id in self.queue:
                self.queue.remove(job_id)

    def close(self) -> None:
        with self.jobs_lock:
            if self.closed:
                return
            self.closed = True
            self.jobs_lock.notify_all()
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
                if self.concurrent_jobs:
                    thread = threading.Thread(
                        target=self.run_job, args=(job_id,), name=f"reef-{self.name}-job-{job_id[:8]}", daemon=True
                    )
                    self.concurrent_threads = [*(live for live in self.concurrent_threads if live.is_alive()), thread]
                    thread.start()
                    continue
            self.run_job(job_id)

    def run_job(self, job_id: str) -> None:
        """Run the job ``job_id`` to its end and write its result; a job that a cancel ended never starts."""
        directory = self.job_directory(job_id)
        with self.jobs_lock:
            cancelled = (directory / RESULT_FILE).exists()
        result: dict[str, Any] | None = None
        if not cancelled:
            try:
                submitted = read_json(directory / JOB_FILE)
                if submitted is None:
                    raise RuntimeError(f"training job {job_id} has no job file")
                job = submitted_job(job_id, self.name, submitted)
                result = local.encode_result(self.run(job, directory))
            except Exception as exc:
                logger.exception("%s training job %s failed", self.name, job_id)
                metrics = exc.metrics if isinstance(exc, JobFailedWithMetricsError) else {}
                result = local.encode_result(metrics, error=f"{type(exc).__name__}: {exc}")
        with self.jobs_lock:
            # A job of a closed component did not end: a restart resumes it.
            if not self.closed and result is not None and not (directory / RESULT_FILE).exists():
                write_json(directory / RESULT_FILE, result)

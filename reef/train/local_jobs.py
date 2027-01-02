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
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.protocol.base import JsonValue, ReefError
from reef.storage.data.job_data import JobDataRef, LocalJobData
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.component import JobFailedWithMetricsError, TrainingBackendFacts, TrainingComponent
from reef.train.software import training_software

logger = logging.getLogger(__name__)

#: How long the job thread waits before it runs a job again whose result could not be written.
RETRY_SECONDS = 5.0

#: The submitted job, which a restarted component resumes from.
JOB_FILE = "job.json"
#: The job's end: its state, metrics and error. A job without it has not ended.
RESULT_FILE = "result.json"
#: The checkpoints a job saved so far, in step order.
CHECKPOINTS_FILE = "checkpoints.json"
#: The cross-process exclusive ``flock`` file held while a process runs a job and writes its result.
RUN_LOCK_FILE = ".run.lock"
#: How often a job waiting for another process's ``RUN_LOCK_FILE`` checks ``close`` and ``cancel``.
RUN_LOCK_POLL_SECONDS = 0.05


class JobPublicationError(ReefError, OSError):
    """Raised when publishing this process's ``JOB_FILE`` update fails with an ``OSError``."""

    code = "job_publication_failed"
    retryable = True


def valid_submitted_at_ns(record: Mapping[str, Any] | None) -> int | None:
    """Return ``record["submitted_at_ns"]`` when it is an integer (excluding ``bool``), else ``None``."""
    if not isinstance(record, Mapping):
        return None
    value = record.get("submitted_at_ns")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def adopted_job_record(
    current: Mapping[str, Any] | None,
    submitted: Mapping[str, Any],
    job_path: Path,
) -> dict[str, Any] | None:
    """Return the ``JOB_FILE`` record to write for an adopted job, or ``None`` if ``current`` already matches.

    Preserves an existing ``submitted_at_ns`` timestamp or records ``job_path``'s modification time in
    nanoseconds so updating local paths does not move the job behind later submissions in
    :meth:`LocalJobComponent.start_jobs`.
    """
    if current is None:
        return None
    target = dict(submitted)
    recorded_at = valid_submitted_at_ns(current)
    if recorded_at is not None:
        target["submitted_at_ns"] = recorded_at
    elif "submitted_at_ns" not in current:
        target.pop("submitted_at_ns", None)
    if current == target:
        return None
    if valid_submitted_at_ns(target) is None:
        target["submitted_at_ns"] = job_path.stat().st_mtime_ns
    return target


def job_submission_order(directory: Path) -> int:
    """The submission timestamp in nanoseconds used by ``start_jobs`` to order unfinished jobs."""
    job_path = directory / JOB_FILE
    with suppress(OSError, ValueError):
        recorded_at = valid_submitted_at_ns(read_json(job_path))
        if recorded_at is not None:
            return recorded_at
    return job_path.stat().st_mtime_ns


def job_file_data(data: JobDataRef) -> dict[str, Any]:
    """The JSON form of ``data`` stored in ``JOB_FILE``, including its local ``path`` and ``task_paths``."""
    return {
        **data.to_dict(),
        "path": str(data.path),
        "task_paths": [str(path) for path in data.task_paths],
    }


def resolve_checkpoint_path(recorded: str, directory: Path, *, recorded_directory: str | None = None) -> str:
    """Resolve a persisted checkpoint path ``recorded`` against the adopting host's job ``directory``.

    When ``recorded_directory`` is given, paths under that job directory relocate under ``directory``, and paths
    under its shared parent root (``parent.parent``) relocate under ``directory.parent.parent`` when the job and
    jobs-directory names match. Without ``recorded_directory`` (legacy ``checkpoints.json`` entries), keep paths
    that already exist and otherwise search under ``directory`` and its shared parent root for an existing match.
    """
    if recorded_directory:
        old_dir = Path(recorded_directory)
        if old_dir == directory:
            return recorded
        recorded_path = Path(recorded)
        if recorded_path.is_relative_to(old_dir):
            return str(directory / recorded_path.relative_to(old_dir))
        old_root = old_dir.parent.parent
        new_root = directory.parent.parent
        if (
            old_dir.name == directory.name
            and old_dir.parent.name == directory.parent.name
            and old_root != old_root.parent
            and recorded_path.is_relative_to(old_root)
        ):
            return str(new_root / recorded_path.relative_to(old_root))
        return recorded

    recorded_path = Path(recorded)
    with suppress(OSError):
        if recorded_path.exists():
            return recorded
    parts = recorded_path.parts
    for idx in range(len(parts) - 3, -1, -1):
        if parts[idx] == directory.parent.name and parts[idx + 1] == directory.name:
            candidate = directory.joinpath(*parts[idx + 2 :])
            with suppress(OSError):
                if candidate.exists():
                    return str(candidate)
    shared_root = directory.parent.parent
    if shared_root != shared_root.parent:
        for idx in range(len(parts) - 2, -1, -1):
            if parts[idx] == shared_root.name:
                candidate = shared_root.joinpath(*parts[idx + 1 :])
                with suppress(OSError):
                    if candidate.exists():
                        return str(candidate)
        child_names: set[str] = set()
        with suppress(OSError):
            for child in shared_root.iterdir():
                with suppress(OSError):
                    if child.is_dir() and child.name != directory.parent.name:
                        child_names.add(child.name)
        for idx in range(len(parts) - 2, -1, -1):
            if parts[idx] in child_names:
                candidate = shared_root.joinpath(*parts[idx:])
                with suppress(OSError):
                    if candidate.exists():
                        return str(candidate)
    return recorded


def saved_checkpoints(directory: Path) -> tuple[SavedCheckpoint, ...]:
    """The checkpoints that the job in ``directory`` saved so far (``LocalJobComponent.save_checkpoint``); none for
    a directory that does not exist yet.

    Persisted checkpoint paths are resolved against ``directory`` so a replacement worker that mounts the shared
    training directory at a different absolute path reads the relocated checkpoint and artifact paths.
    """
    value = read_json(directory / CHECKPOINTS_FILE)
    if value is None:
        return ()
    return tuple(
        SavedCheckpoint(
            entry["step"],
            resolve_checkpoint_path(entry["path"], directory, recorded_directory=entry.get("directory")),
            resolve_checkpoint_path(entry["artifact_path"], directory, recorded_directory=entry.get("directory")),
            entry["metrics"],
        )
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
    saved so far, each ``{"step", "path", "artifact_path", "metrics", "directory"?, "software"?}``) and,
    once the job ended, ``result.json`` (``{"state", "metrics", "error"?}``).
    ``jobs_root/.run-scope`` holds the ``run_scope`` of the directory, a UUID that the first reader writes.
    A job's metrics and its checkpoints' metrics must encode as JSON. The job
    thread writes a job's last checkpoint before its result, so a job with a
    result has its complete checkpoint list. The process that runs the jobs
    calls :meth:`start_jobs` (``reef.train.service.worker.TrainingJobWorker.start``);
    until then no job runs. Several services can share ``jobs_root``: a ``submit`` of a job that another
    process recorded and left unended runs the job here, from its checkpoints.
    """

    #: The packages that train a job and whose version does not name their source (``training_software``).
    source_packages: ClassVar[tuple[str, ...]] = ("reef",)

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
        #: The IDs of the jobs that a thread of this process runs now, or that wait for a retry (``retry_job``).
        #: A job is in ``queue`` or here until it ends, never in both. ``jobs_lock`` guards it.
        self.active_jobs: set[str] = set()
        #: This process's job data, resolved start, and serialized ``job_file_data`` for each queued job submitted
        #: to this process (fresh or adopted), by job ID. Another process sharing ``jobs_root`` can rewrite
        #: ``JOB_FILE`` with its own local paths before this process runs the job.
        self.adopted_submissions: dict[str, tuple[JobDataRef, str, dict[str, Any]]] = {}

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

    def start_jobs(self, *, resume_existing: bool = True) -> None:
        """Run the jobs that have not ended, in submission order: those a previous process left and those submitted.

        With ``resume_existing`` False, only the jobs submitted to this process run. A queue-backed service passes
        it (``TrainingJobWorker.start``): its work queue says which worker runs a job, and that worker's ``submit``
        continues a job that another process left. A second call changes nothing.
        """
        if self.job_thread is not None:
            return
        training_software(self.source_packages)
        if resume_existing:
            with self.jobs_lock:
                unfinished = [
                    path
                    for path in self.jobs_root.iterdir()
                    if (path / JOB_FILE).is_file() and not (path / RESULT_FILE).exists()
                ]
                # Every queued job has a job file and no result, so the directory listing is the whole queue.
                # ``submitted_at_ns`` (falling back to the job file's mtime) keeps submission order across path updates.
                self.queue = deque(
                    path.name for path in sorted(unfinished, key=lambda path: (job_submission_order(path), path.name))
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
        and continues after them. Raising ends the job as failed, with the metrics of a
        ``JobFailedWithMetricsError`` if it is one. Either way the result also has ``progress_metrics``.
        """

    def progress_metrics(self, directory: Path) -> Mapping[str, Any]:
        """What every result of ``run`` reports of the job in ``directory``; a metric of ``run`` itself wins.

        ``trained_steps`` is the step of the job's last saved checkpoint, or 0 for a job that saved none. A component
        whose checkpoints count no training steps overrides this.
        """
        saved = self.saved(directory)
        return {"trained_steps": saved[-1].step if saved else 0}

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
        was complete when its result was written. Existing entries keep their recorded paths and origin metadata
        so legacy and previously relocated checkpoints continue resolving across further mount changes.
        """
        with self.jobs_lock:
            if (directory / RESULT_FILE).exists():
                logger.info("%s dropped checkpoint %d of an ended job", self.facts.name, checkpoint.step)
                return
            existing = read_json(directory / CHECKPOINTS_FILE)
            entries = list(existing["checkpoints"]) if existing is not None else []
            entries.append(
                {
                    "step": checkpoint.step,
                    "path": checkpoint.path,
                    "artifact_path": checkpoint.artifact_path,
                    "metrics": dict(checkpoint.metrics),
                    "software": training_software(self.source_packages),
                    "directory": str(directory),
                }
            )
            write_json(directory / CHECKPOINTS_FILE, {"checkpoints": entries})

    def checkpoint_software(self, job_id: str, step: int) -> Mapping[str, JsonValue] | None:
        """What ``save_checkpoint`` recorded: another process can have saved the checkpoint."""
        value = read_json(self.job_directory(job_id) / CHECKPOINTS_FILE)
        entries = () if value is None else value["checkpoints"]
        return next((entry.get("software") for entry in entries if entry["step"] == step), None)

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
                # This process or another one that shares ``jobs_root`` recorded the job. A job that has not ended
                # and that this process neither queues nor runs was left by another process, which stopped or lost
                # it: this process runs it, from its checkpoints.
                job_id = job.job_id
                if (directory / RESULT_FILE).exists() or job_id in self.active_jobs:
                    return
                if job_id in self.queue:
                    if job_id not in self.adopted_submissions and job_id not in self.unwritten_results:
                        self.adopted_submissions[job_id] = (job.data, job.start, job_file_data(job.data))
                    return
                # Resolve local paths before queueing so a read error retries in the worker instead of failing the job.
                file_data = job_file_data(job.data)
                logger.info("%s continues training job %s, which another process recorded", self.facts.name, job_id)
                self.adopted_submissions[job_id] = (job.data, job.start, file_data)
                self.queue.append(job_id)
                self.jobs_lock.notify_all()
                return
            self.check_modalities(job)
            self.check_job(job)
            file_data = job_file_data(job.data)
            write_json(
                directory / JOB_FILE,
                {
                    "scenario": job.scenario,
                    "start": job.start,
                    # The job's process has no data store, so the file names the local copies.
                    "data": file_data,
                    "parameters": dict(job.parameters),
                    "request_id": job.request_id,
                    "component": job.component,
                    "previous_job_id": job.previous_job_id,
                    "train_from_artifact_id": job.train_from_artifact_id,
                    "model": job.model,
                },
            )
            self.adopted_submissions[job.job_id] = (job.data, job.start, file_data)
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
            self.adopted_submissions.pop(job_id, None)
            self.jobs_lock.notify_all()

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
                self.active_jobs.add(job_id)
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
        """Put a job whose start (``RUN_LOCK_FILE`` or ``JOB_FILE`` publication) or result write failed back in the
        queue, after a short delay.

        For a failed result write, the retry stays at the front of the queue and writes the result that the run gave
        (``unwritten_results``). For a job that has not finished yet, it moves to the back of the queue with its
        ``adopted_submissions`` entry kept so ready jobs can still run. The other jobs wait no longer than this retry.
        The thread lives on, so the worker keeps its lease and the queue never stalls.
        """
        if isinstance(exc, JobPublicationError):
            action = "publish"
        elif job_id in self.unwritten_results:
            action = "write the result of"
        else:
            action = "start"
        logger.error("%s could not %s training job %s; it tries again", self.facts.name, action, job_id, exc_info=exc)
        with self.jobs_lock:
            if self.closed:
                self.active_jobs.discard(job_id)
                return
            # The job leaves ``active_jobs`` for ``queue`` within one hold of the lock, so a ``submit`` meanwhile
            # does not queue it twice. Finished jobs stay at the front so their result lands first; jobs that could
            # not start move behind ready jobs so a persistent error on one job never starves the rest.
            if wait_first:
                self.jobs_lock.wait_for(lambda: self.closed, timeout=RETRY_SECONDS)
                self.active_jobs.discard(job_id)
                if not self.closed:
                    (self.queue.appendleft if job_id in self.unwritten_results else self.queue.append)(job_id)
                    self.jobs_lock.notify_all()
            else:
                self.active_jobs.discard(job_id)
                (self.queue.appendleft if job_id in self.unwritten_results else self.queue.append)(job_id)
                self.jobs_lock.notify_all()
                self.jobs_lock.wait_for(lambda: self.closed, timeout=RETRY_SECONDS)

    def run_job_with_retry(self, job_id: str) -> None:
        """Run a job of a component with ``concurrent_jobs``; a failed publication or result write retries after a delay."""
        try:
            self.run_job(job_id)
        except OSError as exc:
            self.retry_job(job_id, exc, wait_first=True)

    @contextmanager
    def run_lock(self, directory: Path) -> Iterator[bool]:
        """Hold the exclusive cross-process lock of ``directory`` (``RUN_LOCK_FILE``) until the block ends.

        Yields ``True`` once this thread holds the lock (or when running on Windows, where ``fcntl.flock`` is absent),
        and ``False`` if the component closes or the job is cancelled before the lock becomes free. A subclass that
        enforces cross-process ownership through its own locks (such as ``SlimeTrainingComponent``) may override it.
        """
        if os.name == "nt":
            yield not self.stopping(directory)
            return
        # Reef imports on platforms without fcntl; POSIX run ownership uses flock.
        import fcntl

        descriptor = os.open(directory / RUN_LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o660)
        acquired = False
        try:
            while not self.stopping(directory):
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    with self.jobs_lock:
                        if self.closed or (directory / RESULT_FILE).exists():
                            break
                        self.jobs_lock.wait(timeout=RUN_LOCK_POLL_SECONDS)
            yield acquired
        finally:
            os.close(descriptor)

    def publish_adopted_job(self, directory: Path, submitted: Mapping[str, Any]) -> None:
        """Atomically write this process's ``JOB_FILE`` record ``submitted`` in ``directory`` when it differs.

        Preserves the job's original submission timestamp (``submitted_at_ns``) so rewriting local paths does not
        reorder the job in :meth:`start_jobs`. The caller holds ``RUN_LOCK_FILE`` and confirmed that
        ``RESULT_FILE`` does not exist. A subclass whose child process can outlive the run lock under a separate
        lock may defer the write until it holds that lock and re-compare against ``JOB_FILE`` there. Raises
        ``JobPublicationError`` on ``OSError``.
        """
        job_path = directory / JOB_FILE
        try:
            target = adopted_job_record(read_json(job_path), submitted, job_path)
            if target is not None:
                write_json(job_path, target)
        except OSError as exc:
            raise JobPublicationError(f"could not publish {job_path}: {exc}") from exc

    def run_job(self, job_id: str) -> None:
        """Run the job ``job_id`` to its end and write its result; a job that a cancel ended never starts.

        Holds ``RUN_LOCK_FILE`` across the entire run (including outcome, tree, and result writes) so two processes
        sharing ``jobs_root`` never execute or publish the same job concurrently. A job that ``submit`` recorded on
        this process (fresh or adopted) reads this process's job data and resolved start (``adopted_submissions``)
        and passes the updated ``JOB_FILE`` record to :meth:`publish_adopted_job` once the run lock is held and no
        ``RESULT_FILE`` exists. A ``JobPublicationError`` (including an ``OSError`` reading or publishing ``JOB_FILE``)
        restores ``adopted_submissions`` (unless the job was cancelled or the component closed) and propagates without
        writing a result so ``retry_job`` queues the job again.
        The job leaves ``active_jobs`` once its result is written; a failed write or publication leaves it to
        ``retry_job``.
        """
        directory = self.job_directory(job_id)
        with self.run_lock(directory) as acquired:
            if not acquired:
                with self.jobs_lock:
                    if self.closed or (directory / RESULT_FILE).exists():
                        self.adopted_submissions.pop(job_id, None)
                    self.unwritten_results.pop(job_id, None)
                    self.active_jobs.discard(job_id)
                return
            with self.jobs_lock:
                closed = self.closed
                cancelled = (directory / RESULT_FILE).exists()
                adopted = self.adopted_submissions.pop(job_id, None)
            result = self.unwritten_results.get(job_id)
            if result is None and not cancelled and not closed:
                try:
                    try:
                        submitted = read_json(directory / JOB_FILE)
                    except OSError as exc:
                        raise JobPublicationError(f"could not read {directory / JOB_FILE}: {exc}") from exc
                    if submitted is None:
                        raise RuntimeError(f"training job {job_id} has no job file")
                    job = submitted_job(job_id, self.facts.name, submitted)
                    if adopted is not None:
                        adopted_data, adopted_start, adopted_file_data = adopted
                        job = replace(job, data=adopted_data, start=adopted_start)
                        updated = {**submitted, "start": adopted_start, "data": adopted_file_data}
                        try:
                            self.publish_adopted_job(directory, updated)
                        except JobPublicationError:
                            raise
                        except OSError as exc:
                            raise JobPublicationError(f"could not publish {directory / JOB_FILE}: {exc}") from exc
                    result = {"state": "finished", "metrics": dict(self.run(job, directory))}
                except JobPublicationError:
                    with self.jobs_lock:
                        cancelled_or_closed = self.closed
                        if not cancelled_or_closed:
                            with suppress(OSError):
                                cancelled_or_closed = (directory / RESULT_FILE).exists()
                        if cancelled_or_closed:
                            self.active_jobs.discard(job_id)
                            return
                        if adopted is not None:
                            self.adopted_submissions.setdefault(job_id, adopted)
                    raise
                except Exception as exc:
                    logger.exception("%s training job %s failed", self.facts.name, job_id)
                    metrics = exc.metrics if isinstance(exc, JobFailedWithMetricsError) else {}
                    result = {"state": "failed", "metrics": metrics, "error": f"{type(exc).__name__}: {exc}"}
            with self.jobs_lock:
                if result is not None:
                    self.unwritten_results[job_id] = result
                # A job of a closed component did not end: a restart resumes it.
                if not self.closed and result is not None and not (directory / RESULT_FILE).exists():
                    try:
                        progress = self.progress_metrics(directory)
                    except (ValueError, TypeError, LookupError, AttributeError):
                        # A corrupt checkpoint list costs the job this metric, not its result or the later jobs. An
                        # OSError goes on to the caller, which tries again as it does for a failed write.
                        logger.exception("%s could not count the steps of job %s", self.facts.name, job_id)
                        progress = {}
                    metrics = {**progress, **result["metrics"]}
                    write_json(directory / RESULT_FILE, {**result, "metrics": metrics})
                self.unwritten_results.pop(job_id, None)
                self.active_jobs.discard(job_id)

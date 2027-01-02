"""Prepare checkpoints concurrently and submit each artifact's versions in commit order."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import RLock, current_thread

from reef.observability.base import TrainingExperimentEvent


@dataclass(frozen=True)
class CheckpointRun(ABC):
    """A run that reads checkpoints concurrently and publishes only ready versions in commit order."""

    run_id: str

    @abstractmethod
    def prepare(self, event: TrainingExperimentEvent) -> object | None:
        """Read the checkpoint files without holding the run lock."""

    @abstractmethod
    def publish(self, prepared: Future[object | None]) -> None:
        """Publish a completed read, handling preparation and provider errors so later versions can proceed."""


@dataclass(frozen=True)
class CheckpointUpload:
    """Publish a prepared artifact or skip it on failure. In either case signal completion."""

    run: CheckpointRun
    prepared: Future[object | None]
    logged: Future[None]


class CheckpointUploads:
    """Share the tracker's lifecycle lock, but release it before preparing, logging or waiting."""

    def __init__(self, lock: RLock) -> None:
        self.lock = lock
        self.closed = False
        self.upload_executor: ThreadPoolExecutor | None = None
        self.pending_uploads: dict[str, set[Future[None]]] = {}
        # Per checkpoint artifact name, its uploads whose version is not logged yet, in the order of their commits, and
        # the names whose versions a pool task logs now (``log_versions``).
        self.upload_queues: dict[str, deque[CheckpointUpload]] = {}
        self.logging_names: set[str] = set()

    def submit(self, run: CheckpointRun, name: str, event: TrainingExperimentEvent) -> None:
        """Upload one checkpoint as a version of its artifact name, without waiting.

        A thread of the pool reads the files at once (``prepare_checkpoint``). The versions of one name are logged in
        the order of their commits by one pool task at a time (``log_versions``): a version waits for the read of each
        earlier version of its name, and a failed read logs nothing. No thread waits for a read, and the submitting
        thread logs nothing: a pool thread that ends a read logs the ready versions of its name itself."""
        run_id = run.run_id
        with self.lock:
            if self.closed:
                return
            if self.upload_executor is None:
                self.upload_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reef-wandb-upload")
            executor = self.upload_executor
            upload = CheckpointUpload(run, executor.submit(run.prepare, event), Future())
            self.upload_queues.setdefault(name, deque()).append(upload)
            self.pending_uploads.setdefault(run_id, set()).add(upload.logged)

        def cleanup(done: Future[None]) -> None:
            with self.lock:
                entries = self.pending_uploads.get(run_id)
                if entries is not None:
                    entries.discard(done)
                    if not entries:
                        self.pending_uploads.pop(run_id, None)

        submitting_thread = current_thread()

        def start_logging(_: object) -> None:
            with self.lock:
                queue = self.upload_queues.get(name)
                if name in self.logging_names or not queue or not queue[0].prepared.done():
                    return
                self.logging_names.add(name)
            if current_thread() is submitting_thread:
                # The read ended before this callback was added, so the callback runs here: the pool logs.
                executor.submit(self.log_versions, name)
            else:
                # The pool thread that ended the read logs at once, so no other read can delay a ready version.
                self.log_versions(name)

        upload.logged.add_done_callback(cleanup)
        upload.prepared.add_done_callback(start_logging)

    def log_versions(self, name: str) -> None:
        """Log the versions of ``name`` whose read ended, in their order, until the next one is still being read.

        The read of that one starts this task again when it ends: its future is done before its callbacks run, so
        either this loop sees it done, or the callback finds no task of ``name`` and starts one."""
        while True:
            with self.lock:
                queue = self.upload_queues.get(name)
                if not queue or not queue[0].prepared.done():
                    self.logging_names.discard(name)
                    if not queue:
                        self.upload_queues.pop(name, None)
                    return
                upload = queue.popleft()
            try:
                upload.run.publish(upload.prepared)
            finally:
                upload.logged.set_result(None)

    def drain(self, run_id: str | None = None) -> None:
        while True:
            with self.lock:
                if run_id is None:
                    pending = [future for entries in self.pending_uploads.values() for future in entries]
                else:
                    pending = list(self.pending_uploads.get(run_id, ()))
            if not pending:
                return
            wait(pending)

    def stop(self) -> ThreadPoolExecutor | None:
        """Stop admissions while the tracker detaches its runs. The caller drains outside the lock."""
        with self.lock:
            self.closed = True
            pool, self.upload_executor = self.upload_executor, None
            return pool

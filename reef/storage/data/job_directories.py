"""The job data directories of a data store: what the training jobs read, and when a job used each one last.

``JobDirectories`` writes a job's data directory, opens it for a job and gives its local copy, and deletes the
directories that no job used for their time to live. ``JobDirectoryUses`` is its record of the last use of each
directory; the SQL data store keeps it in ``data_job_directory``.
"""

from __future__ import annotations

import logging
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from reef.core.work.jobs import JobLoader, JobPayload
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_batches import ordered_job_reads
from reef.storage.data.job_data import (
    JOB_DATA_PREFIX,
    JobDataReader,
    JobDataRef,
    SampleBatches,
    job_data_key,
    job_task_files,
    trajectory_directory_key,
    write_job_data,
    write_job_data_batches,
)
from reef.storage.data.segments import DirectoryStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.data.training_job import TrainingJob

logger = logging.getLogger(__name__)

#: The task directories that ``job_task_paths`` reads from the task file store at the same time. A remote store
#: downloads each directory, and one download at a time takes minutes for some thousand tasks.
TASK_PATH_READERS = 8

#: The batches of a job's samples that ``write_batches`` reads at the same time by default
#: (``storage.job_data_writers``). Each holds its batch in memory until it is written.
JOB_DATA_WRITERS = 4

#: How long a job data directory that no job used stays: 7 days.
JOB_DIRECTORY_TTL_SECONDS = 7 * 24 * 3600.0


class JobDirectoryUses(ABC):
    """The time of the last use of each job data directory, by the directory's key."""

    @abstractmethod
    def write_use(self, key: str, time: float) -> None:
        """Keep the greater of ``time`` and the stored time as the last use of ``key``."""

    @abstractmethod
    def unused_since(self, time: float) -> tuple[str, ...]:
        """The keys whose last use is before ``time``."""

    @abstractmethod
    def delete_expired(self, key: str, cutoff: float, directories: DirectoryStore) -> bool:
        """When the last use of ``key`` is before ``cutoff``, delete its record and its directory in ``directories``,
        and return True. A failed delete of the directory keeps the record, so that a later cleanup tries again."""


class JobDirectories(JobDataReader, JobLoader[TrainingJob]):
    """The job data directories of a data store.

    Values: ``directories`` keeps the directories, each at ``<JOB_DATA_PREFIX>/<key>``. ``task_files`` keeps the
    directory of each task that a job data directory names. ``uses`` records the last use of each directory.
    ``ttl_seconds`` is how long a directory that no job used stays, and ``writers`` the batches that
    ``write_batches`` reads at the same time.

    A write records a use before it publishes the directory and again after, so a cleanup that runs meanwhile keeps
    the directory, and a cleanup after a failed publication finds its files. Each ``JobDataRef`` that it gives reads
    through it.
    """

    def __init__(
        self,
        directories: DirectoryStore,
        task_files: TaskFileStore,
        uses: JobDirectoryUses,
        *,
        ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        writers: int = JOB_DATA_WRITERS,
    ) -> None:
        self.directories = directories
        self.task_files = task_files
        self.uses = uses
        self.ttl_seconds = ttl_seconds
        self.writers = writers
        self.sweep_protection: ContextVar[tuple[float, frozenset[str]]] = ContextVar(
            "sweep_protection", default=(float("inf"), frozenset())
        )

    def write(self, data: JobData) -> JobDataRef:
        """The reference of the job data directory of ``data``. The directory is written only when the store does
        not hold its key yet."""
        key = job_data_key(data)
        sample_digest = trajectory_directory_key(data)
        directory_key = sample_digest or key
        name = f"{JOB_DATA_PREFIX}/{directory_key}"
        with self.in_use(directory_key):
            uri = self.directories.read_directory_uri(name)
            if uri is None:
                with tempfile.TemporaryDirectory() as staging:
                    directory = Path(staging) / key
                    write_job_data(data, directory)
                    uri = self.directories.write_directory(name, directory)
        return JobDataRef(
            uri,
            key,
            data.data_id,
            data.sample_count,
            data.sample_kind,
            self,
            modalities=data.modalities,
            sample_digest=sample_digest,
        )

    def write_batches(self, data_id: str, batches: SampleBatches, workers: int | None = None) -> JobDataRef:
        """The reference of the job data directory of ``batches``, under the data ID ``data_id``.

        ``workers`` threads, or ``writers`` when it is None, read the batches at once (``write_job_data_batches``),
        so the call holds at most ``workers`` batches. The key is known only after the last batch, so the call always
        writes a local directory, and keeps it in the directory store only when it does not hold that key yet.

        It raises what ``write_job_data_batches`` raises, and then writes nothing to the directory store.
        """
        with tempfile.TemporaryDirectory() as staging:
            directory = Path(staging) / "job-data"
            written = write_job_data_batches(batches, directory, self.writers if workers is None else workers)
            directory_key = written.sample_digest or written.key
            name = f"{JOB_DATA_PREFIX}/{directory_key}"
            with self.in_use(directory_key):
                uri = self.directories.read_directory_uri(name)
                if uri is None:
                    uri = self.directories.write_directory(name, directory)
        return JobDataRef(
            uri,
            written.key,
            data_id,
            written.sample_count,
            written.kind,
            self,
            modalities=written.modalities,
            sample_digest=written.sample_digest,
        )

    def job_directory(self, uri: str) -> Path:
        return self.directories.open_directory(uri)

    def job_task_paths(self, directory: Path) -> tuple[Path, ...]:
        files = job_task_files(directory)
        if not files:
            return ()
        paths: list[Path] = []

        def read(index: int) -> Path:
            task = files[index]
            return self.task_files.path(task.partition, task.digest)

        ordered_job_reads(len(files), TASK_PATH_READERS, read, lambda _, path: paths.append(path))
        return tuple(paths)

    def open(self, value: Mapping[str, Any]) -> JobDataRef:
        """The reference that ``JobDataRef.to_dict`` wrote as ``value``. Opening it records a use of its directory."""
        ref = JobDataRef.from_dict(value, self)
        self.uses.write_use(ref.directory_key, time.time())
        return ref

    def open_training_job(self, job_id: str, scenario: str, payload: JobPayload) -> TrainingJob:
        """The job of a queued ``payload``, with its data opened (``open``)."""
        return TrainingJob(
            job_id,
            payload.backend,
            payload.start,
            self.open(payload.data),
            payload.parameters,
            scenario=scenario,
            request_id=None if payload.request is None else payload.request.id,
            component=payload.component,
            previous_job_id=payload.previous_job_id,
            train_from_artifact_id=payload.train_from_artifact_id,
            model=payload.model,
        )

    @contextmanager
    def hold_open_jobs(self, references: Iterable[Mapping[str, Any]], *, started_at: float) -> Iterator[None]:
        """Protect the queue snapshot and uses since its start, even when renewal takes longer than the TTL."""
        keys = frozenset(self.open(reference).directory_key for reference in references)
        earlier, protected = self.sweep_protection.get()
        cutoff = min(earlier, started_at - self.ttl_seconds)
        token = self.sweep_protection.set((cutoff, protected | keys))
        try:
            yield
        finally:
            self.sweep_protection.reset(token)

    def delete_unused(self, time: float) -> int:
        """Delete each directory whose last use is before ``time``, with its use record. Return how many went.

        A directory whose delete fails keeps its record, and the next call tries again. The failure is logged and
        does not stop the deletes of the other directories, nor the other work of ``DataStore.maintain``.
        """
        deleted = 0
        # Selection and the transactional recheck must use the same bound.
        earliest, protected = self.sweep_protection.get()
        cutoff = min(earliest, time)
        for key in self.uses.unused_since(cutoff):
            if key in protected:
                continue
            try:
                deleted += self.uses.delete_expired(key, cutoff, self.directories)
            except OSError:
                logger.warning(
                    "could not delete the job data directory %s; the next cleanup tries again", key, exc_info=True
                )
        return deleted

    @contextmanager
    def in_use(self, key: str) -> Iterator[None]:
        """Record a use of ``key`` now, run the block, and record a use again when the block ends."""
        with self.task_files.publication():
            self.uses.write_use(key, time.time())
            yield
            self.uses.write_use(key, time.time())

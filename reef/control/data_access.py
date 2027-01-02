"""Stores and policy shared by the data operations of a deployment."""

import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from reef.core.errors import ServiceUnavailableError
from reef.core.work.queue import OPEN_STATES
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.data.sync import ScenarioUses


class DataStoreUnavailableError(ServiceUnavailableError):
    """The deployment has no data store, so it serves no data route.

    Its code is ``data_store_unavailable``. It is not retryable: the deployment config must change first.
    """

    code = "data_store_unavailable"
    retryable = False


class TemporaryDirectories(ABC):
    """Where the files of an upload, download, import or export are while it runs."""

    @abstractmethod
    def directory(self) -> AbstractContextManager[Path]:
        """A new empty directory that is removed when the block ends."""


class SystemTemporaryDirectories(TemporaryDirectories):
    """Directories in the system's temporary directory. Those of a killed process stay."""

    @contextmanager
    def directory(self) -> Iterator[Path]:
        with tempfile.TemporaryDirectory(prefix="reef-data-") as directory:
            yield Path(directory)


@dataclass(frozen=True)
class DataAccess:
    """What the data writes and reads use of a process.

    Values: ``store`` is the deployment's data store, or None for a deployment without one; ``queue`` is the work
    queue that carries the data syncs and transfers; ``scenarios`` checks the scenarios that the items name;
    ``trained_modalities`` is what the deployment's weight jobs can train on, or None without weight training
    (``reef.control.scenario.live_objects.trained_modalities``); ``temporary`` holds the
    files of uploads, downloads, imports and exports while they run.

    Purpose: assembly supplies one value per deployment to data routes, evaluation admission and data workers.
    """

    store: DataStore | None
    queue: WorkQueue
    scenarios: ScenarioUses
    trained_modalities: frozenset[str] | None = None
    temporary: TemporaryDirectories = field(default_factory=SystemTemporaryDirectories)

    def require_store(self) -> DataStore:
        """The data store; ``DataStoreUnavailableError`` for a deployment without one."""
        if self.store is None:
            raise DataStoreUnavailableError("this deployment has no data store")
        return self.store


def maintain_training_data(store: DataStore, queue: WorkQueue) -> None:
    """Renew each queued or in-flight job's data before reclaiming expired directories.

    Reading the queue first also protects jobs on the first sweep after a long shutdown. A failed read prevents
    this sweep from deleting data it could not check. Several jobs can share a directory.
    """
    # A directory published after this point may be missing from the queue snapshot.
    started_at = time.time()
    jobs = queue.items(JOBS_QUEUE, states=OPEN_STATES)
    references = [JOB_KIND_CONTRACT.payload_of(item).data for item in jobs]
    # The canonical sample key can refer to more than one on-disk ordering.
    unique = {str(data["uri"]): data for data in references}
    with store.job_directories.hold_open_jobs(unique.values(), started_at=started_at):
        store.maintain()

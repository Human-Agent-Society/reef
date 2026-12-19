"""The data store of a trainer, a job loop or a dispatcher that has no configured data store."""

from __future__ import annotations

from reef.storage.data.store import DataStore
from reef.storage.data.tasks import LocalTaskFileStore, TaskFileStore


def memory_data_store(task_files: TaskFileStore | None = None) -> DataStore:
    """A data store in process memory: SQLite without a file. Its task files go to ``task_files``, or to a temporary
    directory for ``None``.

    A trainer without a scenario session keeps its samples here, and a job loop or a dispatcher without a data store
    keeps its job data directories here. The SQL store is imported on the call, so that the modules that a training
    image imports need no SQLAlchemy.
    """
    from reef.storage.sql.data.store import SQLiteDataStore

    return SQLiteDataStore(None, LocalTaskFileStore() if task_files is None else task_files)

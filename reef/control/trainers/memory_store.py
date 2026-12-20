"""The data store of a trainer, a job loop or a dispatcher that has no configured data store."""

from __future__ import annotations

from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore


def memory_data_store(beside: DataStore | None = None) -> DataStore:
    """A data store in process memory: SQLite without a file.

    With ``beside``, its task files and its job data directories go to those of ``beside``, so that they live as
    long as that store's. Without it, the job data directories go to a temporary directory that the data store
    deletes when it closes, and the task files to the temporary directory of a ``LocalTaskFileStore``, which goes
    when that store closes or is garbage-collected.

    A trainer without a scenario session keeps its samples here, beside the store of its job loop, and a job loop
    or a dispatcher without a data store keeps its job data directories here. The SQL store is imported on the call,
    so that the modules that a training image imports need no SQLAlchemy.
    """
    from reef.storage.sql.data.store import SQLiteDataStore

    if beside is None:
        return SQLiteDataStore(None, LocalTaskFileStore())
    return SQLiteDataStore(None, beside.task_files, job_directories=beside.job_directories.directories)

"""The uses of the job data directories of the SQL data store, in ``data_job_directory``."""

from __future__ import annotations

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from reef.storage.data.job_data import JOB_DATA_PREFIX
from reef.storage.sql.data.database import SQLDataDatabase


class JobDirectoryUses:
    """The last use of each job data directory of a data store.

    Values: ``database`` is the data store's database. Its table ``data_job_directory`` has one row for each key of a
    job data directory that a job used: the key and the time of its last use, in seconds since the epoch. The
    directories are in ``database.job_directories``.

    Purpose: ``SQLDataStore`` delegates the job directory operations of ``DataStore`` to it, so that a directory that
    no job used for its time to live goes, with its row.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def write_job_directory_use(self, key: str, time: float) -> None:
        """Keep the greater of ``time`` and the stored time as the last use of ``key``, in one statement, so two
        writers at once never move the time back."""
        table = self.database.job_directory_table
        with self.database.transaction() as connection:
            insert_use = sqlite_insert(table) if connection.dialect.name == "sqlite" else postgresql_insert(table)
            connection.execute(
                insert_use.values(key=key, last_used_at=time).on_conflict_do_update(
                    index_elements=[table.c.key],
                    set_={"last_used_at": time},
                    where=table.c.last_used_at < time,
                )
            )

    def delete_expired_job_directory(self, key: str, cutoff: float) -> bool:
        """Delete the use row of ``key`` when its last use is before ``cutoff``, and then the directory, in one
        transaction. A writer that registers ``key`` meanwhile waits for the row and then publishes the directory
        again; a failed directory delete rolls the row back, so a later cleanup tries again."""
        table = self.database.job_directory_table
        with self.database.transaction() as connection:
            removed = connection.execute(delete(table).where(table.c.key == key, table.c.last_used_at < cutoff))
            if not removed.rowcount:
                return False
            self.database.job_directories.delete_directory(f"{JOB_DATA_PREFIX}/{key}")
            return True

    def job_directories_unused_since(self, time: float) -> tuple[str, ...]:
        table = self.database.job_directory_table
        with self.database.transaction(read_only=True) as connection:
            return tuple(connection.execute(select(table.c.key).where(table.c.last_used_at < time)).scalars())

    def delete_job_directory_record(self, key: str) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                delete(self.database.job_directory_table).where(self.database.job_directory_table.c.key == key)
            )

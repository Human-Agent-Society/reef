"""The files of tasks: the store that keeps the task directories, and the limits of a task.

A task is a Harbor task directory. Its files can be text or binary, so they
are not in the database. The database keeps the digest of each task
directory. A ``TaskFileStore`` keeps the files under
that digest. The same files always give the same digest, so a repeated save
changes nothing. A deployment selects the file store in
``storage.task_file_backend``: ``local`` selects :class:`LocalTaskFileStore`,
and a plugin reference selects another subclass of :class:`TaskFileStore`.

A client that writes a task directory into the task file store itself computes
the digest with :class:`TaskDirectoryDigest`, one file at a time, in the order of
``task_file_order``. Every client checks a task's files against the same limits
(``task_limit_errors``, or ``TaskLimitChecker`` while it reads an archive): ``MAX_TASK_FILE_BYTES`` for one file,
``MAX_TASK_DIRECTORY_ENTRIES`` for the entries of one directory, and
``MAX_TASK_FILES`` for the files of one task.

The scenario storage archives the partition of a scenario with the scenario.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Literal, Self

from reef.core.errors import MissingResourceError
from reef.core.plugins import Plugin
from reef.protocol.base import ReefError

SplitName = Literal["train", "eval"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "eval")

#: The most bytes of one file of a task: the hard limit of one file on the Hugging Face Hub (500 GB).
MAX_TASK_FILE_BYTES = 500 * 1000**3
#: The most entries, files and directories, directly in one directory of a task: the Hugging Face Hub's limit.
MAX_TASK_DIRECTORY_ENTRIES = 10_000
#: The most files in one task.
MAX_TASK_FILES = 100_000
#: The bytes that ``files_digest`` reads from a file at a time.
DIGEST_CHUNK_BYTES = 1024 * 1024
#: The kinds of ``TaskLimitError``, in the order that ``task_limit_errors`` returns them.
TaskLimitCode = Literal["file_too_large", "too_many_entries", "too_many_files"]
TASK_LIMIT_CODES: tuple[TaskLimitCode, ...] = ("file_too_large", "too_many_entries", "too_many_files")


class TaskStoreError(ReefError):
    """The task file store does not hold the files that a call names, or it refuses the files of a write."""


class TaskFilesNotFoundError(TaskStoreError, MissingResourceError):
    """A partition of the task file store holds no complete task directory of a digest and a name.

    Its code is ``task_files_not_found``.
    """

    code = "task_files_not_found"


class TaskFileStore(Plugin, ABC):
    """Keeps the directory of each task, addressed by the digest of its files.

    The scenario storage owns the store and closes it.

    The store keeps its files in partitions: one for each scenario whose tasks an older
    Reef generated, under the scenario's name, and
    ``data/<owner>`` (``reef.storage.data.item_kinds.task_partition``) for the task items of each data owner.
    The ``partition`` argument of each method names a partition of either kind. The partitions are apart, so that
    ``archive`` retires the files of one scenario with the scenario.
    """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        """Build the store that a deployment names.

        ``config`` is the configuration of the plugin. ``directory`` is
        ``storage.task_file_dir``. A local store keeps the files there. A
        remote store can use it as a local cache.
        """

    @abstractmethod
    def write(self, partition: str, source: Path) -> str:
        """Save a copy of the task directory ``source`` and return the digest of its files, ``files_digest(source)``.

        The copy is durable when the method returns. Raises ``TaskStoreError``
        if ``source`` holds an entry that is not a file or a directory.
        """

    @abstractmethod
    def path(self, partition: str, digest: str) -> Path:
        """Return a local task directory with the files of ``digest``.

        The directory has the name of the saved source directory. The caller
        must not change it. Raises ``TaskStoreError`` if the store does not
        hold the digest.
        """

    def stored_path(self, partition: str, digest: str) -> Path:
        """Return a local task directory with the files of ``digest`` as ``write`` saved them.

        A store whose ``path`` gives a view of the files for trials overrides this method. Such a view can rewrite
        files, or wait until a build makes something that the trials need. A template build reads this directory,
        because the build makes that thing itself. The default is ``path``. Raises ``TaskStoreError`` if the store
        does not hold the digest.
        """
        return self.path(partition, digest)

    def hold(self, path: Path) -> AbstractContextManager[None]:
        """Keep ``path``, a directory that ``path`` returned, on disk until the block ends.

        A reader that uses a directory for long, such as an evaluation trial, holds it. The default holds nothing:
        it is for a store whose directories stay. A store that removes the directories of its local cache overrides
        this method, and removes no held directory.
        """
        return nullcontext()

    @abstractmethod
    def contains(self, partition: str, digest: str, name: str) -> bool:
        """Return whether ``partition`` holds a complete task directory named ``name`` with the files of ``digest``.

        ``partition`` is a scenario, or the partition of a data owner (``reef.storage.data.item_kinds.task_partition``).
        A client can write a directory into the store itself, in the layout of the store: the directory is complete
        when the client has written its last part. When the call returns True, ``path(partition, digest)``
        returns the directory. The call does not read the files or check their digest. Raises ``ValueError`` if
        ``digest`` does not match ``FILES_DIGEST_PATTERN``.
        """

    @abstractmethod
    def archive(self, partition: str) -> tuple[str, ...]:
        """Retire the files of ``partition`` and return the locations of the archive.

        The store moves the files out of ``partition`` into an archive. A partition without files gives ``()``. The
        scenario storage calls it with the name of a scenario when it archives that scenario.
        """

    def delete(self, partition: str, digest: str) -> None:
        """Remove the files of ``digest`` from ``partition``. A missing digest is not an error.

        The default removes nothing: a store whose files stay, such as a remote store, overrides it. The data store
        calls it from ``maintain`` for a digest that no live or deleted item names any more, so a plugin that keeps
        its files forever is safe, and one that deletes them frees the disk. Raises ``ValueError`` if ``digest``
        does not match ``FILES_DIGEST_PATTERN``.
        """

    def digests(self, *, before: float | None = None) -> tuple[tuple[str, str], ...]:
        """The ``(partition, digest)`` pairs that the store holds files for, in no order. The default holds none.

        The data store calls it from ``maintain`` to find the files that no item names any more. A store whose
        files stay overrides it only when it also overrides ``delete``. With ``before``, only the digests whose
        files the store has held since before ``before`` come back, so a write that is still publishing its item
        row keeps its files.
        """
        return ()

    def partitions(self) -> tuple[str, ...]:
        """The partitions that the store has written files for, in no order. The default holds none."""
        return ()

    def close(self) -> None:
        """Release the resources of the store. A second call does nothing. The default holds none."""
        return


__all__ = [
    "MAX_TASK_DIRECTORY_ENTRIES",
    "MAX_TASK_FILES",
    "MAX_TASK_FILE_BYTES",
    "TASK_LIMIT_CODES",
    "SplitName",
    "TaskFileStore",
    "TaskFilesNotFoundError",
    "TaskLimitCode",
    "TaskStoreError",
]

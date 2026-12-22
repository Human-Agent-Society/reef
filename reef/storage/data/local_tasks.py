"""Local task file storage, streaming directory digests, and task size limit checks.

Split out from ``reef.storage.data.tasks`` with zero back-references.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from reef.core.plugins import NoSettings
from reef.protocol.samples import FILES_DIGEST_PATTERN
from reef.storage.data.tasks import (
    DIGEST_CHUNK_BYTES,
    MAX_TASK_DIRECTORY_ENTRIES,
    MAX_TASK_FILE_BYTES,
    MAX_TASK_FILES,
    TASK_LIMIT_CODES,
    TaskFileStore,
    TaskLimitCode,
    TaskStoreError,
)


def task_file_order(relative_path: str) -> tuple[str, ...]:
    """Return the sort key of the file ``relative_path`` of a task directory: the parts of the path.

    ``relative_path`` is relative to the task directory, with ``/`` between its parts. ``files_digest`` takes the
    files in increasing key order. The key compares the paths part by part, not as whole strings: ``a/b`` comes
    before ``a-b``, though ``-`` comes before ``/`` in a string. Raises ``ValueError`` unless ``relative_path`` is a
    non-empty relative path whose parts are not empty, ``.`` or ``..``.
    """
    parts = tuple(relative_path.split("/")) if isinstance(relative_path, str) else ()
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{relative_path!r} is not a relative path in a task directory")
    return parts


class FilesDigest:
    """The legacy content-only digest of a task directory, from its files given one at a time.

    Values: a digest is the triple ``(H, last, remaining)``. ``H`` is the SHA-256 state of the bytes of the directory
    name and of the files given so far. ``last`` is the ``task_file_order`` key of the last file given, or ``None``
    before the first file. ``remaining`` is the count of the bytes of the last file that have not come yet; it is 0
    before the first file. The files come in strictly increasing ``task_file_order``.

    Purpose: a client that writes a task directory into the task file store computes its digest with bounded memory,
    from a stream of each file. ``TaskDirectoryDigest`` uses it to hash file paths and bytes.

    Operations:

    * ``FilesDigest(directory_name)`` begins the digest of a directory named ``directory_name``: ``H`` holds the
      UTF-8 bytes of the name. Raises ``ValueError`` for an empty name.
    * ``add_file(relative_path, size_bytes)`` begins the next file. ``H`` gets the length and the UTF-8 bytes of
      ``relative_path``, and the length ``size_bytes``. Then ``last`` is the key of ``relative_path`` and
      ``remaining`` is ``size_bytes``. Raises ``TaskStoreError`` while ``remaining`` is not 0, for a path that
      ``task_file_order`` refuses or that does not come after ``last``, and for a negative size.
    * ``update(chunk)`` gives the next bytes of the file: ``H`` gets them, and ``remaining`` goes down by their
      count. Raises ``TaskStoreError`` if ``chunk`` holds more than ``remaining`` bytes.
    * ``hexdigest()`` returns the hex digest of ``H``, and changes nothing. Raises ``TaskStoreError`` while
      ``remaining`` is not 0.

    The name of a directory and the files of its ``rglob``, given in ``task_file_order``, give the legacy digest of the
    directory. A directory is not given, so an empty directory does not change the digest.
    """

    def __init__(self, directory_name: str) -> None:
        if not isinstance(directory_name, str) or not directory_name:
            raise ValueError("a task directory has a non-empty name")
        self.hash = hashlib.sha256(directory_name.encode("utf-8"))
        self.last: tuple[str, ...] | None = None
        self.remaining = 0

    def add_file(self, relative_path: str, size_bytes: int) -> None:
        if self.remaining and self.last is not None:
            raise TaskStoreError(f"{'/'.join(self.last)} ended {self.remaining} bytes before its size")
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise TaskStoreError(f"the size of {relative_path} is not a non-negative integer")
        try:
            key = task_file_order(relative_path)
        except ValueError as exc:
            raise TaskStoreError(str(exc)) from exc
        if self.last is not None and key <= self.last:
            raise TaskStoreError(f"{relative_path} does not come after {'/'.join(self.last)} in task_file_order")
        name = relative_path.encode("utf-8")
        # Length prefixes keep two different file lists from giving the same bytes.
        self.hash.update(len(name).to_bytes(8, "big") + name + size_bytes.to_bytes(8, "big"))
        self.last, self.remaining = key, size_bytes

    def update(self, chunk: bytes) -> None:
        if len(chunk) > self.remaining:
            raise TaskStoreError("a chunk goes past the size of the current file")
        self.hash.update(chunk)
        self.remaining -= len(chunk)

    def hexdigest(self) -> str:
        if self.remaining and self.last is not None:
            raise TaskStoreError(f"{'/'.join(self.last)} ended {self.remaining} bytes before its size")
        return self.hash.hexdigest()


class TaskDirectoryDigest:
    """The digest of a task directory's name, file paths, bytes, and executable flags.

    A value holds a ``FilesDigest`` and the SHA-256 state of the digest prefix.
    The prefix starts with the ASCII text ``reef-task-directory-v2`` and a zero byte.
    Then it holds one byte per regular file, in file order.
    The byte is 1 if any executable bit is set and 0 otherwise.

    ``add_file`` starts a file in both states, using its Unix mode for the flag.
    ``update`` adds the next chunk to the content state. Both enforce the order
    and sizes of ``FilesDigest``. ``hexdigest`` hashes the prefix followed by the
    32 content digest bytes. Legacy writers can read ``content.hexdigest()``.
    """

    def __init__(self, directory_name: str) -> None:
        self.content = FilesDigest(directory_name)
        self.flags = hashlib.sha256(b"reef-task-directory-v2\x00")

    def add_file(self, relative_path: str, size_bytes: int, mode: int) -> None:
        self.content.add_file(relative_path, size_bytes)
        self.flags.update(b"\x01" if mode & 0o111 else b"\x00")

    def update(self, chunk: bytes) -> None:
        self.content.update(chunk)

    def hexdigest(self) -> str:
        digest = self.flags.copy()
        digest.update(bytes.fromhex(self.content.hexdigest()))
        return digest.hexdigest()


def files_digest(source: Path) -> str:
    """Return the SHA-256 digest of a task directory's name, file paths, bytes, and executable flags.

    The digest is 64 lowercase hexadecimal digits. A directory adds nothing, so an empty directory does not change
    it. Raises ``TaskStoreError`` if ``source`` holds a symbolic link or a special file.
    """
    return task_directory_digest(source).hexdigest()


def task_directory_digest(source: Path) -> TaskDirectoryDigest:
    """Read a task directory into a digest that also gives its legacy digest.

    The files come in ``task_file_order`` (``TaskDirectoryDigest``), and each is read in chunks of ``DIGEST_CHUNK_BYTES``.
    Raises ``TaskStoreError`` if the directory holds a symbolic link or a special file, or if a file changes size
    while it is read.
    """
    digest = TaskDirectoryDigest(source.name)
    files = ((path, path.relative_to(source).as_posix()) for path in source.rglob("*"))
    for path, relative_path in sorted(files, key=lambda file: task_file_order(file[1])):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise TaskStoreError(f"task directory {source} holds {relative_path}, which is not a file")
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            digest.add_file(relative_path, info.st_size, info.st_mode)
            while chunk := stream.read(DIGEST_CHUNK_BYTES):
                digest.update(chunk)
    return digest


@dataclass(frozen=True)
class TaskLimitError:
    """One limit that a task breaks.

    Values: ``(code, path, message)`` is a limit error if and only if ``code`` is in ``TASK_LIMIT_CODES``, ``path``
    is a relative path in the task directory or ``""`` for the task directory itself, and ``message`` is a non-empty
    English sentence that names the path and the limit. ``file_too_large`` names a file larger than
    ``MAX_TASK_FILE_BYTES``. ``too_many_entries`` names a directory with more than ``MAX_TASK_DIRECTORY_ENTRIES``
    entries. ``too_many_files`` names the task directory, which holds more than ``MAX_TASK_FILES`` files.

    Purpose: ``task_limit_errors`` makes it. A client shows ``code`` and ``message`` for the task, or refuses the
    task with them.
    """

    code: TaskLimitCode
    path: str
    message: str

    def __post_init__(self) -> None:
        if self.code not in TASK_LIMIT_CODES:
            raise ValueError(f"a task limit code is one of {', '.join(TASK_LIMIT_CODES)}")
        if self.path:
            task_file_order(self.path)
        if not self.message:
            raise ValueError("a task limit error has a message")


def task_limit_errors(entries: Iterable[tuple[str, int | None]]) -> list[TaskLimitError]:
    """Return the limits that a task breaks, from the list of its entries.

    Each entry is ``(relative_path, size_bytes)``: the path of a file or a directory relative to the task
    directory, with ``/`` between its parts, and the size of a file or ``None`` for a directory. The parent
    directories of a path count as entries also when the list does not give them, and a path given twice counts
    once. The errors come in the order of ``TASK_LIMIT_CODES``, and in ``task_file_order`` of their paths for one
    code: each file larger than ``MAX_TASK_FILE_BYTES``, each directory (``""`` for the task directory) with more
    than ``MAX_TASK_DIRECTORY_ENTRIES`` entries, and the task directory if it holds more than ``MAX_TASK_FILES``
    files. An empty list means that the task is within the limits. Raises ``ValueError`` for a path that
    ``task_file_order`` refuses, or for a size that is not ``None`` or a non-negative integer.
    """
    sizes: dict[tuple[str, ...], int | None] = {}
    for relative_path, size_bytes in entries:
        parts = task_file_order(relative_path)
        if size_bytes is not None and (
            isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0
        ):
            raise ValueError(f"the size of {relative_path} is not None or a non-negative integer")
        sizes[parts] = size_bytes
    children: dict[tuple[str, ...], set[str]] = {}
    for parts in sizes:
        for depth in range(len(parts)):
            children.setdefault(parts[:depth], set()).add(parts[depth])
    errors = [
        TaskLimitError(
            "file_too_large",
            "/".join(parts),
            f"{'/'.join(parts)} has {size_bytes:,} bytes. The limit is {MAX_TASK_FILE_BYTES:,} bytes.",
        )
        for parts, size_bytes in sorted(sizes.items())
        if size_bytes is not None and size_bytes > MAX_TASK_FILE_BYTES
    ]
    for parts, names in sorted(children.items()):
        if len(names) > MAX_TASK_DIRECTORY_ENTRIES:
            directory = "/".join(parts) or "The task directory"
            errors.append(
                TaskLimitError(
                    "too_many_entries",
                    "/".join(parts),
                    f"{directory} has {len(names):,} entries. The limit is {MAX_TASK_DIRECTORY_ENTRIES:,}.",
                )
            )
    file_count = sum(1 for size_bytes in sizes.values() if size_bytes is not None)
    if file_count > MAX_TASK_FILES:
        errors.append(
            TaskLimitError(
                "too_many_files", "", f"The task has {file_count:,} files. The limit is {MAX_TASK_FILES:,}."
            )
        )
    return errors


class LocalTaskFileStore(TaskFileStore):
    """Keeps the task directories in a local directory.

    The layout is ``<directory>/<scenario key>/<digest>/<task name>/``. The
    store writes a copy under ``<directory>/.staging`` first, and then renames
    it into place. The store never reads ``.staging``. An interrupted copy can
    stay there. An operator can delete it while no Reef server runs. Without
    a directory, the store uses a temporary directory and deletes it on
    ``close``. The store creates its directories on the first ``write``.
    """

    def __init__(self, directory: Path | None = None) -> None:
        self.temporary: tempfile.TemporaryDirectory[str] | None
        if directory is None:
            self.temporary = tempfile.TemporaryDirectory(prefix="reef-task-files-")
            self.directory = Path(self.temporary.name)
        else:
            self.temporary = None
            self.directory = Path(directory)

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(directory)

    def write(self, partition: str, source: Path) -> str:
        digest = files_digest(source)
        target = self.partition_directory(partition) / digest
        if target.exists():
            return digest
        staging = self.directory / ".staging" / uuid.uuid4().hex
        try:
            shutil.copytree(source, staging / source.name)
            sync_tree(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                staging.rename(target)
            except OSError:
                # Another write of the same files put its copy in place first.
                if not target.is_dir():
                    raise
            sync_directory(target.parent)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return digest

    def path(self, partition: str, digest: str) -> Path:
        target = self.partition_directory(partition) / digest
        entries = list(target.iterdir()) if target.is_dir() else []
        if len(entries) != 1:
            raise TaskStoreError(f"the task file store holds no files with digest {digest}")
        return entries[0]

    def contains(self, partition: str, digest: str, name: str) -> bool:
        if not isinstance(digest, str) or not FILES_DIGEST_PATTERN.fullmatch(digest):
            raise ValueError(f"{digest!r} is not a files digest")
        target = self.partition_directory(partition) / digest
        # ``write`` renames a complete copy into place, so a directory in place is complete.
        return target.is_dir() and [entry.name for entry in target.iterdir()] == [name] and (target / name).is_dir()

    def archive(self, partition: str) -> tuple[str, ...]:
        source = self.partition_directory(partition)
        if not source.exists():
            return ()
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        destination = self.directory / "archived" / f"{source.name}-{stamp}-{uuid.uuid4().hex}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        return (str(destination),)

    def close(self) -> None:
        if self.temporary is not None:
            self.temporary.cleanup()

    def partition_directory(self, partition: str) -> Path:
        """Return the directory that holds the task files of one partition: a scenario, or a data owner's."""
        if not isinstance(partition, str) or not partition:
            raise ValueError("partition must be a non-empty string")
        return self.directory / hashlib.sha256(partition.encode("utf-8")).hexdigest()


def sync_tree(root: Path) -> None:
    """Flush each file and directory under ``root``, the deepest entries first."""
    for path in sorted(root.rglob("*"), key=lambda entry: len(entry.parts), reverse=True):
        if path.is_dir():
            sync_directory(path)
        else:
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    sync_directory(root)


def sync_directory(path: Path) -> None:
    """Flush the entries of one directory."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "FilesDigest",
    "LocalTaskFileStore",
    "TaskDirectoryDigest",
    "TaskLimitError",
    "files_digest",
    "sync_directory",
    "sync_tree",
    "task_directory_digest",
    "task_file_order",
    "task_limit_errors",
]

"""Local task file storage, streaming directory digests, and task size limit checks.

Split out from ``reef.storage.data.tasks`` with zero back-references.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from reef.core.plugins import NoSettings
from reef.protocol.samples import FILES_DIGEST_PATTERN
from reef.storage.data.item_kinds import TASK_PARTITION_PREFIX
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


logger = logging.getLogger(__name__)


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
    ``max_file_bytes`` of the ``TaskLimitChecker``. ``too_many_entries`` names a directory with more than its
    ``max_directory_entries`` entries. ``too_many_files`` names the task directory, which holds more than its
    ``max_files`` files.

    Purpose: ``TaskLimitChecker`` and ``task_limit_errors`` make it. A client shows ``code`` and ``message`` for the
    task, or refuses the task with them.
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


@dataclass(slots=True)
class TaskEntry:
    """One path of a task: a file, a directory, or both when the entries of the task disagree.

    Values: ``is_file`` is whether the path was given itself and its last size is not ``None``. ``children`` maps a
    name to the entry of that name directly in this path.
    Purpose: ``TaskLimitChecker`` keeps the paths of a task as a tree of them, so a path of ``n`` parts takes ``n``
    entries at most.
    """

    is_file: bool = False
    children: dict[str, TaskEntry] = field(default_factory=dict)


class TaskLimitChecker:
    """The limits that a task breaks, from its entries given one at a time.

    Values: ``max_files``, ``max_directory_entries`` and ``max_file_bytes`` are the limits, each a positive int.
    ``root`` is the tree of the paths given so far and their parent directories, each once, and ``file_count`` is the
    count of its files. ``broken`` has a key ``(code, parts)`` for each limit that these entries break: ``code`` and
    the parts of ``path`` of its ``TaskLimitError``. The value is what the limit compares, and is larger than the
    limit: the bytes of the file, or the count of the entries or the files.

    Purpose: a client that reads the archive of a task gives each entry before it unpacks it, and refuses the task at
    the first error. One checker checks one task.

    Operations:

    * ``add(relative_path, size_bytes)`` gives the next entry, with the values that an entry of ``task_limit_errors``
      has. A path given again takes its new size and does not count again. It returns the errors of the limits that the
      entry breaks and that were not broken before, in the order of ``errors``. Raises ``ValueError``, and changes
      nothing, for a path or a size that ``task_limit_errors`` refuses.
    * ``errors()`` returns the errors of all broken limits, and changes nothing. It equals ``task_limit_errors`` of the
      entries given so far, under the limits of the checker.

    The checker keeps every distinct path, also after an error. A client limits this memory when it stops at the first
    error that ``add`` returns. The limits bound the files of a task but not its directories or the length of a path.
    So a client that reads an archive that it does not trust also limits the bytes that it reads.
    """

    def __init__(
        self,
        *,
        max_files: int = MAX_TASK_FILES,
        max_directory_entries: int = MAX_TASK_DIRECTORY_ENTRIES,
        max_file_bytes: int = MAX_TASK_FILE_BYTES,
    ) -> None:
        if any(
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
            for limit in (max_files, max_directory_entries, max_file_bytes)
        ):
            raise ValueError("a task limit is a positive integer")
        self.max_files = max_files
        self.max_directory_entries = max_directory_entries
        self.max_file_bytes = max_file_bytes
        self.root = TaskEntry()
        self.file_count = 0
        self.broken: dict[tuple[TaskLimitCode, tuple[str, ...]], int] = {}

    def add(self, relative_path: str, size_bytes: int | None) -> list[TaskLimitError]:
        parts = task_file_order(relative_path)
        if size_bytes is not None and (
            isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0
        ):
            raise ValueError(f"the size of {relative_path} is not None or a non-negative integer")
        exceeded: dict[tuple[TaskLimitCode, tuple[str, ...]], int] = {}
        entry = self.root
        for depth, name in enumerate(parts):
            child = entry.children.get(name)
            if child is None:
                child = entry.children[name] = TaskEntry()
                if len(entry.children) > self.max_directory_entries:
                    exceeded["too_many_entries", parts[:depth]] = len(entry.children)
            entry = child
        is_file = size_bytes is not None
        self.file_count += is_file - entry.is_file
        entry.is_file = is_file
        if size_bytes is not None and size_bytes > self.max_file_bytes:
            exceeded["file_too_large", parts] = size_bytes
        elif self.broken:
            # The new size of a path that came before can end an error of its earlier size.
            self.broken.pop(("file_too_large", parts), None)
        if self.file_count > self.max_files:
            exceeded["too_many_files", ()] = self.file_count
        elif self.broken:
            self.broken.pop(("too_many_files", ()), None)
        if not exceeded:
            return []
        errors = self.limit_errors({key: amount for key, amount in exceeded.items() if key not in self.broken})
        self.broken.update(exceeded)
        return errors

    def errors(self) -> list[TaskLimitError]:
        return self.limit_errors(self.broken)

    def limit_errors(self, broken: Mapping[tuple[TaskLimitCode, tuple[str, ...]], int]) -> list[TaskLimitError]:
        """Return the errors of ``broken``, which has the keys and values of the field ``broken``, in the order of
        ``task_limit_errors``."""
        errors = []
        for code, parts in sorted(broken, key=lambda key: (TASK_LIMIT_CODES.index(key[0]), key[1])):
            path, amount = "/".join(parts), broken[code, parts]
            if code == "file_too_large":
                message = f"{path} has {amount:,} bytes. The limit is {self.max_file_bytes:,} bytes."
            elif code == "too_many_entries":
                directory = path or "The task directory"
                message = f"{directory} has {amount:,} entries. The limit is {self.max_directory_entries:,}."
            else:
                message = f"The task has {amount:,} files. The limit is {self.max_files:,}."
            errors.append(TaskLimitError(code, path, message))
        return errors


def task_limit_errors(entries: Iterable[tuple[str, int | None]]) -> list[TaskLimitError]:
    """Return the limits that a task breaks, from the list of its entries.

    Each entry is ``(relative_path, size_bytes)``: the path of a file or a directory relative to the task
    directory, with ``/`` between its parts, and the size of a file or ``None`` for a directory. The parent
    directories of a path count as entries also when the list does not give them, and a path given twice counts
    once, with its last size. The errors come in the order of ``TASK_LIMIT_CODES``, and in ``task_file_order`` of
    their paths for one code: each file larger than ``MAX_TASK_FILE_BYTES``, each directory (``""`` for the task
    directory) with more than ``MAX_TASK_DIRECTORY_ENTRIES`` entries, and the task directory if it holds more than
    ``MAX_TASK_FILES`` files. An empty list means that the task is within the limits. Raises ``ValueError`` for a
    path that ``task_file_order`` refuses, or for a size that is not ``None`` or a non-negative integer.
    ``TaskLimitChecker`` takes the entries one at a time instead.
    """
    checker = TaskLimitChecker(
        max_files=MAX_TASK_FILES,
        max_directory_entries=MAX_TASK_DIRECTORY_ENTRIES,
        max_file_bytes=MAX_TASK_FILE_BYTES,
    )
    for relative_path, size_bytes in entries:
        checker.add(relative_path, size_bytes)
    return checker.errors()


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
            # The operator may point the root at a mounted volume through a symlink.
            # Resolve only that trusted path. Locks on digest directories still refuse links.
            self.directory = Path(directory).resolve()

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, directory: Path) -> Self:
        NoSettings.parse(config, plugin_class=cls)
        return cls(directory)

    @contextmanager
    def publication(self) -> Iterator[None]:
        self.directory.mkdir(parents=True, exist_ok=True)
        with directory_lock(self.directory):
            yield

    @contextmanager
    def hold(self, path: Path) -> Iterator[None]:
        with directory_lock(path.parent):
            if not path.is_dir():
                raise TaskStoreError(f"the task file store no longer holds {path}")
            yield

    def write(self, partition: str, source: Path) -> str:
        digest = files_digest(source)
        with self.publication():
            self.reused(partition, digest)
            return self.publish(partition, source, digest)

    def publish(self, partition: str, source: Path, digest: str) -> str:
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

    def reused(self, partition: str, digest: str) -> None:
        if not FILES_DIGEST_PATTERN.fullmatch(digest):
            raise ValueError(f"{digest!r} is not a files digest")
        root = self.partition_directory(partition)
        marker = root / ".partition"
        # Record even a digest already present before this feature or uploaded directly by a client.
        if self.recorded_partition(root) != partition:
            root.mkdir(parents=True, exist_ok=True)
            temporary = root / f".partition-{uuid.uuid4().hex}"
            try:
                with temporary.open("w", encoding="utf-8") as stream:
                    json.dump(partition, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(marker)
                sync_directory(root)
            finally:
                temporary.unlink(missing_ok=True)
        (root / ".unused" / digest).unlink(missing_ok=True)

    def recorded_partition(self, root: Path) -> str | None:
        """Unknown partitions stay out of the sweep until a publisher confirms their name."""
        marker = root / ".partition"
        try:
            if not stat.S_ISREG(marker.lstat().st_mode):
                return None
            name = json.loads(marker.read_text(encoding="utf-8"))
            if isinstance(name, str) and name and self.partition_directory(name) == root:
                return name
        except (OSError, ValueError, RecursionError):
            return None
        return None

    def partitions(self) -> tuple[str, ...]:
        """Only consider partitions whose recorded name matches the hashed directory."""
        names = []
        for root in self.directory.glob("*"):
            if not root.is_dir() or root.is_symlink() or not FILES_DIGEST_PATTERN.fullmatch(root.name):
                continue
            if (partition := self.recorded_partition(root)) is not None:
                names.append(partition)
        return tuple(names)

    def digests(self, *, before: float | None = None) -> tuple[tuple[str, str], ...]:
        found = []
        for partition in self.partitions():
            with suppress(FileNotFoundError):
                for entry in self.partition_directory(partition).iterdir():
                    if not FILES_DIGEST_PATTERN.fullmatch(entry.name):
                        continue
                    with suppress(FileNotFoundError):
                        info = entry.lstat()
                        if stat.S_ISDIR(info.st_mode) and (before is None or info.st_mtime < before):
                            found.append((partition, entry.name))
        return tuple(found)

    def delete(self, partition: str, digest: str) -> bool:
        """Retire a digest atomically so a partial removal never appears to be a reusable task."""
        if not isinstance(digest, str) or not FILES_DIGEST_PATTERN.fullmatch(digest):
            raise ValueError(f"{digest!r} is not a files digest")
        target = self.partition_directory(partition) / digest
        trash = self.directory / ".trash" / uuid.uuid4().hex
        trash.parent.mkdir(exist_ok=True)
        try:
            with directory_lock(target, exclusive=True, wait=False) as locked:
                if not locked:
                    return False
                target.rename(trash)
        except FileNotFoundError:
            return False
        except BlockingIOError:
            # A reader still holds this version. Start a new grace period after it releases the hold.
            (target.parent / ".unused" / digest).unlink(missing_ok=True)
            return False
        (target.parent / ".unused" / digest).unlink(missing_ok=True)
        remove_task_tree(trash)
        return True

    def reclaim_unused(
        self, referenced: Callable[[set[tuple[str, str]]], set[tuple[str, str]]], *, now: float, ttl: float
    ) -> int:
        if not self.directory.is_dir():
            return 0
        deleted = 0
        # A shared publisher lock spans both resolution and SQL commit. An exclusive sweep takes its
        # snapshot only after those commits, even across processes using the same task store.
        with directory_lock(self.directory, exclusive=True) as locked:
            if not locked:
                return 0
            for retired in (self.directory / ".trash").glob("*"):
                try:
                    remove_task_tree(retired)
                except OSError:
                    logger.warning("could not remove retired task directory %s", retired, exc_info=True)
            candidates = {
                (partition, digest)
                for partition, digest in self.digests()
                if partition.startswith(TASK_PARTITION_PREFIX)
            }
            if not candidates:
                return 0
            used = referenced(candidates)
            for partition, digest in candidates:
                marker = self.partition_directory(partition) / ".unused" / digest
                try:
                    if (partition, digest) in used:
                        marker.unlink(missing_ok=True)
                        continue
                    # Age starts at the first observation without a reference, never at file creation.
                    if not marker.exists():
                        marker.parent.mkdir(exist_ok=True)
                        marker.touch()
                        os.utime(marker, (now, now))
                    if marker.stat().st_mtime <= now - ttl:
                        deleted += self.delete(partition, digest)
                except FileNotFoundError:
                    continue
                except OSError:
                    logger.warning("could not reclaim task files %s", (partition, digest), exc_info=True)
        return deleted

    def close(self) -> None:
        if self.temporary is not None:
            self.temporary.cleanup()

    def partition_directory(self, partition: str) -> Path:
        """Return the directory that holds the task files of one partition: a scenario, or a data owner's."""
        if not isinstance(partition, str) or not partition:
            raise ValueError("partition must be a non-empty string")
        return self.directory / hashlib.sha256(partition.encode("utf-8")).hexdigest()


@contextmanager
def directory_lock(path: Path, *, exclusive: bool = False, wait: bool = True) -> Iterator[bool]:
    """Allow ordinary use without flock, but decline every removal on those systems."""
    try:
        import fcntl
    except ImportError:
        yield False
        return
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    while True:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(descriptor, mode if wait else mode | fcntl.LOCK_NB)
            # A sweep may have retired this inode between open and flock. If the same digest was
            # published again, acquire the replacement's lock before letting a reader use its path.
            if os.path.samestat(os.fstat(descriptor), path.lstat()):
                yield True
                return
        finally:
            os.close(descriptor)


def remove_task_tree(root: Path) -> None:
    """A task may contain read-only subdirectories. Only change permissions inside the retired copy."""
    for directory, _, _ in os.walk(root):
        os.chmod(directory, stat.S_IRWXU)
    shutil.rmtree(root)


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
    "TaskLimitChecker",
    "TaskLimitError",
    "files_digest",
    "sync_directory",
    "sync_tree",
    "task_directory_digest",
    "task_file_order",
    "task_limit_errors",
]

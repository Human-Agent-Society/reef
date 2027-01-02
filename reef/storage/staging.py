"""Directories for files that a rename publishes, which a later process removes when their writer was killed.

A writer fills a directory of ``staging_directory`` and renames what it holds into place, so that a reader finds all
files or none. The directory goes when the block ends. SIGKILL and a power loss skip that step, so each directory has
a lock file that its writer holds (``fcntl.flock``). The kernel releases the lock with the process, so a directory
whose lock is free has no writer, and ``sweep_staging`` removes it, whatever its age.

The locks reach every process of one host. On NFS, Linux also gives them to the other hosts. Another file system that
several hosts share must do the same, or the sweep of one host removes the directories that another host fills. Without
``flock``, as on Windows, a sweep removes nothing.
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

#: The directory, below the one that gets the published files, which holds the staging directories and their locks.
STAGING_DIRECTORY = ".staging"
LOCK_SUFFIX = ".lock"


def own_lock(descriptor: int, lock: Path, *, wait: bool) -> bool:
    """Take the lock of the open lock file ``lock``, and return whether this process has it and the file still has its
    name. A sweep can remove a file between its creation and its lock. ``wait`` is whether to wait for another
    holder."""
    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        return os.path.samestat(lock.stat(), os.fstat(descriptor))
    except (BlockingIOError, FileNotFoundError):
        return False


@contextmanager
def staging_directory(parent: Path) -> Iterator[Path]:
    """A new empty directory on the file system of the existing directory ``parent``, removed when the block ends.

    It first removes those of killed writers, so they do not take the disk space that this one needs."""
    sweep_staging(parent)
    root = parent / STAGING_DIRECTORY
    root.mkdir(exist_ok=True)
    while True:
        directory = root / uuid.uuid4().hex
        lock = directory.with_suffix(LOCK_SUFFIX)
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            if os.name != "nt" and not own_lock(descriptor, lock, wait=True):
                continue
            directory.mkdir()
            try:
                yield directory
            finally:
                shutil.rmtree(directory, ignore_errors=True)
                # What a failed removal leaves goes in a later sweep, which finds it by its lock file.
                if not directory.exists():
                    lock.unlink(missing_ok=True)
            return
        finally:
            os.close(descriptor)


def sweep_staging(parent: Path) -> None:
    """Remove the staging directories below ``parent`` whose writers ended without doing so. One that cannot be
    removed stays for the next sweep."""
    if os.name == "nt":
        return
    for lock in (parent / STAGING_DIRECTORY).glob(f"*{LOCK_SUFFIX}"):
        with suppress(OSError):
            descriptor = os.open(lock, os.O_RDWR)
            try:
                if own_lock(descriptor, lock, wait=False):
                    with suppress(FileNotFoundError):
                        shutil.rmtree(lock.with_suffix(""))
                    lock.unlink()
            finally:
                os.close(descriptor)


__all__ = ["staging_directory", "sweep_staging"]

"""Local Git checkouts retained by active users and by recency."""

from __future__ import annotations

import os
import shutil
import weakref
from contextlib import suppress
from pathlib import Path
from typing import Self

from reef.artifact.git_client import COMMIT_SHA
from reef.artifact.git_lfs_workspace import KEPT_UPLOADS


class CheckoutPin:
    """Release one process's shared lock when the last path to a checkout leaves use."""

    def __init__(self, descriptor: int, marker: Path) -> None:
        weakref.finalize(self, self.release, descriptor, marker)

    @staticmethod
    def release(descriptor: int, marker: Path) -> None:
        os.close(descriptor)
        # A service may receive no more traffic after forgetting its last scenario.
        with suppress(OSError):
            if marker.stat().st_size:
                retire_checkout(marker)


class CheckoutPath(Path):
    """A component or adapter subdirectory keeps the same checkout live as its root."""

    pin: CheckoutPin | None = None

    def with_segments(self, *pathsegments: str | os.PathLike[str]) -> Self:
        child = super().with_segments(*pathsegments)
        child.pin = self.pin
        return child


def lock_marker(marker: Path) -> int:
    """Pin the current marker inode, retrying if a concurrent eviction detached it before flock."""
    import fcntl

    while True:
        descriptor = os.open(marker, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
            if os.path.samestat(marker.stat(), os.fstat(descriptor)):
                return descriptor
        except FileNotFoundError:
            pass
        except OSError:
            os.close(descriptor)
            raise
        os.close(descriptor)


def forget_checkout(entry: Path) -> None:
    """Mark a deleted scenario's checkout for removal as soon as the last reader lets go."""
    if os.name == "nt":
        shutil.rmtree(entry, ignore_errors=True)
        return
    import fcntl

    marker = entry.parent / ".checkouts" / entry.name
    marker.parent.mkdir(exist_ok=True)
    descriptor = lock_marker(marker)
    try:
        os.ftruncate(descriptor, 1)
        # A child between fork and exec can keep this shared lock alive past close,
        # blocking our own nonblocking retirement even when there are no readers.
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)
    retire_checkout(marker)


def retire_checkout(marker: Path, seen: int | None = None) -> None:
    """Under the exclusive lock, retire a cold checkout or finish an outstanding removal.

    Nonempty markers request removal regardless of recency. Leave the marker until its
    retired tree is gone so another process can resume after interruption at any point.
    """
    import fcntl

    with suppress(OSError), marker.open("r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = os.fstat(lock.fileno())
        if not os.path.samestat(marker.stat(), current):
            return
        if not current.st_size:
            if current.st_mtime_ns != seen:
                return
            lock.truncate(1)
        entry = marker.parent.parent / marker.name
        retired = marker.parent / ".retired" / marker.name
        if retired.is_dir():
            shutil.rmtree(retired)
        if entry.is_dir():
            retired.parent.mkdir(exist_ok=True)
            entry.rename(retired)
            shutil.rmtree(retired)
        marker.unlink()


def trim_checkouts(markers: Path) -> None:
    """Only snapshot checkouts register here. Content and work trees have separate owners."""
    entries = []
    for marker in markers.iterdir():
        if not COMMIT_SHA.fullmatch(marker.name.partition(".")[0]):
            continue
        try:
            status = marker.stat()
        except FileNotFoundError:
            continue
        if status.st_size:
            retire_checkout(marker)
        else:
            entries.append((status.st_mtime_ns, marker))
    for seen, marker in sorted(entries, reverse=True)[KEPT_UPLOADS:]:
        retire_checkout(marker, seen)


def pin_checkout(destination: Path) -> Path | None:
    """Pin a completed snapshot, or return None if eviction won the race with its checkout.

    Windows has no flock. Leave its checkouts in place. Other processes with the same cache
    take a shared lock on exactly the same marker, independent of scenario or clone.
    """
    if os.name == "nt":
        return destination
    markers = destination.parent / ".checkouts"
    markers.mkdir(exist_ok=True)
    marker = markers / destination.name
    descriptor = lock_marker(marker)
    result = CheckoutPath(destination)
    result.pin = CheckoutPin(descriptor, marker)
    if not destination.is_dir():
        return None
    os.utime(descriptor)
    trim_checkouts(markers)
    return result

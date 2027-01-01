"""Local Git checkouts retained by active users and by recency."""

from __future__ import annotations

import os
import tempfile
import weakref
from pathlib import Path
from typing import Self

from reef.artifact.git_lfs_workspace import COMMIT_SHA, KEPT_UPLOADS


class CheckoutPin:
    """Release one process's shared lock when the last path to a checkout leaves use."""

    def __init__(self, descriptor: int) -> None:
        weakref.finalize(self, os.close, descriptor)


class CheckoutPath(Path):
    """A component or adapter subdirectory keeps the same checkout live as its root."""

    pin: CheckoutPin | None = None

    def with_segments(self, *pathsegments: str | os.PathLike[str]) -> Self:
        child = super().with_segments(*pathsegments)
        child.pin = self.pin
        return child


def trim_checkouts(markers: Path) -> None:
    """Only snapshot checkouts register here. Content and work trees have separate owners."""
    import fcntl

    entries = []
    for marker in markers.iterdir():
        if not COMMIT_SHA.fullmatch(marker.name.partition(".")[0]):
            continue
        try:
            entries.append((marker.stat().st_mtime_ns, marker))
        except FileNotFoundError:
            continue
    for seen, marker in sorted(entries, reverse=True)[KEPT_UPLOADS:]:
        try:
            with marker.open("r+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # The reader may have just renewed or replaced the entry we listed.
                if (
                    not os.path.samestat(marker.stat(), os.fstat(lock.fileno()))
                    or os.fstat(lock.fileno()).st_mtime_ns != seen
                ):
                    continue
                entry = markers.parent / marker.name
                if entry.is_dir():
                    # Readers never find a partially removed checkout at its public path.
                    with tempfile.TemporaryDirectory(dir=markers) as temporary:
                        retired = Path(temporary) / "retired"
                        entry.rename(retired)
                marker.unlink()
        except OSError:
            # A live checkout or a transient filesystem error can be tried on a later pass.
            continue


def pin_checkout(destination: Path) -> Path | None:
    """Pin a completed snapshot, or return None if eviction won the race with its checkout.

    Windows has no flock. Leave its checkouts in place. Other processes with the same cache
    take a shared lock on exactly the same marker, independent of scenario or clone.
    """
    if os.name == "nt":
        return destination
    import fcntl

    markers = destination.parent / ".checkouts"
    markers.mkdir(exist_ok=True)
    marker = markers / destination.name
    while True:
        descriptor = os.open(marker, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH)
            if os.path.samestat(marker.stat(), os.fstat(descriptor)):
                break
        except FileNotFoundError:
            pass
        except OSError:
            os.close(descriptor)
            raise
        os.close(descriptor)
    result = CheckoutPath(destination)
    result.pin = CheckoutPin(descriptor)
    if not destination.is_dir():
        return None
    os.utime(descriptor)
    trim_checkouts(markers)
    return result

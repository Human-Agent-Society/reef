"""Proof that the holder of the control lease ended, for control instances that share a SQLite file (``HolderLock``).

A lease alone tells a crashed holder from a slow one only by its end, up to 30 seconds later. On one machine the kernel
knows at once: it drops a file lock when the process that holds it ends, however it ends. So the holder keeps a lock on a
file beside the store, and the file has its name. An instance that gets the lock, and reads the name that the lease row
has, knows that the holder ended.

The name is needed, because an instance can take an expired lease while another one only looks at the lock: it then holds
the lease without the lock. And an instance writes its name only after it has the lease: written before, the name can
certify the end of an instance that took the lease without the lock and still runs.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class HolderLock:
    """The lock file ``path``, as one control instance uses it.

    ``descriptor`` is the open file while this instance has the lock, and None otherwise. ``name`` is the holder that
    this instance wrote to the file since it took the lock, or None. A file system without locks
    gives no lock: control then waits for the end of the lease, as it does on other stores.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.descriptor: int | None = None
        self.name: str | None = None

    def take(self) -> str | None:
        """Take the lock if no running process has it, and return the name that the file has, which is empty at first.
        Return None without the lock."""
        if os.name != "posix":
            return None
        import fcntl

        try:
            descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            logger.warning("could not open the lock of the control lease, so a crash costs the whole lease: %s", exc)
            return None
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            name = os.read(descriptor, 4096).decode("utf-8", "replace")
        except BlockingIOError:
            os.close(descriptor)
            return None
        except OSError as exc:
            os.close(descriptor)
            logger.warning("could not lock the control lease's file, so a crash costs the whole lease: %s", exc)
            return None
        self.descriptor = descriptor
        return name

    def write_name(self, instance_id: str) -> None:
        """Name ``instance_id``, which holds the lease, in the file. Without the lock, do nothing."""
        if self.descriptor is None:
            return
        try:
            # A crash between the two calls leaves an empty name, which certifies nothing.
            os.ftruncate(self.descriptor, 0)
            os.pwrite(self.descriptor, instance_id.encode("utf-8"), 0)
            self.name = instance_id
        except OSError as exc:
            logger.warning("could not name the holder of the control lease, so a crash costs the whole lease: %s", exc)
            self.release()

    def release(self) -> None:
        """Give the lock back; safe to call repeatedly. The file keeps its name, as when the process ends."""
        descriptor, self.descriptor, self.name = self.descriptor, None, None
        if descriptor is not None:
            os.close(descriptor)

    def forget(self, instance_id: str) -> None:
        """Take the name ``instance_id`` out of the file and give the lock back, for a holder that goes on running: it
        can still extend its lease. Do nothing when this instance did not write that name."""
        descriptor = self.descriptor
        if descriptor is None or self.name != instance_id:
            return
        try:
            os.ftruncate(descriptor, 0)
        except OSError as exc:
            # The name would certify the end of a holder that runs, so the lock stays until the process ends.
            logger.warning("could not clear the name of the control lease's holder: %s", exc)
            return
        self.release()


__all__ = ["HolderLock"]

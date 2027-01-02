"""Locks by key, which exist only while a thread holds or awaits them."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class RefCountedLock:
    """A mutex paired with the count of callers holding or waiting for it.

    Values: ``lock`` serializes the work of one key; ``waiters`` is a positive integer while ``KeyedLocks`` holds the
    entry. Purpose: ``KeyedLocks`` forgets a key whose last caller left.
    """

    lock: Lock = field(default_factory=Lock)
    waiters: int = 0


class KeyedLocks:
    """One mutex for each key, among the threads of this process.

    Purpose: a module holds one for work that must run one at a time for each key, such as the checkouts of one
    directory. The locks are not reentrant.
    """

    def __init__(self) -> None:
        self.entries: dict[Hashable, RefCountedLock] = {}
        self.entries_lock = Lock()

    @contextmanager
    def hold(self, key: Hashable) -> Iterator[None]:
        """Hold the lock of ``key`` until the block ends."""
        with self.entries_lock:
            entry = self.entries.setdefault(key, RefCountedLock())
            entry.waiters += 1
        try:
            with entry.lock:
                yield
        finally:
            with self.entries_lock:
                entry.waiters -= 1
                if entry.waiters == 0:
                    self.entries.pop(key)


__all__ = ["KeyedLocks"]

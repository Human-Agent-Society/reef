"""Who holds the connections of a pool: the report that a store logs when its pool has no free connection."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

#: The fewest seconds between two reports of one pool. A pool with no free connection fails many callers at once.
REPORT_SECONDS = 60.0
#: The innermost frames of each holder's stack in a report.
REPORT_FRAMES = 12


class PoolHolders:
    """The threads that hold a connection of one pool, and since when.

    Purpose: a store wraps each use of a pooled connection in ``holding``, and calls ``report`` when the pool gave
    no connection in its timeout. The caller that timed out is a victim: its own stack does not show which threads
    keep the connections, nor what they wait for. The report shows each holder's thread, its seconds, and its stack
    at the time of the report, at most once in ``REPORT_SECONDS``.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.lock = threading.Lock()
        self.held: dict[object, tuple[int, float]] = {}
        self.reported_at = float("-inf")

    @contextmanager
    def holding(self) -> Iterator[None]:
        """Count the calling thread as a holder of a connection for the block."""
        token = object()
        with self.lock:
            self.held[token] = (threading.get_ident(), time.monotonic())
        try:
            yield
        finally:
            with self.lock:
                self.held.pop(token)

    def report(self) -> bool:
        """Log the holders, longest first. Return whether a report was due."""
        now = time.monotonic()
        with self.lock:
            if now - self.reported_at < REPORT_SECONDS:
                return False
            self.reported_at = now
            held = sorted(self.held.values(), key=lambda entry: entry[1])
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        frames = sys._current_frames()
        lines = [f"the pool of {self.name} gave no connection; {len(held)} are held:"]
        for ident, since in held:
            lines.append(f"- thread {names.get(ident, ident)}, for {now - since:.0f} s:")
            frame = frames.get(ident)
            stack = traceback.format_stack(frame)[-REPORT_FRAMES:] if frame is not None else ["  (the thread ended)\n"]
            lines.extend(f"  {line.rstrip()}" for entry in stack for line in entry.splitlines())
        logger.error("\n".join(lines))
        return True

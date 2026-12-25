"""How a waiting claim of the Data Service learns that its queue got an item (``QueueArrivals``)."""

from __future__ import annotations

import asyncio
import threading

from reef.storage.coordination.work_queue import WorkQueue

#: How long the relay thread waits for an announcement before it looks whether it was stopped.
RELAY_CHECK_SECONDS = 1.0


class QueueArrivals:
    """The announcements of a work queue, for the coroutines of one event loop.

    Values: ``queue`` announces each change that can give a queue an item (``WorkQueue.announce``), on the thread
    that stored it. ``loop`` is the event loop of the first ``wait``, and ``thread`` relays the announcements to it;
    both are None before that. ``changed`` is the event that the next announcement sets; each announcement replaces
    it. ``stopped`` is set by ``close``.

    Purpose: the claim route of the Data Service waits here between two looks that found no item, so that a claim
    that waits takes an item when its change is stored, and not at its next look. One thread serves every waiting
    claim: a thread for each claim would take the threads that the looks themselves need.
    """

    def __init__(self, queue: WorkQueue) -> None:
        self.queue = queue
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.changed = asyncio.Event()
        self.stopped = threading.Event()

    def seen(self, name: str) -> int:
        """The number that ``wait`` takes: read it before the look, so that an item that comes during the look ends
        the wait at once."""
        return self.queue.announcements(name)

    async def wait(self, name: str, seen: int, seconds: float) -> None:
        """Wait until the queue ``name`` was announced after ``seen`` was read, at most ``seconds``."""
        loop = asyncio.get_running_loop()
        if self.thread is None:
            self.loop = loop
            self.thread = threading.Thread(target=self.relay, name="reef-queue-arrivals", daemon=True)
            self.thread.start()
        deadline = loop.time() + seconds
        while self.queue.announcements(name) == seen:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            try:
                await asyncio.wait_for(self.changed.wait(), remaining)
            except TimeoutError:
                return

    def relay(self) -> None:
        """Tell the loop of each announcement, until ``close``."""
        seen = 0
        while not self.stopped.is_set():
            announced = self.queue.wait_for_announcement(seen, RELAY_CHECK_SECONDS)
            if announced == seen or self.loop is None:
                continue
            seen = announced
            try:
                self.loop.call_soon_threadsafe(self.wake)
            except RuntimeError:
                # The loop closed: no claim waits any more.
                return

    def wake(self) -> None:
        """End every wait that looks at ``changed`` now. It runs on the loop."""
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()

    def close(self) -> None:
        """Stop the relay thread. It ends within ``RELAY_CHECK_SECONDS``; a waiting claim then waits its whole time."""
        self.stopped.set()


__all__ = ["RELAY_CHECK_SECONDS", "QueueArrivals"]

"""Waiting on the event loop for control to end work items.

Control ends an item that a request asked for, such as a ``data_sync``. In a split deployment control can need the
threads of the same process for that, because its REST queue runs on them. So a request must hold no thread while it
waits.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field

from reef.core.work.queue import WorkItem
from reef.storage.coordination.work_queue import WorkQueue

#: The wait between two reads of the items.
POLL_SECONDS = 0.05


@dataclass(eq=False)
class Waiter:
    """One call of ``ItemEnds.wait``.

    Values: ``pending`` is the IDs of the items that have not ended, and ``ended`` the items that have, by ID, with
    None for one that is gone. ``done`` has its result when ``pending`` is empty.
    Purpose: ``ItemEnds`` makes one for each call, and its reader fills it.
    """

    pending: set[str]
    done: asyncio.Future[None]
    ended: dict[str, WorkItem | None] = field(default_factory=dict)


class ItemEnds:
    """Waits for items of one queue to end: to become final, or to go.

    Values: ``queue`` and ``queue_name`` name the queue. ``waiters`` has the calls in progress. ``reader`` is the task
    that reads their items, or None while nobody waits. All calls share its reads, so any number of them takes at most
    one thread, for the time of one query.

    Purpose: an app makes one for each queue that its routes wait on, and uses it on its event loop only.
    """

    def __init__(self, queue: WorkQueue, queue_name: str) -> None:
        self.queue = queue
        self.queue_name = queue_name
        self.waiters: list[Waiter] = []
        self.reader: asyncio.Task[None] | None = None

    async def wait(self, item_ids: Iterable[str], seconds: float) -> dict[str, WorkItem | None]:
        """Wait at most ``seconds`` for all of ``item_ids`` to end. Return those that ended, by ID, without their
        payload, and with None for an item that is gone. Raise the error of a read."""
        waiter = Waiter(set(item_ids), asyncio.get_running_loop().create_future())
        if not waiter.pending:
            return {}
        self.waiters.append(waiter)
        reader = self.reader
        if reader is None:
            reader = self.reader = asyncio.create_task(self.read_while_waited())
        try:
            # The reader goes on while this call waits, so it ends first only when a read failed.
            await asyncio.wait({waiter.done, reader}, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self.waiters.remove(waiter)
        if reader.done() and not waiter.done.done():
            reader.result()
        return waiter.ended

    async def ended_now(self, item_ids: Iterable[str]) -> dict[str, WorkItem | None]:
        """Those of ``item_ids`` that have ended, as ``wait`` returns them, from one read."""
        wanted = sorted(set(item_ids))
        if not wanted:
            return {}
        found = {
            item.id: item
            for item in await asyncio.to_thread(self.queue.read_items, self.queue_name, wanted, payload=False)
        }
        return {item_id: found.get(item_id) for item_id in wanted if item_id not in found or found[item_id].final}

    async def read_while_waited(self) -> None:
        """Read the pending items of all waiters together until nobody waits."""
        try:
            while self.waiters:
                waiters = list(self.waiters)
                ended = await self.ended_now(item_id for waiter in waiters for item_id in waiter.pending)
                for waiter in waiters:
                    waiter.ended.update((item_id, ended[item_id]) for item_id in waiter.pending & ended.keys())
                    waiter.pending -= ended.keys()
                    if not waiter.pending and not waiter.done.done():
                        waiter.done.set_result(None)
                await asyncio.sleep(POLL_SECONDS)
        finally:
            # No await comes between the last look at ``waiters`` and this line, so a new waiter starts a new reader.
            self.reader = None


__all__ = ["ItemEnds"]

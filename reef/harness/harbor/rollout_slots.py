"""Bound Harbor trial and environment build tasks by the caller's shared semaphore."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Collection


async def stop_tasks(tasks: Collection[asyncio.Task[None]]) -> None:
    """Cancel each unfinished trial or build once. A new cancellation of the caller
    propagates after the trials have finished stopping their sandboxes."""
    if not tasks:
        return
    for task in tasks:
        if not task.cancelling():
            task.cancel()
    cleanup = asyncio.gather(*tasks, return_exceptions=True)
    try:
        await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        await cleanup
        raise


class RolloutSlots:
    """The admission and cancellation state of one batch using a caller's semaphore."""

    def __init__(self, slots: asyncio.Semaphore) -> None:
        self.slots = slots
        self.owner = asyncio.current_task()
        self.prior_cancellations = self.owner.cancelling() if self.owner is not None else 0
        self.failed = False

    def stopping(self) -> bool:
        # A slot or build may wake a waiter just before cancellation reaches the scheduler.
        return self.failed or (self.owner is not None and self.owner.cancelling() > self.prior_cancellations)

    async def run[Job](self, ready: deque[Job], run: Callable[[Job], Awaitable[None]]) -> None:
        """Run ready work in order, including work unlocked by a build.

        One task at most waits for a slot, even when the caller shares or resizes the semaphore.
        A job can add to the queue or close admission by clearing it. Each runs in its own task
        so its context is isolated from later trials.
        """
        active: set[asyncio.Task[None]] = set()
        # A slot acquisition lets the scheduler request another slot. A completed task
        # returns its exception to the caller, including cancellation of the trial itself.
        changes: asyncio.Queue[asyncio.Task[None] | None] = asyncio.Queue()

        async def take_one() -> None:
            async with self.slots:
                if self.stopping():
                    return
                changes.put_nowait(None)
                try:
                    await run(ready.popleft())
                except BaseException:
                    # Close admission before releasing this slot, even if the next waiter
                    # wakes before the scheduler receives the error.
                    self.failed = True
                    raise

        waiting = False
        try:
            while active or ready:
                if ready and not waiting and not self.failed:
                    task = asyncio.create_task(take_one())
                    active.add(task)
                    # An eager task factory can finish a trial synchronously. Retire it now
                    # or its deferred callback can keep the entire batch alive.
                    if task.done():
                        changes.put_nowait(task)
                    else:
                        task.add_done_callback(changes.put_nowait)
                    waiting = True
                ended = await changes.get()
                if ended is None:
                    waiting = False
                else:
                    active.remove(ended)
                    ended.result()
        finally:
            await stop_tasks(active)

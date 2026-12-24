"""Cancelling a task again while it still finishes its work."""

from __future__ import annotations

import asyncio


async def cancel_twice[T](task: asyncio.Task[T]) -> None:
    """Cancel ``task`` two times, and check after each cancel that it still waits for its work."""
    for _ in range(2):
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done(), "the task left its work behind"

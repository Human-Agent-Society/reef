"""Finishing work that a cancelled coroutine started and must not leave behind."""

from __future__ import annotations

import asyncio


async def wait_ended[T](work: asyncio.Future[T]) -> None:
    """Return when ``work`` has ended, also when the caller is cancelled again meanwhile.

    ``work`` is a task or a future of the running loop. It is never cancelled here, and its result or error stays in
    it for the caller to read. A coroutine calls this while it handles a ``CancelledError``, for work that holds
    something until it ends, such as a thread, a process or a remote sandbox. A cancel during the wait only repeats
    the first one, so the caller must raise its ``CancelledError`` again after this call.
    """
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError:
            continue


__all__ = ["wait_ended"]

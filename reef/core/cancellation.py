"""Awaiting work when the caller can be cancelled meanwhile.

``asyncio.shield`` alone is not enough: a cancelled caller goes on while the work still runs, and a coroutine that only
``shield`` holds can be collected before it ends. Suppressing ``CancelledError`` around a cancelled task also swallows
the cancel of the caller. Reef's source uses these functions in place of both, and
``.github/scripts/check_antipatterns.py`` refuses the two patterns elsewhere.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)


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


async def run_to_end[T](work: Awaitable[T], *, on_cancel: Callable[[], object] | None = None) -> T:
    """Return the result of ``work``, or raise its error. A cancelled caller leaves only after ``work`` has ended.

    Use it for work that holds something until it ends, such as a thread or a cleanup. ``on_cancel`` runs once, before
    the wait, when the caller is cancelled: it can ask ``work`` to end early. After the wait the ``CancelledError`` is
    raised, and an error of ``work`` is logged. Pass a task to read its result after the ``CancelledError``.
    """
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not ended_cancelled(task):
            try:
                if on_cancel is not None:
                    on_cancel()
            finally:
                await wait_ended(task)
                log_lost_error(task)
        raise


async def await_shared[T](task: asyncio.Future[T]) -> T:
    """Return the result of ``task``, or raise its error. A cancelled caller leaves at once, and ``task`` goes on.

    Use it for work that other callers wait for or that its owner tracks. ``task`` is no coroutine, because someone
    must keep a reference to it: the event loop does not.
    """
    return await asyncio.shield(task)


async def cancel_and_wait[T](task: asyncio.Future[T]) -> None:
    """Cancel ``task`` and return when it has ended. Raise the error of a task that failed.

    A cancel of the caller during the wait does not reach ``task`` a second time, which would interrupt its cleanup.
    It is raised after ``task`` has ended, and an error of ``task`` is then logged.
    """
    task.cancel()
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError:
        await wait_ended(task)
        log_lost_error(task)
        raise
    if not ended_cancelled(task):
        task.result()


def ended_cancelled[T](task: asyncio.Future[T]) -> bool:
    """Whether ``task`` ended by a cancel. A future of a thread can hold the ``CancelledError`` as its error."""
    return task.done() and (task.cancelled() or isinstance(task.exception(), asyncio.CancelledError))


def log_lost_error[T](task: asyncio.Future[T]) -> None:
    """Log the error of the ended ``task``, whose caller was cancelled and raises its ``CancelledError`` instead."""
    if not ended_cancelled(task) and (error := task.exception()) is not None:
        logger.error("Work failed after its caller was cancelled", exc_info=error)


__all__ = ["await_shared", "cancel_and_wait", "run_to_end", "wait_ended"]

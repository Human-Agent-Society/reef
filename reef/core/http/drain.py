"""The end of the requests that run when a service stops (``finish_requests_on_stop``)."""

from __future__ import annotations

import asyncio
import logging

from aiohttp import web
from aiohttp.typedefs import Handler

logger = logging.getLogger(__name__)

#: How long the requests of a stopping service run on. ``reef serve`` kills a process 30 seconds after the stop signal,
#: as Kubernetes does by default, so the other 10 seconds store the records of the cut calls and close the service.
FINISH_REQUESTS_SECONDS = 20.0


def finish_requests_on_stop(app: web.Application, *, seconds: float = FINISH_REQUESTS_SECONDS) -> None:
    """Let the requests that run when ``app`` stops run on for ``seconds``, then cancel the rest and wait until each
    has ended, so that ``app`` closes its stores after the last request wrote to them.

    aiohttp alone waits for a request twice its ``shutdown_timeout`` (60 seconds), then cancels it and closes the app
    without a wait. Call it after every other ``on_shutdown`` hook is added: the hooks run one after the other, and
    this one waits."""
    running: set[asyncio.Task[object]] = set()

    @web.middleware
    async def track_request(request: web.Request, handler: Handler) -> web.StreamResponse:
        task = asyncio.current_task()
        if task is not None and task not in running:
            running.add(task)
            task.add_done_callback(running.discard)
        return await handler(request)

    async def finish_requests(app: web.Application) -> None:
        if running:
            await asyncio.wait(set(running), timeout=seconds)
        cut = set(running)
        for task in cut:
            task.cancel()
        if cut:
            logger.warning("cut %d requests that still ran %g seconds after the stop signal", len(cut), seconds)
            await asyncio.wait(cut)

    app.middlewares.insert(0, track_request)
    app.on_shutdown.append(finish_requests)


__all__ = ["FINISH_REQUESTS_SECONDS", "finish_requests_on_stop"]

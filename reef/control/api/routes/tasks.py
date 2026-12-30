from __future__ import annotations

import asyncio

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.tasks import list_imported_tasks
from reef.core.http.web import add_public_route


def register_task_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The listing of the imported tasks that a scenario uses."""
    dispatcher = request_handling.dispatcher

    async def tasks(request: web.Request) -> web.Response:
        listing = await asyncio.to_thread(list_imported_tasks, dispatcher, request.match_info["scenario"])
        return web.json_response(listing)

    add_public_route(app, "tasks.get_tasks", tasks)


__all__ = ["register_task_routes"]

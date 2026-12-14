from __future__ import annotations

import asyncio

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.tasks import (
    list_imported_tasks,
    read_task_store,
    read_task_store_documents,
    read_trainer_records,
)


def register_task_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    """The reads of a scenario's tasks: the imported tasks, and each named task store, such as the store of a
    generated-task trainer, with its generations, published tasks and documents; and the reads of records by ID that
    the stage of such a trainer makes through the data service."""
    dispatcher = request_handling.dispatcher

    async def tasks(request: web.Request) -> web.Response:
        listing = await asyncio.to_thread(list_imported_tasks, dispatcher, request.match_info["scenario"])
        return web.json_response(listing)

    async def task_store(request: web.Request) -> web.Response:
        found = await asyncio.to_thread(
            read_task_store, dispatcher, request.match_info["scenario"], request.query.get("name", "")
        )
        return web.json_response(found)

    async def documents(request: web.Request, *, state: bool) -> web.Response:
        found = await asyncio.to_thread(
            read_task_store_documents,
            dispatcher,
            request.match_info["scenario"],
            request.query.get("name", ""),
            state=state,
            prefix=request.query.get("prefix", ""),
        )
        return web.json_response(found)

    async def store_documents(request: web.Request) -> web.Response:
        return await documents(request, state=False)

    async def state_documents(request: web.Request) -> web.Response:
        return await documents(request, state=True)

    async def record_reads(request: web.Request) -> web.Response:
        found = await asyncio.to_thread(
            read_trainer_records, dispatcher, request.match_info["scenario"], request.query.getall("record_id", [])
        )
        return web.json_response(found)

    app.router.add_get("/reef/scenarios/{scenario}/tasks", tasks)
    app.router.add_get("/reef/scenarios/{scenario}/record-reads", record_reads)
    app.router.add_get("/reef/scenarios/{scenario}/task-store", task_store)
    app.router.add_get("/reef/scenarios/{scenario}/task-store/documents", store_documents)
    app.router.add_get("/reef/scenarios/{scenario}/task-store/state-documents", state_documents)


__all__ = ["register_task_routes"]

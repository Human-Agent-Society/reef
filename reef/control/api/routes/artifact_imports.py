from __future__ import annotations

import asyncio

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.control.operations.artifact_imports import ArtifactImports
from reef.core.http.payload import read_object
from reef.core.http.web import add_public_route
from reef.protocol.http.scenarios import artifact_import


def register_artifact_import_routes(
    app: web.Application, *, request_handling: RequestHandling, imports: ArtifactImports
) -> None:
    async def import_artifact(request: web.Request) -> web.Response:
        payload = await read_object(request)
        try:
            key, value = artifact_import(payload)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        scenario, component = request.match_info["scenario"], request.query.get("component")
        if key == "source":
            receipt = await asyncio.to_thread(
                imports.import_source, request_handling.dispatcher, scenario, component, value
            )
        else:
            receipt = await asyncio.to_thread(
                imports.import_item, request_handling.dispatcher, scenario, component, value
            )
        return web.json_response(receipt, status=201)

    add_public_route(app, "artifact_imports.post_import_artifact", import_artifact)


__all__ = ["register_artifact_import_routes"]

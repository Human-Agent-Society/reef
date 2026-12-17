from __future__ import annotations

import asyncio
from urllib.parse import quote

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.core.http.auth import page_query
from reef.core.http.payload import read_object
from reef.core.http.web import add_public_route
from reef.protocol.http.public import ROUTES
from reef.protocol.http.records import MAX_RECORD_IMPORT_BYTES, record_receipt, request_identifier
from reef.protocol.records import RequestType


def register_record_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    async def import_record(request: web.Request) -> web.Response:
        body = await read_object(request.clone(client_max_size=MAX_RECORD_IMPORT_BYTES))
        item = await asyncio.to_thread(request_handling.import_record, request.headers, body)
        return web.json_response(record_receipt(item))

    async def import_records(request: web.Request) -> web.Response:
        body = await read_object(request.clone(client_max_size=MAX_RECORD_IMPORT_BYTES))
        items = await asyncio.to_thread(request_handling.import_records, request.headers, body)
        return web.json_response({"records": [record_receipt(item) for item in items]})

    def accept_typed(request_type: RequestType):
        async def accept(request: web.Request) -> web.Response:
            payload = await read_object(request)
            agent_record_id = request_identifier(payload)
            item = await request_handling.persist(
                asyncio.to_thread(
                    request_handling.accept,
                    request.headers,
                    payload,
                    request_type=request_type,
                    agent_record_id=agent_record_id,
                )
            )
            return web.json_response(record_receipt(item))

        return accept

    async def accept_request(request: web.Request) -> web.Response:
        """Queue a training request (``RequestHandling.accept_request``); it is not a record."""
        payload = await read_object(request)
        request_id = request_identifier(payload, training=True)
        scenario, accepted_id = await asyncio.to_thread(
            request_handling.accept_request, request.headers, payload, request_id=request_id
        )
        # A training request has a page; its link carries a page key in place of the token.
        path = ROUTES["system.get_request_page"].path.format(record_id=quote(accepted_id, safe=""))
        page = f"{path}?{page_query(request, scenario)}"
        return web.json_response(
            {"agent_record_id": accepted_id, "scenario": scenario, "request_type": "train", "page_path": page}
        )

    add_public_route(app, "records.post_import_record", import_record)
    add_public_route(app, "records.post_import_records", import_records)
    add_public_route(app, "records.post_report", accept_typed(RequestType.REPORT))
    add_public_route(app, "records.post_train", accept_request)


__all__ = ["register_record_routes"]

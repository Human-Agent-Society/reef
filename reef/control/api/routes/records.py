from __future__ import annotations

import asyncio
from urllib.parse import quote

from aiohttp import web

from reef.control.api.request_handling import RequestHandling
from reef.core.http.auth import client_credential, page_query
from reef.core.http.payload import read_object
from reef.core.http.public import ROUTES
from reef.core.http.records import MAX_RECORD_IMPORT_BYTES, record_receipt, request_identifier
from reef.core.http.web import add_public_route
from reef.core.http.wire import ReportPayload
from reef.protocol.records import RequestType


def register_record_routes(app: web.Application, *, request_handling: RequestHandling) -> None:
    async def import_record(request: web.Request) -> web.Response:
        body = await read_object(request.clone(client_max_size=MAX_RECORD_IMPORT_BYTES))
        item = await request_handling.persist(asyncio.to_thread(request_handling.import_record, request.headers, body))
        return web.json_response(record_receipt(item))

    async def import_records(request: web.Request) -> web.Response:
        body = await read_object(request.clone(client_max_size=MAX_RECORD_IMPORT_BYTES))
        items = await request_handling.persist(
            asyncio.to_thread(request_handling.import_records, request.headers, body)
        )
        return web.json_response({"records": [record_receipt(item) for item in items]})

    async def accept_report(request: web.Request) -> web.Response:
        """Store a report; ``ignored_fields`` of the answer names the keys of the body that Reef dropped, if any."""
        payload = await read_object(request)
        agent_record_id = request_identifier(payload)
        item = await request_handling.persist(
            asyncio.to_thread(
                request_handling.accept,
                request.headers,
                payload,
                request_type=RequestType.REPORT,
                agent_record_id=agent_record_id,
                create=client_credential(request) is None,
            )
        )
        ignored = ReportPayload.ignored_fields(payload)
        return web.json_response(record_receipt(item) | ({"ignored_fields": ignored} if ignored else {}))

    async def accept_request(request: web.Request) -> web.Response:
        """Queue a training request (``RequestHandling.accept_request``); it is not a record. The answer gives its ID as
        ``request_id``, and also as ``agent_record_id``, the name in the request body."""
        payload = await read_object(request)
        request_id = request_identifier(payload, training=True)
        scenario, accepted_id = await request_handling.persist(
            asyncio.to_thread(request_handling.accept_request, request.headers, payload, request_id=request_id)
        )
        # A training request has a page; its link carries a page key in place of the token.
        path = ROUTES["system.get_request_page"].path.format(record_id=quote(accepted_id, safe=""))
        page = f"{path}?{page_query(request, scenario)}"
        return web.json_response(
            {
                "request_id": accepted_id,
                "agent_record_id": accepted_id,
                "scenario": scenario,
                "request_type": "train",
                "page_path": page,
            }
        )

    add_public_route(app, "records.post_import_record", import_record)
    add_public_route(app, "records.post_import_records", import_records)
    add_public_route(app, "records.post_report", accept_report)
    add_public_route(app, "records.post_train", accept_request)


__all__ = ["register_record_routes"]

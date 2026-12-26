from __future__ import annotations

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.core.http.payload import read_object as control_read_object
from reef.core.http.web import service_application


def test_control_deeply_nested_json_and_unknown_charset_answer_400() -> None:
    app = service_application()

    async def control_handler(request: web.Request) -> web.Response:
        await control_read_object(request)
        return web.json_response({})

    async def control_strict_handler(request: web.Request) -> web.Response:
        await control_read_object(request, strict=True)
        return web.json_response({})

    app.router.add_post("/control", control_handler)
    app.router.add_post("/control-strict", control_strict_handler)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            nested = await client.post("/control", data="[" * 100_000, headers={"Content-Type": "application/json"})
            assert nested.status == 400
            nested_strict = await client.post(
                "/control-strict", data="[" * 100_000, headers={"Content-Type": "application/json"}
            )
            assert nested_strict.status == 400
            charset = await client.post(
                "/control", data="{}", headers={"Content-Type": "application/json; charset=nope"}
            )
            assert charset.status == 400

    asyncio.run(run())


def test_model_deeply_nested_json_and_unknown_charset_answer_400() -> None:
    pytest.importorskip("reef_client")
    from reef.inference.api.served_models import read_object as model_read_object

    app = service_application()

    async def model_handler(request: web.Request) -> web.Response:
        await model_read_object(request)
        return web.json_response({})

    app.router.add_post("/model", model_handler)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            nested = await client.post("/model", data="[" * 100_000, headers={"Content-Type": "application/json"})
            assert nested.status == 400
            charset = await client.post(
                "/model", data="{}", headers={"Content-Type": "application/json; charset=nope"}
            )
            assert charset.status == 400

    asyncio.run(run())

"""What a handler reads of the request that it answers: ``REQUEST_SESSION_KEY``, which the inference service sets from
the ``x-reef-session-key`` header and resets afterwards, and a context variable of the deployment's own authorizer."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from aiohttp.typedefs import Middleware
from tests.support.coordination import memory_coordination

from reef.core.http.auth import Caller, PublicRoute, RequestAuthorizer, RouteTarget, create_authentication_middleware
from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.row_selection import RowSelection
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.api.startup_status import StartupStatus
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact, InferenceStream
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

SCENARIO = "math"
BODY = {"model": ACTIVE, "messages": [{"role": "user", "content": "hi"}]}


@dataclass(frozen=True)
class CallResult:
    """The status of one call, and the session keys that the route's task saw after ``answer``: one for each call."""

    status: int
    after: list[str | None]


class SessionKeyHandler(InferenceHandler):
    """Keep the session key that each call sees in ``session_keys``; raise ``failure`` for each call, when set."""

    def __init__(self, failure: Exception | None = None) -> None:
        self.failure = failure
        self.session_keys: list[str | None] = []

    def take(self) -> None:
        self.session_keys.append(REQUEST_SESSION_KEY.get())
        if self.failure is not None:
            raise self.failure

    async def inference(self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.take()
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, Any]
    ) -> InferenceStream:
        self.take()

        async def chunks() -> AsyncIterator[bytes]:
            # The key stays set while the service relays the stream.
            self.session_keys.append(REQUEST_SESSION_KEY.get())
            yield b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

        async def close() -> None:
            return None

        return InferenceStream(status=200, headers={"Content-Type": "text/event-stream"}, chunks=chunks(), close=close)


def replica_client(
    tmp_path: Path, handler: InferenceHandler, after: list[str | None], *, middlewares: Sequence[Middleware] = ()
) -> TestClient:
    """A client of one route that answers through an ``InferenceReplica`` with ``handler``, behind ``middlewares``.
    The route keeps in ``after`` the session key that its task sees after ``answer`` returns or raises."""
    coordination = memory_coordination()
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel(SCENARIO, ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "engine-model"),
        control_lease_number=number,
    )
    cache, engines = ServedModelsCache(coordination.served_models), FixedEngineClients(handler)
    rows = RowSelection(cache, StartupStatus(cache, coordination.serving_requests, engines))
    replica = InferenceReplica(rows, SQLiteScenarioStorage(tmp_path / "records"), engines)

    async def chat(request: web.Request) -> web.StreamResponse:
        try:
            return await replica.answer(request, "/v1/chat/completions", record=False)
        finally:
            after.append(REQUEST_SESSION_KEY.get())

    app = web.Application(middlewares=middlewares)
    app.cleanup_ctx.append(replica.connections.while_app_runs)
    app.router.add_post("/v1/chat/completions", chat)
    return TestClient(TestServer(app))


def call(tmp_path: Path, handler: InferenceHandler, headers: dict[str, str], body: dict[str, Any]) -> CallResult:
    """Send ``body`` with ``headers`` through the route of ``replica_client``."""

    async def run() -> CallResult:
        after: list[str | None] = []
        async with replica_client(tmp_path, handler, after) as client:
            response = await client.post(
                "/v1/chat/completions", json=body, headers={"x-reef-scenario": SCENARIO, **headers}
            )
            await response.read()
        return CallResult(response.status, after)

    return asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_the_handler_sees_the_session_key_of_the_header_and_the_key_is_reset_after_the_call(
    tmp_path: Path, stream: bool
) -> None:
    handler = SessionKeyHandler()
    reply = call(tmp_path, handler, {"x-reef-session-key": "session-1"}, {**BODY, "stream": stream})
    assert reply == CallResult(200, [None])
    assert handler.session_keys == ["session-1"] * (2 if stream else 1)


@pytest.mark.unit
@pytest.mark.parametrize("headers", [{}, {"x-reef-session-key": ""}])
def test_a_call_without_a_session_key_header_has_no_session_key(tmp_path: Path, headers: dict[str, str]) -> None:
    handler = SessionKeyHandler()
    reply = call(tmp_path, handler, headers, BODY)
    assert reply == CallResult(200, [None])
    assert handler.session_keys == [None]


@pytest.mark.unit
def test_the_session_key_is_reset_after_a_call_that_fails(tmp_path: Path) -> None:
    handler = SessionKeyHandler(failure=web.HTTPBadGateway(text="the engine failed"))
    reply = call(tmp_path, handler, {"x-reef-session-key": "session-1"}, BODY)
    assert reply == CallResult(502, [None])
    assert handler.session_keys == ["session-1"]


#: The tenant of the request that runs in this context, or None: a context variable of the deployment, not of Reef.
TENANT: ContextVar[str | None] = ContextVar("TENANT", default=None)


class TenantAuthorizer(RequestAuthorizer):
    """Read each bearer token as the name of its tenant."""

    async def authorize(self, request: web.Request, route: PublicRoute | None, target: RouteTarget) -> Caller:
        tenant = request.headers["Authorization"].removeprefix("Bearer ")
        TENANT.set(tenant)
        return Caller(tenant)


class TenantHeaders(UpstreamRequestHeaders):
    """Name the tenant of the request to the provider."""

    def headers(self, artifact: InferenceArtifact, path: str) -> Mapping[str, str]:
        return {"x-tenant": TENANT.get() or "none"}


@pytest.mark.unit
def test_the_upstream_headers_read_what_the_authorizer_set_for_their_own_request(tmp_path: Path) -> None:
    tenants = {"tenant-0": False, "tenant-1": True, "tenant-2": False, "tenant-3": True}

    async def run() -> None:
        all_arrived = asyncio.Barrier(len(tenants))

        async def complete(request: web.Request) -> web.Response:
            await all_arrived.wait()
            message = {"role": "assistant", "content": request.headers["x-tenant"]}
            if (await request.json()).get("stream"):
                chunk = {"choices": [{"index": 0, "delta": message, "finish_reason": "stop"}]}
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
                return web.Response(text=body, content_type="text/event-stream")
            return web.json_response({"choices": [{"index": 0, "message": message}]})

        provider = web.Application()
        provider.router.add_post("/v1/chat/completions", complete)
        async with TestServer(provider) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), request_headers=TenantHeaders(), timeout_s=10)
            authentication = create_authentication_middleware(None, authorizer=TenantAuthorizer())
            async with replica_client(tmp_path, handler, [], middlewares=[authentication]) as client:

                async def ask(tenant: str, stream: bool) -> str:
                    response = await client.post(
                        "/v1/chat/completions",
                        json={**BODY, "stream": stream},
                        headers={"x-reef-scenario": SCENARIO, "Authorization": f"Bearer {tenant}"},
                    )
                    assert response.status == 200
                    return await response.text()

                answers = await asyncio.gather(*(ask(tenant, stream) for tenant, stream in tenants.items()))
        for tenant, answer in zip(tenants, answers, strict=True):
            assert [name for name in tenants if name in answer] == [tenant]

    asyncio.run(run())

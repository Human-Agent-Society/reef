"""The session key of a model call: the inference service sets ``REQUEST_SESSION_KEY`` from the request's
``x-reef-session-key`` header while the handler answers, and resets it afterwards."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination

from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, ScenarioModel
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.service import InferenceReplica
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_contracts import FixedEngineClients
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


def replica_client(tmp_path: Path, handler: InferenceHandler, after: list[str | None]) -> TestClient:
    """A client of one route that answers through an ``InferenceReplica`` with ``handler``. The route keeps in
    ``after`` the session key that its task sees after ``answer`` returns or raises."""
    coordination = memory_coordination()
    number = coordination.control_lease.acquire("control-1").number
    coordination.served_models.write(
        ScenarioModel(SCENARIO, ACTIVE),
        ServedArtifact("artifact-1", "http://engine.invalid", "engine-model"),
        control_lease_number=number,
    )
    replica = InferenceReplica(
        ServedModelsCache(coordination.served_models),
        coordination.serving_requests,
        SQLiteScenarioStorage(tmp_path / "records"),
        FixedEngineClients(handler),
    )

    async def chat(request: web.Request) -> web.StreamResponse:
        try:
            return await replica.answer(request, "/v1/chat/completions", record=False)
        finally:
            after.append(REQUEST_SESSION_KEY.get())

    app = web.Application()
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

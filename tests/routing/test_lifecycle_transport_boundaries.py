"""A managed request stays admitted until its response is sent, even after its record is durable.

A local provider returns one large JSON or SSE response, and a raw-socket client reads only the response
headers. Small socket buffers hold the rest of the response inside Reef. The fake router answers only Reef's
readiness previews: the request pins its target. No Docker or Semantic Router process runs.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
from pathlib import Path

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from reef.control.api.app import CONTROL_APPLICATION, create_app
from reef.control.dispatcher import Dispatcher
from reef.routing.lifecycle import LifecycleSettings
from tests.routing.routing_fakes import (
    OPEN_DEADLINE,
    ROUTER_HASH,
    SELECTION_TOKEN,
    provider_models,
    routing_adapter,
    routing_dispatcher,
    routing_headers,
    running_router,
)

CHAT_PATH = "/v1/chat/completions"
LARGE_PROMPT = "transport-large-response"
CONTROL_HEADERS = {"Authorization": "Bearer control"}
SEND_BUFFER_BYTES = 32 * 1024


def terminal_frame(padding_bytes: int) -> bytes:
    """One legal terminal event: an SSE comment line does not change its ``data: [DONE]``."""
    return b":" + b"p" * padding_bytes + b"\ndata: [DONE]\n\n"


class LargeProvider:
    """A provider whose answer to ``LARGE_PROMPT`` is large; every other answer has 8 bytes of padding.

    ``size_bytes`` is the integer repetition count for content without streaming, or terminal SSE padding
    with streaming. Python repetition makes a negative count empty. ``completion`` counts every request in
    ``completions`` and answers the model it names. ``app`` makes a new application with the model list
    and that handler, which the test serves and closes.
    """

    def __init__(self, size_bytes: int) -> None:
        self.size_bytes = size_bytes
        self.completions = 0

    async def completion(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        self.completions += 1
        large = payload.get("messages") == [{"role": "user", "content": LARGE_PROMPT}]
        size = self.size_bytes if large else 8
        identity = {"id": "chatcmpl-transport", "created": 1, "model": payload.get("model")}
        if payload.get("stream") is not True:
            choice = {"index": 0, "message": {"role": "assistant", "content": "x" * size}, "finish_reason": "stop"}
            return web.json_response({**identity, "object": "chat.completion", "choices": [choice]})
        first = {**identity, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "a"}}]}
        body = b"data: " + json.dumps(first).encode() + b"\n\n" + terminal_frame(size)
        return web.Response(body=body, content_type="text/event-stream")

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/v1/models", provider_models)
        app.router.add_post(CHAT_PATH, self.completion)
        return app


class PausedClient:
    """One keep-alive loopback connection that reads only response headers until ``read`` is called.

    It owns ``socket``, connected on construction with a 32 KiB receive buffer and a 40-second timeout,
    and ``connection``, which sends over that socket. ``send`` posts one chat request for the pinned target
    ``student`` and returns once the response headers arrive; ``read`` enlarges the buffer and reads the
    rest of that response. ``close`` closes both, and the test calls it.
    """

    def __init__(self, port: int) -> None:
        self.socket = socket.socket()
        # A small receive window fills quickly; the rest of the response then waits in Reef's send.
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 * 1024)
        self.socket.settimeout(40)
        self.socket.connect(("127.0.0.1", port))
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
        self.connection.sock = self.socket

    def send(self, content: str, stream: bool) -> http.client.HTTPResponse:
        body = json.dumps({"model": "student", "stream": stream, "messages": [{"role": "user", "content": content}]})
        headers = {**routing_headers(), "Content-Type": "application/json"}
        self.connection.request("POST", CHAT_PATH, body=body, headers=headers)
        return self.connection.getresponse()

    def read(self, response: http.client.HTTPResponse) -> bytes:
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        return response.read()

    def close(self) -> None:
        self.connection.close()
        self.socket.close()


def sse_receipt(body: bytes) -> str | None:
    for line in body.split(b"\n"):
        if line.startswith(b"data: {"):
            value = json.loads(line.removeprefix(b"data: "))
            if "reef" in value:
                return value["reef"]["agent_record_id"]
    return None


@pytest.mark.integration
def test_closed_deployment_drains_json_and_sse_independently_before_reopening(tmp_path: Path) -> None:
    async def run() -> None:
        size = 1024 * 1024
        provider = LargeProvider(size)
        async with TestServer(provider.app()) as provider_server:
            adapter = routing_adapter(tmp_path, str(provider_server.make_url("")).rstrip("/"), timeout_s=40)
            dispatcher = routing_dispatcher(tmp_path)
            try:
                async with running_router(adapter.snapshot) as router:
                    lifecycle = LifecycleSettings(
                        "deployment",
                        "generation",
                        "control",
                        adapter.snapshot.version,
                        selection_token=SELECTION_TOKEN,
                        router_config_hash=ROUTER_HASH,
                    )
                    app = create_app(
                        dispatcher,
                        tokens="gateway-test-token",
                        routing=adapter,
                        preview=router.settings,
                        lifecycle=lifecycle,
                    )
                    await serve_large_responses(app, dispatcher, provider)
                    # The pin never asks the router; it saw only the readiness previews.
                    assert router.selections == []
            finally:
                dispatcher.close()

    asyncio.run(run())


async def serve_large_responses(app: web.Application, dispatcher: Dispatcher, provider: LargeProvider) -> None:
    transports: list[asyncio.Transport] = []

    async def limit_send_buffer(request: web.Request, response: web.StreamResponse) -> None:
        if request.path == CHAT_PATH and request.transport not in transports:
            transport = request.transport
            assert transport is not None
            transports.append(transport)
            transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SEND_BUFFER_BYTES)
            transport.set_write_buffer_limits(high=SEND_BUFFER_BYTES)

    app.on_response_prepare.append(limit_send_buffer)
    # The lifecycle is a separate application: a Unix socket in production, loopback TCP in this test.
    async with (
        TestServer(app) as server,
        TestServer(app[CONTROL_APPLICATION]) as control_server,
        ClientSession() as control,
    ):
        control_url = str(control_server.make_url("/reef/lifecycle"))
        command = {"deployment_id": "deployment", "generation": "generation", "control_revision": 0}

        async def lifecycle_status() -> dict[str, object]:
            return await (await control.get(control_url, headers=CONTROL_HEADERS)).json()

        opened = await control.post(
            control_url,
            headers=CONTROL_HEADERS,
            json={**command, "action": "open", "open_deadline_monotonic": OPEN_DEADLINE},
        )
        assert opened.status == 200, await opened.text()

        assert server.port is not None
        clients: list[PausedClient] = []
        try:
            responses = []
            scenario = dispatcher.lifecycle.registry.get_or_create("coding")
            assert scenario is not None
            ids = []
            for stream in (False, True):
                client = await asyncio.to_thread(PausedClient, server.port)
                clients.append(client)
                response = await asyncio.to_thread(client.send, LARGE_PROMPT, stream)
                assert response.status == 200
                responses.append(response)
                async with asyncio.timeout(10):
                    while transports[-1].get_write_buffer_size() <= SEND_BUFFER_BYTES:
                        await asyncio.sleep(0.01)
                records = list(scenario.records.replay("coding"))
                status = await lifecycle_status()
                assert (status["active_requests"], status["pending_writes"], len(records)) == (
                    len(clients),
                    0,
                    len(clients),
                )
                ids.append(records[-1].agent_record_id)
            assert len(set(ids)) == 2
            closed = await control.post(
                control_url, headers=CONTROL_HEADERS, json={**command, "action": "close", "control_revision": 1}
            )
            assert closed.status == 200

            # Finish the second response first. Only the matching admission may be released.
            for index in (1, 0):
                client, response = clients[index], responses[index]
                body = await asyncio.to_thread(client.read, response)
                if index == 1:
                    assert body.endswith(terminal_frame(provider.size_bytes))
                    assert sse_receipt(body) == ids[index]
                else:
                    assert json.loads(body)["choices"][0]["message"]["content"] == "x" * provider.size_bytes
                    assert response.getheader("x-reef-agent-record-id") == ids[index]
                assert (await lifecycle_status())["active_requests"] == index
                refused = await asyncio.to_thread(client.send, "after close", False)
                await asyncio.to_thread(refused.read)
                assert refused.status == 503 and client.connection.sock is client.socket
                assert provider.completions == len(list(scenario.records.replay("coding"))) == 2

            reopened = await control.post(
                control_url,
                headers=CONTROL_HEADERS,
                json={**command, "control_revision": 2, "action": "open", "open_deadline_monotonic": OPEN_DEADLINE},
            )
            assert reopened.status == 200
            resumed = await asyncio.to_thread(clients[0].send, "after reopen", False)
            assert resumed.status == 200 and clients[0].connection.sock is clients[0].socket
            assert json.loads(await asyncio.to_thread(resumed.read))["choices"][0]["message"]["content"] == "x" * 8
            assert provider.completions == len(list(scenario.records.replay("coding"))) == 3
        finally:
            for client in clients:
                client.close()

"""A provider that can compress its event streams still gives a client each whole stream."""

from __future__ import annotations

import asyncio
import gzip
import json
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from multidict import CIMultiDict

from reef.core.errors import UpstreamStatusError
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from tests.support.replica import SCENARIO, replica_client

pytestmark = pytest.mark.property

CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
COMPRESS = {"gzip": gzip.compress, "deflate": zlib.compress}


def chat_events(text: str) -> bytes:
    chunk = {"id": "c", "object": "chat.completion.chunk", "model": "m"}
    events = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    return b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events) + b"data: [DONE]\n\n"


def message_events(text: str) -> bytes:
    message = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None}
    events = [
        {"type": "message_start", "message": {**message, "usage": {"input_tokens": 1, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return b"".join(
        b"event: " + event["type"].encode() + b"\ndata: " + json.dumps(event).encode() + b"\n\n" for event in events
    )


class DeploymentHeaders(UpstreamRequestHeaders):
    """Headers of a deployment that asks for compression under ``name``, or not when ``name`` is None."""

    def __init__(self, name: str | None) -> None:
        self.name = name

    def headers(self, artifact, path):
        return self.external_headers(path)

    def external_headers(self, path):
        return {} if self.name is None else {self.name: "gzip, deflate"}


def compressing_provider(
    path: str, body: bytes, encoding: str, *, always: bool, earlier_fields: tuple[str, ...] = ()
) -> TestServer:
    """A provider that compresses ``body`` when the call allows ``encoding``, or ``always``.

    A compressed answer has one ``Content-Encoding`` field for each of ``earlier_fields``, then ``encoding``'s."""

    async def answer(request: web.Request) -> web.Response:
        await request.read()
        headers = {"Content-Type": "text/event-stream"}
        if always or encoding in request.headers.get("Accept-Encoding", ""):
            fields = [("Content-Encoding", value) for value in (*earlier_fields, encoding)]
            return web.Response(body=COMPRESS[encoding](body), headers=CIMultiDict([*headers.items(), *fields]))
        return web.Response(body=body, headers=headers)

    app = web.Application()
    app.router.add_post(path, answer)
    return TestServer(app)


@settings(max_examples=12, deadline=None)
@given(
    st.sampled_from([(CHAT, chat_events), (MESSAGES, message_events)]),
    st.sampled_from(sorted(COMPRESS)),
    st.sampled_from([None, "Accept-Encoding", "accept-encoding"]),
    st.text(st.characters(exclude_categories=["Cs"]), min_size=1, max_size=200),
)
@example((CHAT, chat_events), "gzip", None, "Hello")
@example((MESSAGES, message_events), "gzip", None, "Hello")
@example((CHAT, chat_events), "deflate", "accept-encoding", "Hello")
def test_a_compressing_provider_cannot_cut_a_stream(route, encoding, header, text):
    path, events = route

    async def run() -> bytes:
        async with compressing_provider(path, events(text), encoding, always=False) as server:
            handler = HttpInferenceHandler(str(server.make_url("")), request_headers=DeploymentHeaders(header))
            with TemporaryDirectory() as directory:
                client, _ = replica_client(Path(directory), handler)
                async with client:
                    body = {"model": "active", "max_tokens": 5, "stream": True}
                    response = await client.post(
                        path,
                        json={**body, "messages": [{"role": "user", "content": "hi"}]},
                        headers={"x-reef-scenario": SCENARIO},
                    )
                    assert response.status == 200
                    return await response.read()

    received = asyncio.run(run())
    assert json.dumps(text).encode() in received
    assert (b"[DONE]" if path == CHAT else b"message_stop") in received


@pytest.mark.parametrize("earlier_fields", [(), ("identity",)])
@pytest.mark.parametrize("encoding", sorted(COMPRESS))
def test_a_stream_that_is_compressed_unasked_is_the_providers_failure(encoding, earlier_fields):
    async def run() -> None:
        provider = compressing_provider(
            CHAT, chat_events("Hello"), encoding, always=True, earlier_fields=earlier_fields
        )
        async with provider as server:
            handler = HttpInferenceHandler(str(server.make_url("")))
            with pytest.raises(UpstreamStatusError, match="compressed a stream") as caught:
                await handler.post_stream(CHAT, {"stream": True})
            assert caught.value.status == 502 and caught.value.is_unusable_answer

    asyncio.run(run())

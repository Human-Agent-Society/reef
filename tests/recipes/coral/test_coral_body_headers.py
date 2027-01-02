"""Body ``extra_headers`` mirroring: how the stamp survives a LiteLLM hop."""

from __future__ import annotations

import asyncio
import json
from collections.abc import MutableMapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from starlette.responses import StreamingResponse

from recipes.beta.coral.examples.adapter.journal import CallJournal
from recipes.beta.coral.examples.adapter.middleware import ReefGatewayMiddleware


class CaptureDownstream:
    def __init__(self):
        self.body = None
        self.content_length = None

    async def __call__(self, scope, receive, send):
        parts = []
        while True:
            message = await receive()
            parts.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        self.body = b"".join(parts)
        for name, value in scope["headers"]:
            if bytes(name).lower() == b"content-length":
                self.content_length = int(value)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})


def _run(mw, body: bytes, headers):
    async def go():
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return messages.pop(0) if messages else {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            pass

        await mw(
            {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": list(headers)},
            receive,
            send,
        )

    asyncio.run(go())


CORAL_HEADERS = [
    (b"content-type", b"application/json"),
    (b"content-length", b"2"),
    (b"x-coral-agent-id", b"agent-1"),
    (b"x-coral-session-id", b"commit-a"),
]


def test_body_carries_extra_headers_for_the_proxy_hop(tmp_path):
    downstream = CaptureDownstream()
    mw = ReefGatewayMiddleware(
        downstream,
        scenario="coral-demo",
        journal=CallJournal(tmp_path / "j.jsonl"),
        extra_tags={"coral-run": "run-7"},
    )
    _run(mw, json.dumps({"messages": []}).encode(), CORAL_HEADERS)

    payload = json.loads(downstream.body)
    extra = payload["extra_headers"]
    assert extra["x-reef-scenario"] == "coral-demo"
    assert extra["x-reef-tag-coral-agent"] == "agent-1"
    assert extra["x-reef-tag-coral-commit"] == "commit-a"
    assert extra["x-reef-tag-coral-run"] == "run-7"
    assert downstream.content_length == len(downstream.body)


def test_client_supplied_extra_headers_cannot_override(tmp_path):
    downstream = CaptureDownstream()
    mw = ReefGatewayMiddleware(downstream, scenario="coral-demo", journal=CallJournal(tmp_path / "j.jsonl"))
    smuggle = {"messages": [], "extra_headers": {"x-reef-scenario": "evil", "x-other": "kept"}}
    _run(mw, json.dumps(smuggle).encode(), CORAL_HEADERS)
    extra = json.loads(downstream.body)["extra_headers"]
    assert extra["x-reef-scenario"] == "coral-demo"
    assert extra["x-other"] == "kept"


def test_non_json_body_passes_through_untouched(tmp_path):
    downstream = CaptureDownstream()
    mw = ReefGatewayMiddleware(downstream, scenario="coral-demo", journal=CallJournal(tmp_path / "j.jsonl"))
    _run(mw, b"not-json", CORAL_HEADERS)
    assert downstream.body == b"not-json"


def test_body_mirroring_can_be_disabled(tmp_path):
    downstream = CaptureDownstream()
    mw = ReefGatewayMiddleware(
        downstream,
        scenario="coral-demo",
        journal=CallJournal(tmp_path / "j.jsonl"),
        body_extra_headers=False,
    )
    _run(mw, json.dumps({"messages": []}).encode(), CORAL_HEADERS)
    assert "extra_headers" not in json.loads(downstream.body)


@pytest.mark.property
@given(st.lists(st.binary(max_size=8), max_size=4), st.integers(1, 3), st.booleans())
@example([], 1, True)
def test_a_streamed_reply_waits_for_the_disconnect_of_its_client(
    chunks: list[bytes], pieces: int, leaves: bool
) -> None:
    """After the request body, the app receives what the server sends and nothing else: no message while the client
    waits for the stream, then its disconnect. A message that is not the server's would repeat without a wait and stop
    the event loop."""
    body = json.dumps({"stream": True}).encode()
    size = len(body) // pieces + 1
    parts = [body[at : at + size] for at in range(0, len(body), size)]
    requests = [
        {"type": "http.request", "body": part, "more_body": number < len(parts)}
        for number, part in enumerate(parts, 1)
    ]
    sent: list[bytes] = []
    received: list[str] = []

    async def downstream(scope, receive, send):
        assert json.loads((await receive())["body"])["stream"] is True

        async def stream():
            for chunk in chunks:
                await asyncio.sleep(0)
                yield chunk
            if leaves:
                await asyncio.Event().wait()

        async def checked() -> MutableMapping[str, Any]:
            message = await receive()
            received.append(message["type"])
            assert message["type"] == "http.disconnect"
            return message

        await StreamingResponse(stream())(scope, checked, send)

    async def call() -> None:
        async def receive() -> MutableMapping[str, Any]:
            if requests:
                return requests.pop(0)
            while not leaves or len(sent) < len(chunks):
                await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("more_body"):
                sent.append(message["body"])

        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": CORAL_HEADERS}
        with TemporaryDirectory() as directory:
            journal = CallJournal(Path(directory) / "j.jsonl")
            await asyncio.wait_for(
                ReefGatewayMiddleware(downstream, scenario="s", journal=journal)(scope, receive, send), 10
            )

    asyncio.run(call())
    assert sent == chunks
    assert received == (["http.disconnect"] if leaves else [])

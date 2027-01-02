"""The agent gateway relays a model call to its binding, records it, and gives an observer the whole call."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar
from urllib.parse import urlsplit

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from reef_client.serve import CapturedTurn

from reef.harness.capture import CaptureObserver
from reef.harness.gateway import AgentGateway, AgentTool, ModelCalls, reply_tool_calls, tool_summary
from reef.harness.runs.model_binding import ModelBinding

CHUNKS = [
    {"id": "c1", "model": "bound", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hel"}}]},
    {"id": "c1", "model": "bound", "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]},
    {"id": "c1", "model": "bound", "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
]
COMPLETION = {
    "id": "c2",
    "model": "bound",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "t1", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
}


class Provider(BaseHTTPRequestHandler):
    """A provider under ``/base``: a stream for ``stream``, a 429 for a request with ``busy``, else a completion."""

    protocol_version = "HTTP/1.1"
    seen: ClassVar[list[tuple[str, dict[str, str], dict[str, Any]]]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def answer(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        Provider.seen.append((self.path, {key.lower(): value for key, value in self.headers.items()}, request))
        if request.get("busy"):
            self.answer(429, "application/json", b'{"error":{"message":"slow down"}}')
        elif request.get("stream"):
            events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in CHUNKS) + "data: [DONE]\n\n"
            self.answer(200, "text/event-stream", events.encode())
        else:
            self.answer(200, "application/json", json.dumps(COMPLETION).encode())


class Calls(ModelCalls):
    """A budget of ``cap`` calls that keeps each record entry and each note."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.entries: list[Mapping[str, Any]] = []
        self.notes: list[tuple[str, str, bool]] = []

    def spend(self) -> None:
        if len(self.entries) >= self.cap:
            raise RuntimeError("the call budget is spent")

    def record(self, entry: Mapping[str, Any]) -> None:
        self.entries.append(entry)

    def note(self, kind: str, text: str, *, failed: bool = False) -> None:
        self.notes.append((kind, text, failed))


class Turns(CaptureObserver):
    def __init__(self) -> None:
        self.turns: list[CapturedTurn] = []

    def call_captured(self, turn: CapturedTurn) -> None:
        self.turns.append(turn)


class Echo(AgentTool):
    name = "echo"
    description = "Answers its arguments."
    input_schema: ClassVar[Mapping[str, Any]] = {"type": "object"}

    def call(self, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"echo": dict(arguments)}


def post(url: str, payload: Mapping[str, Any]) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer agent-key"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


@pytest.fixture
def provider():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Provider.seen.clear()
    yield f"http://127.0.0.1:{server.server_address[1]}/base"
    server.shutdown()
    server.server_close()


def test_a_model_call_reaches_the_binding_and_an_observer_gets_it_whole(provider):
    calls, turns = Calls(cap=3), Turns()
    binding = ModelBinding(provider, "bound", "provider-key", api="openai")
    gateway = AgentGateway(binding, calls, (Echo(),), observer=turns)
    gateway.start()
    try:
        chat = f"{gateway.base_url}/v1/chat/completions"
        messages = [{"role": "user", "content": "hi"}]
        asked = {"model": "other", "messages": messages, "stream": True}
        status, body = post(chat, asked)
        assert status == 200 and b'"content": "hel"' in body and body.rstrip().endswith(b"data: [DONE]")
        path, headers, request = Provider.seen[-1]
        # The binding's path, key and model, not the agent's.
        assert (path, headers["authorization"], request["model"]) == (
            "/base/v1/chat/completions",
            "Bearer provider-key",
            "bound",
        )

        status, body = post(chat, {"messages": messages})
        assert (status, json.loads(body)) == (200, COMPLETION)

        # A refusal keeps the provider's status, also for a client that asked for a stream.
        status, body = post(chat, {"messages": messages, "stream": True, "busy": True})
        assert (status, json.loads(body)) == (429, {"error": {"message": "slow down"}})

        status, body = post(chat, {"messages": messages})
        assert status == 429 and "budget" in json.loads(body)["error"]["message"]
        assert len(Provider.seen) == 3

        assert post(f"{gateway.base_url}/echo", {"a": 1}) == (200, b'{"echo": {"a": 1}}')
        assert post(f"{gateway.base_url}/_captures", {})[0] == 404
        assert post(f"http://127.0.0.1:{gateway.port}/t/wrong/v1/chat/completions", asked)[0] == 404
    finally:
        gateway.stop()

    streamed, buffered, refused = calls.entries
    assert (streamed["status"], streamed["reply"], streamed["usage"]) == (
        200,
        "hello",
        {"input_tokens": 7, "output_tokens": 2},
    )
    assert (streamed["model"], streamed["path"], streamed["messages"]) == ("bound", "/v1/chat/completions", 1)
    assert (buffered["status"], buffered["usage"]) == (200, {"input_tokens": 5, "output_tokens": 3})
    assert refused["status"] == 429
    assert calls.notes == [
        ("agent", "hello", False),
        ("agent", "read a.py", False),
        # The note has the refusal as the provider wrote it.
        ("agent", 'bound answered 429: {"error":{"message":"slow down"}}', True),
    ]

    first, second, third = turns.turns
    assert (first.path, first.status, first.client_stream) == ("/v1/chat/completions", 200, True)
    assert first.request == {**asked, "model": "bound"}
    # The answer that the stream adds up to, with every field that it carried.
    assert first.response["choices"][0]["message"]["content"] == "hello"
    assert first.response["choices"][0]["finish_reason"] == "stop"
    assert (second.response, second.client_stream) == (COMPLETION, False)
    assert (third.status, third.response) == (429, {"error": {"message": "slow down"}})


@pytest.mark.parametrize(
    ("header", "body", "route", "status"),
    [
        ("Transfer-Encoding: chunked", b"0\r\n\r\n", "/tools", 200),
        ("Transfer-Encoding: chunked", b"0\r\n\r\n", "/v1/models", 404),
        ("Transfer-Encoding:\r\nTransfer-Encoding: chunked", b"0\r\n\r\n", "/tools", 200),
        ("Content-Length: 2", b"{}", "/tools", 200),
        ("Content-Length: 0\r\nContent-Length: 2", b"{}", "/tools", 400),
        ("Content-Length: two", b"{}", "/tools", 400),
    ],
)
def test_a_get_with_a_body_gets_one_answer_and_the_connection_closes(header, body, route, status):
    gateway = AgentGateway(ModelBinding("http://127.0.0.1:1", "bound", "key", api="openai"), Calls(cap=1), (Echo(),))
    gateway.start()
    try:
        path = urlsplit(f"{gateway.base_url}{route}").path
        with socket.create_connection(("127.0.0.1", gateway.port), timeout=10) as client:
            client.sendall(f"GET {path} HTTP/1.1\r\nHost: gateway\r\n{header}\r\n\r\n".encode() + body)
            answer = b"".join(iter(lambda: client.recv(65536), b""))
        head, _, content = answer.partition(b"\r\n\r\n")
        assert head.startswith(f"HTTP/1.1 {status} ".encode())
        assert b"Connection: close" in head
        # The body is not read as a second request, whose answer would follow the first one.
        assert f"Content-Length: {len(content)}".encode() in head
        json.loads(content)
    finally:
        gateway.stop()


def test_a_get_without_a_body_keeps_the_connection_open():
    gateway = AgentGateway(ModelBinding("http://127.0.0.1:1", "bound", "key", api="openai"), Calls(cap=1), (Echo(),))
    gateway.start()
    client = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=10)
    try:
        path = urlsplit(f"{gateway.base_url}/tools").path
        for headers in ({}, {"Content-Length": "0"}, {}):
            client.request("GET", path, headers=headers)
            answer = client.getresponse()
            assert (answer.status, answer.getheader("Connection")) == (200, None)
            assert [tool["name"] for tool in json.loads(answer.read())["tools"]] == ["echo"]
            assert client.sock is not None
    finally:
        client.close()
        gateway.stop()


def test_a_binding_that_does_not_answer_is_a_502_and_no_captured_call():
    closed = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    address = f"http://127.0.0.1:{closed.server_address[1]}"
    closed.server_close()
    calls, turns = Calls(cap=3), Turns()
    gateway = AgentGateway(ModelBinding(address, "bound", "provider-key", api="openai"), calls, observer=turns)
    gateway.start()
    try:
        status, body = post(f"{gateway.base_url}/v1/chat/completions", {"messages": []})
    finally:
        gateway.stop()
    assert status == 502 and "error" in json.loads(body)
    [entry] = calls.entries
    assert entry["status"] == 502
    assert calls.notes[0][2] is True and "answered 502" in calls.notes[0][1]
    assert turns.turns == []


@pytest.mark.property
@settings(deadline=None, max_examples=12, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.text("abé ", min_size=1, max_size=9), min_size=1, max_size=4), st.booleans())
@example(["fix it"], True)
def test_the_record_names_the_last_message_of_every_dialect(provider, texts, is_plain):
    """A Responses call has its conversation in ``input``, as items or as one text."""
    calls = Calls(cap=3)
    gateway = AgentGateway(ModelBinding(provider, "bound", "provider-key", api="openai"), calls, ())
    messages = [{"role": "user", "content": text} for text in texts]
    given_input = texts[0] if is_plain else messages
    gateway.start()
    try:
        post(f"{gateway.base_url}/v1/chat/completions", {"messages": messages})
        post(f"{gateway.base_url}/v1/responses", {"input": given_input})
    finally:
        gateway.stop()
    chat, responses = [(entry["messages"], entry["last_message"]) for entry in calls.entries]
    assert chat == (len(texts), messages[-1])
    assert responses == ((1, texts[0]) if is_plain else chat)


class SlowCalls(Calls):
    """Calls whose record takes a moment, as a record that goes to a store does."""

    def record(self, entry: Mapping[str, Any]) -> None:
        time.sleep(0.2)
        super().record(entry)


def test_a_call_is_recorded_when_the_agent_has_its_answer(provider):
    calls, turns = SlowCalls(cap=4), Turns()
    gateway = AgentGateway(ModelBinding(provider, "bound", "provider-key", api="openai"), calls, observer=turns)
    gateway.start()
    try:
        # A step reads the record when its agent's request returns: the call must be there, buffered or streamed.
        for count, stream in enumerate([False, True], start=1):
            assert post(f"{gateway.base_url}/v1/chat/completions", {"messages": [], "stream": stream})[0] == 200
            assert (len(calls.entries), len(turns.turns)) == (count, count)
    finally:
        gateway.stop()


@pytest.mark.integration
@pytest.mark.parametrize(
    "header_lines",
    [b"Content-Length: abc\r\n", b"Content-Length: -1\r\n"],
    ids=["non-numeric", "negative"],
)
def test_agent_gateway_rejects_invalid_content_length_with_400(provider, header_lines: bytes) -> None:
    calls, turns = Calls(cap=2), Turns()
    gateway = AgentGateway(ModelBinding(provider, "bound", "provider-key", api="openai"), calls, observer=turns)
    gateway.start()
    try:
        parsed = urlsplit(gateway.base_url)
        with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 0), timeout=30.0) as sock:
            sock.settimeout(30.0)
            sock.sendall(
                f"POST {parsed.path}/v1/chat/completions HTTP/1.1\r\n".encode()
                + b"Host: 127.0.0.1\r\n"
                + header_lines
                + b"\r\n{}"
            )
            response = b""
            while chunk := sock.recv(4096):
                response += chunk
    finally:
        gateway.stop()
    status_line = response.split(b"\r\n", 1)[0]
    assert b" 400 " in status_line, f"unexpected response: {response!r}"
    assert json.loads(response.split(b"\r\n\r\n", 1)[1])["error"]
    assert not calls.entries and not turns.turns


@pytest.mark.property
def test_a_replys_tool_calls_read_the_same_in_every_dialect() -> None:
    chat_stream = "\n".join(
        "data: " + json.dumps(event)
        for event in (
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "write", "arguments": ""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "a.ts",'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "content": "x"}'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 1, "function": {"name": "bash", "arguments": "{}"}}]}}]},
        )
    )
    assert reply_tool_calls(chat_stream + "\ndata: [DONE]") == [
        ("write", '{"path": "a.ts", "content": "x"}'),
        ("bash", "{}"),
    ]
    whole = {"choices": [{"message": {"tool_calls": [{"function": {"name": "read", "arguments": '{"path": "b"}'}}]}}]}
    assert reply_tool_calls(json.dumps(whole)) == [("read", '{"path": "b"}')]
    anthropic = "\n".join(
        "data: " + json.dumps(event)
        for event in (
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "name": "bash"}},
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"comm'},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": 'and": "ls"}'},
            },
        )
    )
    assert reply_tool_calls(anthropic) == [("bash", '{"command": "ls"}')]
    arguments = json.dumps({"command": "echo héllo"}, ensure_ascii=False)
    for cut in range(len(arguments) + 1):
        events = [{"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "name": "bash"}}]
        for part in (arguments[:cut], arguments[cut:]):
            events.append(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": part},
                }
            )
        wire = "\n".join("data: " + json.dumps(event) for event in events)
        assert reply_tool_calls(wire) == [("bash", arguments)]
    done = {
        "type": "response.output_item.done",
        "item": {"type": "function_call", "call_id": "c1", "name": "harness_trial", "arguments": '{"task": "speak"}'},
    }
    assert reply_tool_calls("data: " + json.dumps(done)) == [("harness_trial", '{"task": "speak"}')]
    assert reply_tool_calls('{"choices": [{"message": {"content": "just text"}}]}') == []

    assert tool_summary("write", '{"content": "long", "path": "harness/extensions/speak.ts"}') == (
        "write harness/extensions/speak.ts"
    )
    assert tool_summary("bash", '{"command": "curl -s\\n  https://x"}') == "bash curl -s https://x"
    assert tool_summary("harness_check", "{}") == "harness_check"
    assert tool_summary("odd", "not json") == "odd not json"

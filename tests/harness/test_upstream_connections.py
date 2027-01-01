"""The gateway and the capture proxies send the calls of an agent on one connection to their upstream.

A relay without a pool opens a connection for each call. Each of the three servers holds an ``UpstreamPool``, hands
it to its relays, and closes the connections that wait when it stops.
"""

from __future__ import annotations

import contextlib
import gc
import http.client
import json
import socket
import threading
import urllib.request
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest
import reef_client.upstream
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.relay import Relay
from reef.harness import capture
from reef.harness.capture import CaptureProxy, SharedCaptureProxy
from reef.harness.gateway import AgentGateway, ModelCalls
from reef.harness.runs.model_binding import ModelBinding
from tests.support.polling import became_true

COMPLETION = {"id": "c1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}]}
EVENT = {"id": "c1", "choices": [{"index": 0, "delta": {"content": "hi"}}]}


class Upstream(BaseHTTPRequestHandler):
    """Counts the connections that reach it; a stream for a request with ``stream``, else a completion."""

    protocol_version = "HTTP/1.1"
    # BaseHTTPRequestHandler sends headers and body in separate writes; disable Nagle so macOS without TCP_QUICKACK
    # does not stall 40 ms per kept HTTP request when the fixture enables pooling below.
    disable_nagle_algorithm = True
    connections: ClassVar[int] = 0
    requests: ClassVar[int] = 0

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def setup(self) -> None:
        super().setup()
        Upstream.connections += 1

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        Upstream.requests += 1
        if request.get("stream"):
            body = f"data: {json.dumps(EVENT)}\n\ndata: [DONE]\n\n".encode()
            kind = "text/event-stream"
        else:
            body = json.dumps(COMPLETION).encode()
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("x-reef-agent-record-id", f"rec-{Upstream.requests}")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # keeps("http") is False without TCP_QUICKACK (e.g. macOS) to avoid delayed-ACK stalls against two-write
    # http.server stubs; enable it only there so Linux still exercises the production keeps() decision.
    if reef_client.upstream.QUICK_ACK is None:
        monkeypatch.setattr(reef_client.upstream, "keeps", lambda scheme: True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Upstream.connections = 0
    Upstream.requests = 0
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


class Calls(ModelCalls):
    def spend(self) -> None:
        pass

    def record(self, entry: Mapping[str, Any]) -> None:
        pass

    def note(self, kind: str, text: str, *, failed: bool = False) -> None:
        pass


def post(url: str, payload: Mapping[str, Any], headers: Mapping[str, str] | None = None) -> int:
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        response.read()
        return int(response.status)


def ask_five(url: str, headers: Mapping[str, str] | None = None) -> None:
    """Three completions and two streams, each on a connection of its own to the server under test."""
    for stream in (False, True, False, True, False):
        assert post(url, {"model": "m", "messages": [], "stream": stream}, headers) == 200


def test_the_gateway_sends_its_calls_on_one_connection_and_closes_it_when_it_stops(upstream: str) -> None:
    gateway = AgentGateway(ModelBinding(upstream, "bound", "key", api="openai"), Calls())
    gateway.start()
    try:
        ask_five(f"{gateway.base_url}/v1/chat/completions")
        assert (Upstream.requests, Upstream.connections) == (5, 1)
        first = gateway.pool
        kept = first.waiting[0][2]
    finally:
        gateway.stop()
    assert kept.sock is None and len(first) == 0
    # The pool stays closed after the stop: a request that still ran then would leave no connection in it.
    assert gateway.pool is first and first.closed
    # A gateway that starts again keeps connections again, in a new pool.
    gateway.start()
    try:
        assert gateway.pool is not first
        ask_five(f"{gateway.base_url}/v1/chat/completions")
        assert (Upstream.requests, Upstream.connections) == (10, 2)
    finally:
        gateway.stop()


@pytest.mark.parametrize("server", ["shared proxy", "gateway", "relay in a sandbox", "relay tunnel"])
def test_a_connection_of_an_agent_sends_each_write_of_a_reply_at_once(server: str) -> None:
    """These servers keep an agent's connection and write a reply in two parts or more. With Nagle's algorithm on, a
    part waits for the agent's acknowledgement of the part before it, which an agent that waits for the reply delays
    by about 40 ms: a call through a relay in a sandbox took 86 ms on one machine, and 1.4 ms without it."""
    handler = {
        "shared proxy": lambda: SharedCaptureProxy().build_shared_handler(),
        "gateway": lambda: AgentGateway(
            ModelBinding("http://127.0.0.1:1", "bound", "key", api="openai"), Calls()
        ).handler_class(),
        "relay in a sandbox": lambda: Relay("secret").local_handler(),
        "relay tunnel": lambda: Relay("secret").tunnel_handler(),
    }[server]()
    no_delay: list[int] = []

    def setup(self: BaseHTTPRequestHandler) -> None:
        handler.setup(self)
        no_delay.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

    listening = ThreadingHTTPServer(("127.0.0.1", 0), type("Seen", (handler,), {"setup": setup}))
    listening.daemon_threads = True
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(listening.server_address[:2]):
            assert became_true(lambda: bool(no_delay))
    finally:
        listening.shutdown()
        listening.server_close()
    assert no_delay[0] != 0


def test_the_shared_proxy_sends_the_calls_of_every_trial_on_one_connection(upstream: str) -> None:
    proxy = SharedCaptureProxy()
    proxy.start()
    try:
        paths = [proxy.register_trial(name, upstream=upstream, scenario="s") for name in ("t1", "t2")]
        for path in paths:
            ask_five(f"http://127.0.0.1:{proxy.port}{path}/v1/chat/completions")
        assert (Upstream.requests, Upstream.connections) == (10, 1)
        # Each trial still has its own calls, each with the receipt of its own answer.
        receipts = [[turn["receipt"] for turn in proxy.unregister_trial(name)] for name in ("t1", "t2")]
        assert receipts == [[f"rec-{n}" for n in range(1, 6)], [f"rec-{n}" for n in range(6, 11)]]
        first = proxy.pool
        kept = first.waiting[0][2]
    finally:
        proxy.stop()
    assert kept.sock is None and len(first) == 0
    assert proxy.pool is first and first.closed  # closed until the next start, for a request that still ran
    proxy.start()
    try:
        assert proxy.pool is not first
        path = proxy.register_trial("t1", upstream=upstream, scenario="s")
        ask_five(f"http://127.0.0.1:{proxy.port}{path}/v1/chat/completions")
        assert Upstream.connections == 2
    finally:
        proxy.stop()


@settings(deadline=None, max_examples=5)
@given(st.integers(1, 65535), st.lists(st.text("abc", min_size=1, max_size=5), max_size=3))
def test_capture_keeps_its_upstream_state_through_garbage_collection(port, parts):
    # A class namespace can outlive its class. Collect after vars returns and before the lookup,
    # the same point at which a collection during proxy startup used to clear the handler's state.
    class CollectBeforeRead:
        def __init__(self, handler):
            self.namespace = vars(handler)

        def __getitem__(self, key):
            gc.collect()
            return self.namespace[key]

    root = "/".join([f"http://127.0.0.1:{port}", *parts])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(capture, "vars", CollectBeforeRead, raising=False)
        proxy = CaptureProxy(root + "/", "s")
    assert proxy.handler.state is proxy.serve_state
    assert proxy.serve_state.upstream_root == root
    assert proxy.serve_state.store is proxy.store
    assert proxy.serve_state.config is proxy.config


def test_the_proxy_of_one_rollout_closes_its_kept_connection_when_it_stops(upstream: str) -> None:
    proxy = CaptureProxy(upstream, "s")
    key = {"Authorization": f"Bearer {proxy.api_key}"}
    proxy.start()
    try:
        ask_five(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", key)
        assert (Upstream.requests, Upstream.connections) == (5, 1)
        first = proxy.serve_state.pool
        assert first is not None
        kept = first.waiting[0][2]
    finally:
        proxy.stop()
    assert kept.sock is None and len(first) == 0
    proxy.start()
    try:
        ask_five(f"http://127.0.0.1:{proxy.port}/v1/chat/completions", key)
        assert (Upstream.requests, Upstream.connections) == (10, 2)
        assert len(proxy.drain()) == 10
    finally:
        proxy.stop()


def kept_alive(port: int) -> http.client.HTTPConnection:
    """A connection of an agent that stays open between its calls, as an agent's client keeps it."""
    return http.client.HTTPConnection("127.0.0.1", port, timeout=10)


def call_on(connection: http.client.HTTPConnection, path: str, headers: Mapping[str, str] | None = None) -> int:
    body = json.dumps({"model": "m", "messages": []})
    connection.request("POST", path, body=body, headers={"Content-Type": "application/json", **(headers or {})})
    response = connection.getresponse()
    response.read()
    return response.status


def test_a_call_that_arrives_after_the_gateway_stopped_leaves_no_connection_behind(upstream: str) -> None:
    """A stop does not end the thread of an agent's open connection, so one more call can come through it. The call
    is answered, and its upstream connection is closed: nothing would ever close one that waited in a pool."""
    gateway = AgentGateway(ModelBinding(upstream, "bound", "key", api="openai"), Calls())
    gateway.start()
    path = f"/t/{gateway.token}/v1/chat/completions"
    # The agent's connection stays open over the stop, and is closed whatever the test finds.
    with contextlib.closing(kept_alive(gateway.port)) as agent:
        try:
            assert call_on(agent, path) == 200
            pool = gateway.pool
            assert len(pool) == 1
        finally:
            gateway.stop()
        assert len(pool) == 0
        assert call_on(agent, path) == 200
        assert len(pool) == 0 and gateway.pool is pool
        assert (Upstream.requests, Upstream.connections) == (2, 2)


def test_a_call_that_arrives_after_the_shared_proxy_stopped_leaves_no_connection_behind(upstream: str) -> None:
    proxy = SharedCaptureProxy()
    proxy.start()
    path = proxy.register_trial("t1", upstream=upstream, scenario="s") + "/v1/chat/completions"
    with contextlib.closing(kept_alive(proxy.port)) as agent:
        try:
            assert call_on(agent, path) == 200
            pool = proxy.pool
            assert len(pool) == 1
        finally:
            proxy.stop()
        assert len(pool) == 0
        assert call_on(agent, path) == 200
        assert len(pool) == 0 and proxy.pool is pool


def test_a_call_that_arrives_after_the_proxy_of_a_rollout_stopped_leaves_no_connection_behind(upstream: str) -> None:
    proxy = CaptureProxy(upstream, "s")
    key = {"Authorization": f"Bearer {proxy.api_key}"}
    proxy.start()
    with contextlib.closing(kept_alive(proxy.port)) as agent:
        try:
            assert call_on(agent, "/v1/chat/completions", key) == 200
            pool = proxy.serve_state.pool
            assert pool is not None and len(pool) == 1
        finally:
            proxy.stop()
        assert len(pool) == 0
        assert call_on(agent, "/v1/chat/completions", key) == 200
        assert len(pool) == 0 and proxy.serve_state.pool is pool

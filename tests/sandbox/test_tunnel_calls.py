"""Calls through the sandbox tunnel that are open at the same time, and calls whose process leaves."""

import http.client
import socket
import threading
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox import relay as relay_module
from reef.execution.sandbox import tunnel as tunnel_module
from reef.execution.sandbox.relay import Relay, has_left
from tests.support.polling import wait_until
from tests.support.relay_tunnel import relayed


class Engine:
    """A model server whose calls stay open until ``release``. ``running`` and ``cut`` name the paths of the calls that
    are open now, and of those whose client went away."""

    def __init__(self) -> None:
        self.running: set[str] = set()
        self.cut: set[str] = set()
        self.release = threading.Event()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                engine.running.add(self.path)
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"piece")
                while not engine.release.wait(0.01):
                    if has_left(self.connection):
                        engine.cut.add(self.path)
                        break
                else:
                    if not self.path.startswith("/stream"):
                        self.send_response(200)
                        self.end_headers()
                    self.wfile.write(b"done")
                self.close_connection = True
                engine.running.discard(self.path)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.handler = Handler


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["/whole", "/stream"]), st.booleans()), min_size=1, max_size=20))
@example([("/whole", False)] * 16)
@example([("/whole", True), ("/stream", True), ("/whole", False)])
def test_each_call_reaches_the_engine_and_ends_there_when_its_process_leaves(calls):
    """More calls than pollers are open at once. Some processes leave before or within the answer."""
    engine = Engine()
    with patch.object(relay_module, "LEFT_CHECK_SECONDS", 0.02), relayed(engine.handler) as (port, pump):
        connections = {}
        for number, (kind, _) in enumerate(calls):
            path = f"{kind}/{number}"
            connections[path] = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            connections[path].request("GET", path)
        try:
            wait_until(lambda: engine.running == set(connections), message="a call waits for another to end")
            leaving = {path for path, (_, leaves) in zip(connections, calls, strict=True) if leaves}
            for path in leaving:
                connections[path].close()
            wait_until(lambda: engine.cut == leaving, message="a call goes on without its process")
            assert engine.running == set(connections) - leaving
            engine.release.set()
            for path in set(connections) - leaving:
                body = connections[path].getresponse().read()
                assert body == (b"piecedone" if path.startswith("/stream") else b"done")
            wait_until(lambda: not pump.active)
        finally:
            engine.release.set()
            for connection in connections.values():
                connection.close()


def test_the_open_calls_of_a_sandbox_have_a_bound(monkeypatch):
    """The sandbox chooses how many calls it makes, and each holds connections of the Reef host."""
    monkeypatch.setattr(tunnel_module, "MAX_OPEN_CALLS", 10)
    engine = Engine()
    with relayed(engine.handler) as (port, pump):
        connections = [http.client.HTTPConnection("127.0.0.1", port, timeout=30) for _ in range(14)]
        for number, connection in enumerate(connections):
            connection.request("GET", f"/whole/{number}")
        wait_until(lambda: len(engine.running) == 10)
        assert pump.room.locked() and len(pump.active) == 10
        engine.release.set()
        assert [connection.getresponse().read() for connection in connections] == [b"done"] * 14
        for connection in connections:
            connection.close()


def test_a_poller_learns_of_a_departure_only_when_it_asks():
    """The bridge of a Harbor run polls the same relay and knows only requests."""
    relay = Relay("secret")
    for asks in (False, True):
        pending = relay.enqueue("GET", "/", {}, b"")
        assert relay.take(departures=asks)["id"] == pending.id
        relay.close(pending, left=True)
        assert relay.departed == ([pending.id] if asks else [])
    assert relay.take(departures=True) == {"departed": [pending.id]}
    never_taken = relay.enqueue("GET", "/", {}, b"")
    relay.close(never_taken, left=True)
    assert not relay.departed and not relay.waiting


def test_a_departure_before_its_request_keeps_the_call_from_starting():
    """Two polls are open, so the relay's messages can overtake each other."""
    engine = Engine()
    with relayed(engine.handler) as (_, pump):
        started = []

        def deliver() -> None:
            pump.take_message(None, None, {"departed": ["late"]})
            started.append(pump.take_message(None, None, {"id": "late"}))

        pump.loop.call_soon_threadsafe(deliver)
        wait_until(lambda: started == [None])


def test_a_connection_reset_counts_as_a_departure():
    near, far = socket.socketpair()
    with near:
        assert not has_left(near)
        far.sendall(b"next request")
        assert not has_left(near)
        near.recv(64)
        far.close()
        assert has_left(near)

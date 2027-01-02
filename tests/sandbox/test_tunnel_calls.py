"""Calls through the sandbox tunnel that are open at the same time, and calls whose process leaves."""

import fcntl
import http.client
import resource
import socket
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox import relay as relay_module
from reef.execution.sandbox import tunnel as tunnel_module
from reef.execution.sandbox.relay import CallServer, Relay, has_left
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


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 100))
@example(100)
def test_every_connection_waits_for_a_server_that_is_busy(count):
    """The kernel drops or resets a connection that finds the queue of the server full, and its reply is lost."""
    with CallServer(("127.0.0.1", 0), Engine().handler) as server:
        # The server accepts nothing yet.
        connections = [socket.create_connection(server.server_address, timeout=5) for _ in range(count)]
        accepted = [server.get_request()[0] for _ in connections]
        assert len({connection.getpeername() for connection in accepted}) == count
        for connection in connections + accepted:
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


def test_a_process_that_leaves_frees_its_place_when_every_place_is_taken(monkeypatch):
    """The calls of a sandbox that timed out can hold all places. The next ones must not wait for the engine."""
    monkeypatch.setattr(tunnel_module, "MAX_OPEN_CALLS", 10)
    monkeypatch.setattr(relay_module, "LEFT_CHECK_SECONDS", 0.02)
    engine = Engine()
    with relayed(engine.handler) as (port, _):
        left = [http.client.HTTPConnection("127.0.0.1", port, timeout=30) for _ in range(10)]
        for number, connection in enumerate(left):
            connection.request("GET", f"/whole/{number}")
        wait_until(lambda: len(engine.running) == 10)
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=30)) as waiting:
            waiting.request("GET", "/whole/next")
            for connection in left:
                connection.close()
            wait_until(lambda: engine.running == {"/whole/next"})
            engine.release.set()
            assert waiting.getresponse().read() == b"done"


def test_the_relay_tells_each_departure_until_the_pump_knows_it(monkeypatch):
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.01)
    relay = Relay("secret")
    left = []
    for _ in range(2):
        # The first process leaves before the pump asked for departures at all.
        pending = relay.enqueue("GET", "/", {}, b"")
        assert relay.take()["id"] == pending.id
        relay.close(pending, left=True)
        left.append(pending.id)
        # The pump did not get the first answer, so its next request names the same count.
        for _ in range(2):
            known = len(left) - 1
            assert relay.take_departed(known) == {"departed": left[known:], "count": len(left)}
    assert relay.take_departed(2) is None
    never_taken = relay.enqueue("GET", "/", {}, b"")
    relay.close(never_taken, left=True)
    assert not relay.departed and not relay.waiting


def test_a_departure_before_its_request_keeps_the_call_from_starting():
    """The pump asks for both at once, so the answers can overtake each other."""
    engine = Engine()
    with relayed(engine.handler) as (_, pump):
        started = []

        def deliver() -> None:
            pump.end_departed(["late"])
            started.append(pump.start_call(None, None, {"id": "late"}))

        pump.loop.call_soon_threadsafe(deliver)
        wait_until(lambda: started == [None])

        def depart_before_the_first_step() -> None:
            call = pump.start_call(None, None, {"id": "early"})
            pump.end_departed(["early"])
            call.add_done_callback(lambda _: started.append(call.cancelled()))

        pump.loop.call_soon_threadsafe(depart_before_the_first_step)
        wait_until(lambda: started == [None, True])
        assert not pump.active


def test_a_connection_reset_counts_as_a_departure():
    near, far = socket.socketpair()
    with near:
        assert not has_left(near)
        far.sendall(b"next request")
        assert not has_left(near)
        near.recv(64)
        far.close()
        assert has_left(near)


def test_a_waiting_process_is_seen_on_a_descriptor_beyond_the_range_of_select():
    near, far = socket.socketpair()
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard <= 1100:
        pytest.skip("this host allows no descriptor above 1100")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1101), hard))
    try:
        with near, far, socket.socket(fileno=fcntl.fcntl(near, fcntl.F_DUPFD_CLOEXEC, 1100)) as high:
            assert high.fileno() >= 1100 and not has_left(high)
            far.close()
            assert has_left(high)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

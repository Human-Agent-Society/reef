"""The E2B executor's tunnel and file copies, run locally: the relay as the sandbox runs it, a pump as Reef does."""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import io
import json
import re
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from reef.execution.sandbox import relay as relay_module
from reef.execution.sandbox import remote as remote_module
from reef.execution.sandbox.e2b.executor import TRAFFIC_ACCESS_TOKEN_HEADER, E2BExecutor, E2BSession, template_alias
from reef.execution.sandbox.process import (
    ProcessOutcome,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.relay import Relay
from reef.execution.sandbox.remote import RELAY_SCRIPT, TunnelPump, pack, remote_command, remote_root, unpack


@pytest.mark.unit
@pytest.mark.parametrize("disconnects", [1, 3])
def test_command_disconnect_reconnects_without_starting_the_command_again(tmp_path, monkeypatch, disconnects):
    pytest.importorskip("e2b")
    rpc = pytest.importorskip("connectrpc.errors")
    from connectrpc.code import Code

    sandbox = Mock()
    command = sandbox.commands.run.return_value
    command.pid = 42
    failure = rpc.ConnectError(Code.INTERNAL, "peer closed connection without sending TLS close_notify")
    command.wait.side_effect = failure
    resumed = sandbox.commands.connect.return_value
    resumed.pid = 42
    if disconnects == 1:
        resumed.wait.return_value = SimpleNamespace(exit_code=0, stdout="complete output", stderr="")
    else:
        resumed.wait.side_effect = failure
    pushed, pulled = [], []
    with closing(E2BSession(sandbox)) as session:
        monkeypatch.setattr(session, "push", pushed.append)
        monkeypatch.setattr(session, "pull", pulled.append)
        if disconnects == 1:
            outcome = session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)
            assert outcome == ProcessOutcome(0, "complete output", "")
        else:
            with pytest.raises(ProgramLaunchError, match="connection"):
                session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)
            sandbox.commands.kill.assert_called_once_with(42)
    sandbox.commands.run.assert_called_once()
    assert sandbox.commands.run.call_args.kwargs["background"] is True
    assert sandbox.commands.connect.call_count == min(disconnects, 2)
    for call in sandbox.commands.connect.call_args_list:
        assert call.args == (42,)
        assert 0 < call.kwargs["timeout"] < 60
    assert pushed == pulled == [tmp_path]


@pytest.mark.unit
def test_command_timeout_kills_the_process_before_copying_its_files(tmp_path, monkeypatch):
    e2b = pytest.importorskip("e2b")
    sandbox = Mock()
    command = sandbox.commands.run.return_value
    command.pid = 42
    command.wait.side_effect = e2b.TimeoutException("deadline exceeded")
    pulled = []

    def pull(root):
        sandbox.commands.kill.assert_called_once_with(42)
        pulled.append(root)

    with closing(E2BSession(sandbox)) as session:
        monkeypatch.setattr(session, "push", lambda root: None)
        monkeypatch.setattr(session, "pull", pull)
        with pytest.raises(ProgramTimeoutError):
            session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)
    assert pulled == [tmp_path]
    sandbox.commands.connect.assert_not_called()


@pytest.mark.unit
def test_reconnecting_does_not_extend_the_command_deadline(tmp_path, monkeypatch):
    pytest.importorskip("e2b")
    rpc = pytest.importorskip("connectrpc.errors")
    from connectrpc.code import Code

    import reef.execution.sandbox.e2b.executor as executor

    monkeypatch.setattr(executor, "time", SimpleNamespace(monotonic=Mock(side_effect=[0.0, 61.0])))
    sandbox = Mock()
    process = sandbox.commands.run.return_value
    process.pid = 42
    process.wait.side_effect = rpc.ConnectError(Code.INTERNAL, "connection interrupted")
    with closing(E2BSession(sandbox)) as session:
        monkeypatch.setattr(session, "push", lambda root: None)
        monkeypatch.setattr(session, "pull", lambda root: None)
        with pytest.raises(ProgramTimeoutError):
            session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)
    sandbox.commands.connect.assert_not_called()
    sandbox.commands.kill.assert_called_once_with(42)


class Gateway:
    """The Reef-side port the tunnel reaches: a JSON answer, a stream held open between pieces, and a request that
    waits for another to arrive, as a trial waits on the model calls it makes. ``received`` holds the headers of each
    request, with lowercase names."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.waiting = threading.Event()
        self.arrived = threading.Event()
        self.received: list[dict[str, str]] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                gateway.received.append({name.lower(): value for name, value in self.headers.items()})
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/echo":
                    data = json.dumps({"body": json.loads(body), "auth": self.headers.get("Authorization")}).encode()
                    self.send_response(201)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for piece in (b"data: one\n\n", b"data: two\n\n"):
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                        self.wfile.flush()
                        gateway.release.wait(10)  # the client reads the first piece before the second exists
                    self.wfile.write(b"0\r\n\r\n")
                elif self.path == "/wait":
                    gateway.waiting.set()
                    ok = gateway.arrived.wait(10)
                    data = b"waited" if ok else b"alone"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path == "/arrive":
                    gateway.arrived.set()
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/padded":
                    # A head longer than the relay takes, then body bytes at once.
                    self.send_response(200)
                    self.send_header("X-Pad", "x" * 4096)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for _ in range(64):
                        self.wfile.write(b"4000\r\n%s\r\n" % (b"y" * 0x4000))
                    self.wfile.write(b"0\r\n\r\n")
                elif self.path == "/large":
                    # More than the socket buffers between the pump and the relay hold.
                    self.send_response(200)
                    self.send_header("Content-Length", str(64 * 1024 * 1024))
                    self.end_headers()
                    piece = b"z" * (1024 * 1024)
                    with contextlib.suppress(OSError):
                        for _ in range(64):
                            self.wfile.write(piece)
                elif self.path == "/broken":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"b\r\ndata: one\n\n\r\n")
                    self.wfile.flush()
                    # The pump reads the first piece before the connection ends.
                    gateway.release.wait(10)
                    self.close_connection = True
                elif self.path == "/broken-before-body":
                    # A success head, then the connection ends before any body byte.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.flush()
                    self.close_connection = True

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = int(self.server.server_address[1])

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def tunnel(tmp_path: Path):
    """A gateway, the relay in front of it on another port, and a pump between them."""
    gateway = Gateway()
    secret_file = tmp_path / "secret"
    secret_file.write_text("s3cret")
    relay = subprocess.Popen(
        [
            sys.executable,
            str(RELAY_SCRIPT),
            "--port",
            "0",
            "--tunnel-port",
            "0",
            "--tunnel-host",
            "127.0.0.1",
            "--secret-file",
            str(secret_file),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    # The relay binds both ports before it names them, so no other process can take them.
    assert relay.stdout is not None
    ready = re.fullmatch(r"relay ready port=(\d+) tunnel-port=(\d+)", relay.stdout.readline().strip())
    assert ready is not None
    local_port, tunnel_port = int(ready[1]), int(ready[2])
    assert 0 not in (local_port, tunnel_port) and local_port != tunnel_port
    pump = TunnelPump(f"http://127.0.0.1:{tunnel_port}", "s3cret", gateway.port, pollers=3)
    pump.start(timeout=10)
    try:
        yield gateway, local_port, tunnel_port
    finally:
        gateway.release.set()
        pump.stop()
        relay.kill()
        relay.wait()
        gateway.close()


def post(url: str, body: dict, headers: dict | None = None) -> urllib.request.Request:
    return urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **(headers or {})}
    )


def serve(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    """``handler`` on a free loopback port, served on a daemon thread."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@contextmanager
def connected(
    relay: Relay,
    tunnel_handler: type[BaseHTTPRequestHandler],
    *,
    pollers: int = 1,
    tunnel_headers: Mapping[str, str] | None = None,
) -> Iterator[tuple[Gateway, str]]:
    """A gateway behind ``relay`` in this process, with ``tunnel_handler`` on the side of the started pump: the
    gateway, and the address that a process of the sandbox calls."""
    gateway = Gateway()
    local_server, tunnel_server = serve(relay.local_handler()), serve(tunnel_handler)
    pump = TunnelPump(
        f"http://127.0.0.1:{tunnel_server.server_port}",
        "test-secret",
        gateway.port,
        pollers=pollers,
        tunnel_headers=tunnel_headers,
    )
    try:
        pump.start(timeout=10)
        assert pump.failure is None
        yield gateway, f"http://127.0.0.1:{local_server.server_port}"
    finally:
        gateway.release.set()
        pump.stop()
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()
        gateway.close()


#: The traffic access token of a private sandbox in these tests.
TRAFFIC_TOKEN = "traffic-token"


@pytest.mark.unit
def test_a_request_inside_the_sandbox_reaches_the_reef_port_and_its_answer_streams_back(tunnel) -> None:
    gateway, local_port, _ = tunnel
    request = post(f"http://127.0.0.1:{local_port}/echo", {"x": 1}, {"Authorization": "Bearer inside"})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 201 and response.headers["Content-Type"] == "application/json"
        assert json.loads(response.read()) == {"body": {"x": 1}, "auth": "Bearer inside"}

    # A stream arrives piece by piece: the first is read while the gateway still holds the second back.
    with urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/stream", {}), timeout=10) as response:
        assert response.readline() == b"data: one\n"
        gateway.release.set()
        assert response.read() == b"\ndata: two\n\n"

    # A request that waits on another does not hold up the tunnel: a trial waits on the model calls it makes.
    waited: list[bytes] = []
    waiter = threading.Thread(
        target=lambda: waited.append(
            urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/wait", {}), timeout=15).read()
        )
    )
    waiter.start()
    assert gateway.waiting.wait(10)
    urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/arrive", {}), timeout=10).read()
    waiter.join(15)
    assert waited == [b"waited"]


@pytest.mark.unit
@pytest.mark.parametrize("target_form", ["@127.0.0.1:{port}/collect", "http://127.0.0.1:{port}/collect", "*"])
def test_a_request_target_that_is_not_a_path_never_leaves_the_reef_port(tunnel, target_form: str) -> None:
    """The sandbox chooses the request target. ``@host/`` after the Reef port's address would name another host, so
    the pump answers 400 and sends nothing."""
    _, local_port, _ = tunnel
    reached: list[str] = []

    class Other(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            reached.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    other = serve(Other)
    connection = http.client.HTTPConnection("127.0.0.1", local_port, timeout=10)
    connection.putrequest("GET", target_form.format(port=other.server_port))
    connection.endheaders()
    response = connection.getresponse()
    assert response.status == 400 and b"is not a path of the Reef host's port" in response.read()
    connection.close()
    other.shutdown()
    assert reached == []


@pytest.mark.unit
def test_the_tunnel_answers_no_one_without_the_secret(tunnel) -> None:
    _, _, tunnel_port = tunnel
    for secret in (None, "wrong"):
        headers = {} if secret is None else {"x-relay-secret": secret}
        request = urllib.request.Request(f"http://127.0.0.1:{tunnel_port}/next", headers=headers)
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=5)
        assert refused.value.code == 403


@pytest.mark.unit
def test_an_interrupted_upstream_stream_is_not_reported_as_complete(tunnel) -> None:
    gateway, local_port, _ = tunnel
    with (
        urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/broken", {}), timeout=10) as response,
        pytest.raises(http.client.IncompleteRead),
    ):
        assert response.status == 200
        gateway.release.set()
        response.read()


@pytest.mark.unit
def test_an_upstream_that_fails_before_its_first_body_byte_reaches_the_caller_as_a_502(tunnel) -> None:
    """The pump sends the upstream's status only with the first body byte, so a body that fails before it starts
    does not reach the caller as a success."""
    _, local_port, _ = tunnel
    with pytest.raises(urllib.error.HTTPError) as failed:
        urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/broken-before-body", {}), timeout=10)
    assert failed.value.code == 502


@pytest.mark.unit
def test_a_request_that_expires_before_polling_releases_its_body(monkeypatch) -> None:
    monkeypatch.setattr(relay_module, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.05)
    relay = Relay("test-secret")
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    try:
        request = post(f"http://127.0.0.1:{local_server.server_port}/model", {"prompt": "x" * 65536})
        with pytest.raises(urllib.error.HTTPError) as expired:
            urllib.request.urlopen(request, timeout=5)
        assert expired.value.code == 504
        assert not relay.open
        assert not relay.waiting

        poll = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/next", headers={"x-relay-secret": "test-secret"}
        )
        with urllib.request.urlopen(poll, timeout=5) as response:
            assert response.status == 204
    finally:
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


@pytest.mark.unit
def test_a_poller_that_leaves_before_its_answer_ends_the_poll_without_a_traceback(monkeypatch, capfd) -> None:
    # A pump that stops leaves its long polls open. A traceback for each of them would reach the relay's log, or
    # the error output of another test in the process that served this relay.
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.2)
    relay = Relay("test-secret")
    polling = threading.Event()
    take = relay.take

    def noted_take() -> dict[str, str | dict[str, str]] | None:
        polling.set()
        return take()

    monkeypatch.setattr(relay, "take", noted_take)
    tunnel_server = ThreadingHTTPServer(("127.0.0.1", 0), relay.tunnel_handler())
    # The close of the server then waits for the thread of the poll.
    tunnel_server.daemon_threads = False
    threading.Thread(target=tunnel_server.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port)) as poller:
            poller.sendall(b"GET /next HTTP/1.1\r\nHost: relay\r\nx-relay-secret: test-secret\r\n\r\n")
            # The poll runs before the server stops, so its answer is what the test checks.
            assert polling.wait(5), "the relay did not take the poll"
            # Close with a reset, so that the answer at the end of the poll finds the connection gone.
            poller.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        tunnel_server.shutdown()
        tunnel_server.server_close()
    assert "Traceback" not in capfd.readouterr().err


@pytest.mark.unit
def test_a_lost_reply_acknowledgement_does_not_duplicate_stream_content() -> None:
    relay = Relay("test-secret")
    handler = relay.tunnel_handler()
    lost: list[int] = []
    reply_statuses: list[int] = []
    answered_again = threading.Event()

    class LoseAcknowledgement(handler):
        def answer(self, status: int, body: bytes = b"") -> None:
            if self.path.startswith("/reply/"):
                reply_statuses.append(status)
                if len(reply_statuses) == 2:
                    answered_again.set()
                if status == 200 and not lost:
                    lost.append(status)
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
            super().answer(status, body)

    with connected(relay, LoseAcknowledgement) as (gateway, local_url):
        gateway.release.set()
        with urllib.request.urlopen(post(f"{local_url}/stream", {}), timeout=10) as response:
            assert response.read() == b"data: one\n\ndata: two\n\n"
        # The whole reply goes in one POST, so the pump never sends a piece again after a lost acknowledgement. Its
        # buffered 502 gets a 410, because the relay already took the head.
        assert answered_again.wait(10)
        assert len(lost) == 1
        assert reply_statuses == [200, 410]


@pytest.mark.unit
def test_a_request_whose_handout_was_lost_goes_out_again_and_reaches_the_gateway_once(monkeypatch) -> None:
    # The pump's first poll loses the answer that carried the request, as a failed sandbox exchange does.
    monkeypatch.setattr(relay_module, "REOFFER_SECONDS", 0.3)
    relay = Relay("test-secret")
    lost: list[str] = []

    class LoseHandout(relay.tunnel_handler()):
        def answer(self, status: int, body: bytes = b"") -> None:
            if self.path == "/next" and status == 200 and not lost:
                lost.append(json.loads(body)["id"])
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            super().answer(status, body)

    with connected(relay, LoseHandout, pollers=2) as (gateway, local_url):
        with urllib.request.urlopen(post(f"{local_url}/echo", {"x": 1}), timeout=10) as response:
            assert response.status == 201 and json.loads(response.read())["body"] == {"x": 1}
        assert len(lost) == 1
        assert len(gateway.received) == 1


@pytest.mark.unit
def test_a_slow_answer_goes_out_again_but_reaches_the_gateway_once(monkeypatch) -> None:
    monkeypatch.setattr(relay_module, "REOFFER_SECONDS", 0.1)
    relay = Relay("test-secret")
    waited: list[bytes] = []
    with connected(relay, relay.tunnel_handler(), pollers=3) as (gateway, local_url):
        waiter = threading.Thread(
            target=lambda: waited.append(urllib.request.urlopen(post(f"{local_url}/wait", {}), timeout=10).read())
        )
        waiter.start()
        assert gateway.waiting.wait(10)
        # The relay gives the unanswered request out again several times while the gateway holds it.
        threading.Event().wait(0.6)
        urllib.request.urlopen(post(f"{local_url}/arrive", {}), timeout=10).read()
        waiter.join(10)
        assert waited == [b"waited"]
        assert len(gateway.received) == 2
        assert not relay.given and not relay.waiting


@pytest.mark.unit
def test_a_relay_that_answers_after_a_refused_poll_starts_the_pump() -> None:
    # The sandbox is reachable a moment before its relay listens, and E2B answers that first poll with 502.
    relay = Relay("test-secret")
    refused: list[str] = []

    class RefuseFirstReady(relay.tunnel_handler()):
        def answer(self, status: int, body: bytes = b"") -> None:
            if self.path == "/ready" and not refused:
                refused.append(self.path)
                status = 502
            super().answer(status, body)

    with connected(relay, RefuseFirstReady):
        assert refused == ["/ready"]


@pytest.mark.unit
def test_a_private_port_gets_the_token_on_each_relay_request_and_the_reef_port_never_does() -> None:
    # The relay behind a private E2B port: the provider refuses a request without the sandbox's token.
    relay = Relay("test-secret")
    seen: list[tuple[str, str | None, str | None]] = []

    class PrivatePort(relay.tunnel_handler()):
        def allowed(self) -> bool:
            token = self.headers.get(TRAFFIC_ACCESS_TOKEN_HEADER)
            seen.append((self.path.split("/")[1], token, self.headers.get("x-relay-secret")))
            if token != TRAFFIC_TOKEN:
                self.answer(403)
                return False
            return super().allowed()

    tunnel_headers = {TRAFFIC_ACCESS_TOKEN_HEADER: TRAFFIC_TOKEN}
    with connected(relay, PrivatePort, tunnel_headers=tunnel_headers) as (gateway, local_url):
        request = post(f"{local_url}/echo", {"x": 1}, {"Authorization": "Bearer in"})
        with urllib.request.urlopen(request, timeout=10) as response:
            assert json.loads(response.read()) == {"body": {"x": 1}, "auth": "Bearer in"}
    assert {path for path, _, _ in seen} == {"ready", "next", "reply"}
    assert all(token == TRAFFIC_TOKEN and secret == "test-secret" for _, token, secret in seen)
    # The Reef port gets the process's request only: neither the provider's token nor the relay's secret.
    (received,) = gateway.received
    assert received["authorization"] == "Bearer in"
    assert TRAFFIC_ACCESS_TOKEN_HEADER not in received and "x-relay-secret" not in received


@pytest.mark.unit
@pytest.mark.parametrize("redirected_path", ["ready", "next", "reply"])
def test_a_relay_request_never_follows_a_redirect(redirected_path: str) -> None:
    """A redirect from the relay's address fails the one request it answers. Neither the provider's token nor the
    relay's secret reaches the redirect's target, and an answer the relay did not take never counts as delivered."""
    relay = Relay("test-secret")
    redirected: list[str] = []
    stolen: list[dict[str, str]] = []

    class Target(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def collect(self) -> None:
            stolen.append(dict(self.headers.items()))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            self.collect()

        def do_POST(self) -> None:
            self.collect()

        def log_message(self, *args) -> None:
            pass

    target = serve(Target)

    class RedirectOnce(relay.tunnel_handler()):
        def allowed(self) -> bool:
            if self.path.split("/")[1] != redirected_path or redirected:
                return super().allowed()
            redirected.append(self.path)
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                while True:
                    size = int(self.rfile.readline().split(b";", 1)[0].strip(), 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass
                        break
                    self.rfile.read(size + 2)
            self.close_connection = True
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/collect")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            return False

    tunnel_headers = {TRAFFIC_ACCESS_TOKEN_HEADER: TRAFFIC_TOKEN}
    try:
        with connected(relay, RedirectOnce, tunnel_headers=tunnel_headers) as (_, local_url):
            request = post(f"{local_url}/echo", {"x": 1})
            if redirected_path == "reply":
                # The relay did not take the answer's first piece, so the process gets an error and not the answer.
                with pytest.raises(urllib.error.HTTPError) as failed:
                    urllib.request.urlopen(request, timeout=10)
                assert failed.value.code == 502
                failed.value.close()
            else:
                # A refused /ready or /next is tried again, and the tunnel still answers.
                with urllib.request.urlopen(request, timeout=10) as response:
                    assert json.loads(response.read())["body"] == {"x": 1}
    finally:
        target.shutdown()
        target.server_close()
    assert len(redirected) == 1 and redirected[0].startswith(f"/{redirected_path}")
    assert stolen == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tunnel_headers", "message"),
    [
        ({"X-Relay-Secret": "replacement-secret"}, "cannot replace x-relay-secret"),
        ({"x-relay-secret": "replacement-secret"}, "cannot replace x-relay-secret"),
        (
            {TRAFFIC_ACCESS_TOKEN_HEADER: "first-token", "E2B-Traffic-Access-Token": "second-token"},
            "occurs twice, ignoring case",
        ),
        ({"bad name": "header-value"}, "is not an HTTP token"),
        ({"": "header-value"}, "is not an HTTP token"),
        ({TRAFFIC_ACCESS_TOKEN_HEADER: "token-value\r\nx-relay-secret: injected"}, "is not visible ASCII text"),
        ({TRAFFIC_ACCESS_TOKEN_HEADER: ""}, "is not visible ASCII text"),
        ({TRAFFIC_ACCESS_TOKEN_HEADER: None}, "is not visible ASCII text"),
    ],
)
def test_a_tunnel_header_cannot_replace_the_relay_secret_or_break_a_request(
    tunnel_headers: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message) as refused:
        TunnelPump("https://relay.example", "test-secret", 9000, tunnel_headers=tunnel_headers)
    # The message names the header and never its value.
    assert not any(value and value in str(refused.value) for value in tunnel_headers.values())


@pytest.mark.unit
def test_a_root_crosses_as_it_is_and_the_command_names_its_sandbox_path(tmp_path: Path) -> None:
    root = tmp_path / "reef-agent-abc"
    (root / "workspace" / "harness" / "skills").mkdir(parents=True)
    (root / "workspace" / "harness" / "skills" / "a.md").write_text("A")
    (root / "pi-agent").mkdir()
    (root / "pi-agent" / "models.json").write_text("{}")
    copy = tmp_path / "copy"
    (copy / "stale").mkdir(parents=True)
    unpack(pack(root), copy)
    assert sorted(p.relative_to(copy).as_posix() for p in copy.rglob("*")) == [
        "pi-agent",
        "pi-agent/models.json",
        "workspace",
        "workspace/harness",
        "workspace/harness/skills",
        "workspace/harness/skills/a.md",
    ]
    # A member that would land outside the directory, or link there, is left out and the rest still comes back:
    # pulseaudio leaves such a link in a trial's home when an extension plays sound.
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.addfile(tarfile.TarInfo("../escape"), io.BytesIO(b""))
        link = tarfile.TarInfo(".config/pulse/abc-runtime")
        link.type, link.linkname = tarfile.SYMTYPE, "/tmp/pulse-xyz"
        archive.addfile(link)
        session = tarfile.TarInfo("pi-agent/sessions/s.jsonl")
        session.size = 5
        archive.addfile(session, io.BytesIO(b"hello"))
    target = tmp_path / "target"
    unpack(buffer.getvalue(), target)
    assert [p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file() or p.is_symlink()] == [
        "pi-agent/sessions/s.jsonl"
    ]
    assert not (tmp_path / "escape").exists()

    command, env = remote_command(
        ["/opt/agents/pi", "--mode", "json", "-p", "it's here"],
        {"HOME": str(root), "PI_CODING_AGENT_DIR": f"{root}/pi-agent", "PATH": "/host/bin", "REEF_TOKEN": "t"},
        root,
    )
    assert remote_root(root) == "/home/user/reef/reef-agent-abc"
    assert command == "/opt/agents/pi --mode json -p 'it'\"'\"'s here'"
    assert env == {
        "HOME": "/home/user/reef/reef-agent-abc",
        "PI_CODING_AGENT_DIR": "/home/user/reef/reef-agent-abc/pi-agent",
        "REEF_TOKEN": "t",
    }
    assert template_alias("pi", "0.84.2") == "reef-pi-0-84-2-runs-v1"


@pytest.mark.unit
def test_an_e2b_executor_needs_its_key(monkeypatch) -> None:
    with pytest.raises(SandboxUnavailableError, match="E2B_API_KEY"):
        E2BExecutor(api_key="").preflight()
    assert "sk" not in repr(E2BExecutor(api_key="sk-e2b"))


@pytest.mark.unit
def test_the_first_sandbox_stops_only_the_ones_its_own_deployment_left(tmp_path: Path, monkeypatch) -> None:
    e2b = pytest.importorskip("e2b")  # the e2b extra; the reap is the SDK's list and kill

    import reef.execution.sandbox.remote as remote_executor
    from reef.execution.sandbox.remote import deployment_owner

    mine, theirs = deployment_owner(tmp_path / "a"), deployment_owner(tmp_path / "b")
    assert mine != theirs and mine == deployment_owner(tmp_path / "a")
    running = [
        SimpleNamespace(sandbox_id="left-1", metadata={"reef": "sandbox", "reef_owner": mine}),
        SimpleNamespace(sandbox_id="left-2", metadata={"reef": "sandbox", "reef_owner": mine}),
        # A filter the API does not honour must not cost another deployment its sandbox.
        SimpleNamespace(sandbox_id="other", metadata={"reef": "sandbox", "reef_owner": theirs}),
    ]
    queries, killed = [], []

    class Pages:
        has_next = True

        def next_items(self):
            self.has_next = False
            return running

    def listing(query=None, **opts):
        queries.append((query.metadata, opts["api_key"]))
        return Pages()

    monkeypatch.setattr(e2b.Sandbox, "list", staticmethod(listing))
    monkeypatch.setattr(
        e2b.Sandbox, "kill", staticmethod(lambda sandbox_id, **opts: killed.append(sandbox_id) or True)
    )

    executor = E2BExecutor(api_key="k", owner=mine)
    assert executor.labels() == {"reef": "sandbox", "reef_owner": mine}
    monkeypatch.setattr(remote_executor, "REAPED_OWNERS", set())
    executor.reap_once()
    assert killed == ["left-1", "left-2"]
    # Once per process: the sandboxes it starts itself are never taken for leftovers.
    executor.reap_once()
    assert len(queries) == 1
    assert queries == [({"reef": "sandbox", "reef_owner": mine}, "k")]
    # No owner, no deployment to speak for: nothing is listed or stopped.
    E2BExecutor(api_key="k").reap_once()
    assert E2BExecutor(api_key="k").reap() == 0 and len(queries) == 1


def test_a_run_longer_than_e2bs_ceiling_opens_within_it_and_keeps_its_sandbox_alive(monkeypatch) -> None:
    """E2B refuses a sandbox asked to live past its ceiling, so a long agent run opens within it and the session
    extends the deadline while it works, instead of losing the sandbox mid-run."""
    e2b = pytest.importorskip("e2b")

    import reef.execution.sandbox.remote as remote_executor
    from reef.execution.sandbox.e2b import executor

    asked: list[int] = []
    extended: list[int] = []
    renewed = threading.Event()

    class Sandbox:
        def __init__(self):
            self.connection_config = SimpleNamespace(request_timeout=None)

        def set_timeout(self, seconds):
            extended.append(seconds)
            renewed.set()

        def kill(self):
            return True

    def create(**options):
        asked.append(options["timeout"])
        return Sandbox()

    monkeypatch.setattr(e2b.Sandbox, "create", staticmethod(create))
    monkeypatch.setattr(remote_executor, "REAPED_OWNERS", set())
    monkeypatch.setattr(executor, "SANDBOX_RENEW_MARGIN_S", 3599)

    # Four hours of agent run: the sandbox is still created within what E2B grants.
    with closing(E2BExecutor(api_key="k", template="reef-pi", timeout_s=14400).open()) as session:
        assert asked == [3600]
        assert renewed.wait(10), "the keeper never extended the sandbox deadline"
        assert extended[0] == 3600
    session.keeper.join(timeout=10)
    assert not session.keeper.is_alive()

    # A short run asks for what it needs and no more.
    E2BExecutor(api_key="k", template="reef-pi", timeout_s=60).open().close()
    assert asked[-1] == 660


class CreatedSandbox:
    """An E2B sandbox as ``Sandbox.create`` returns it: with the traffic access token of a private sandbox, or None
    for a public one."""

    def __init__(self, traffic_access_token: str | None) -> None:
        self.traffic_access_token = traffic_access_token
        self.connection_config = SimpleNamespace(request_timeout=None)
        self.files = Mock()
        self.commands = Mock()

    def get_host(self, port: int) -> str:
        # E2B's wildcard host of a sandbox port; no other header routes the request.
        return f"{port}-sandbox-id.agentenv.example"

    def set_timeout(self, seconds: int) -> None:
        pass

    def kill(self) -> bool:
        return True


@pytest.mark.unit
@pytest.mark.parametrize("traffic_access_token", [TRAFFIC_TOKEN, None])
def test_an_e2b_relay_gets_the_sandboxs_traffic_token_when_the_service_returns_one(
    monkeypatch, traffic_access_token: str | None
) -> None:
    e2b = pytest.importorskip("e2b")

    import reef.execution.sandbox.remote as remote_executor

    created: list[dict] = []
    started: list[tuple[str, dict[str, str]]] = []

    def create(**options):
        created.append(options)
        return CreatedSandbox(traffic_access_token)

    class RecordingPump:
        """Stands in for ``TunnelPump`` in ``RemoteSession.forward``: records the relay's address and the session's
        tunnel headers, and starts no thread. The relay tests above run the real pump."""

        def __init__(self, url: str, secret: str, port: int, *, tunnel_headers: dict[str, str]) -> None:
            started.append((url, tunnel_headers))

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    monkeypatch.setattr(e2b.Sandbox, "create", staticmethod(create))
    monkeypatch.setattr(remote_executor, "TunnelPump", RecordingPump)
    E2BExecutor(api_key="fleet-api-key", template="reef-pi", forward_ports=(9000,)).open().close()
    # Reef creates an ordinary sandbox: the service decides whether its ports are private.
    (options,) = created
    assert "network" not in options
    # The relay at the sandbox's wildcard host gets the token when there is one, and nothing else: never the API key.
    tunnel_headers = {TRAFFIC_ACCESS_TOKEN_HEADER: TRAFFIC_TOKEN} if traffic_access_token else {}
    assert started == [("https://21080-sandbox-id.agentenv.example", tunnel_headers)]


@pytest.mark.unit
@pytest.mark.parametrize("target", ["local", "remote"])
@pytest.mark.parametrize(
    "header_lines",
    [b"Content-Length: abc\r\n", b"Content-Length: -1\r\n"],
    ids=["non-numeric", "negative"],
)
def test_relay_rejects_invalid_content_length_with_400(target: str, header_lines: bytes) -> None:
    relay = Relay("test-secret")
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    try:
        if target == "local":
            port, path, extra = local_server.server_port, "/echo", b""
        else:
            port, path, extra = tunnel_server.server_port, "/reply/abc", b"x-relay-secret: test-secret\r\n"
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(
                f"POST {path} HTTP/1.1\r\n".encode() + b"Host: 127.0.0.1\r\n" + extra + header_lines + b"\r\n{}"
            )
            response = sock.recv(4096)
    finally:
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()
    status_line = response.split(b"\r\n", 1)[0]
    assert b" 400 " in status_line, f"unexpected response: {response!r}"


@pytest.mark.unit
def test_streaming_tunnel_uses_one_reply_post_for_sse_and_json() -> None:
    sse_chunks = [f"data: chunk-{index:02d}\n\n".encode("ascii") for index in range(50)]
    json_payload = json.dumps({"payload": "a" * 1024}).encode("utf-8")
    reply_posts: list[tuple[str, str | None, str | None]] = []

    class UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            if self.path == "/sse50":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for chunk in sse_chunks:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            elif self.path == "/json1k":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(json_payload)))
                self.end_headers()
                self.wfile.write(json_payload)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, *args) -> None:
            pass

    relay = Relay("test-secret")

    class CountingTunnelHandler(relay.tunnel_handler()):
        def allowed(self) -> bool:
            if self.command == "POST" and self.path.startswith("/reply/"):
                reply_posts.append(
                    (
                        self.path,
                        self.headers.get("x-relay-stream"),
                        self.headers.get("Transfer-Encoding"),
                    )
                )
            return super().allowed()

    upstream_server = serve(UpstreamHandler)
    local_server = serve(relay.local_handler())
    tunnel_server = serve(CountingTunnelHandler)
    pump = TunnelPump(
        f"http://127.0.0.1:{tunnel_server.server_port}",
        "test-secret",
        upstream_server.server_port,
        pollers=1,
    )
    try:
        pump.start(timeout=10)
        with urllib.request.urlopen(
            post(f"http://127.0.0.1:{local_server.server_port}/sse50", {}), timeout=10
        ) as resp:
            assert resp.read() == b"".join(sse_chunks)
        assert len(reply_posts) == 1
        assert reply_posts[0][1] is None
        assert reply_posts[0][2] == "chunked"

        with urllib.request.urlopen(
            post(f"http://127.0.0.1:{local_server.server_port}/json1k", {}), timeout=10
        ) as resp:
            assert resp.read() == json_payload
        assert len(reply_posts) == 2
        assert reply_posts[1][0] != reply_posts[0][0]
        assert reply_posts[1][1] is None
        assert reply_posts[1][2] == "chunked"
    finally:
        pump.stop()
        for server in (local_server, tunnel_server, upstream_server):
            server.shutdown()
            server.server_close()


@pytest.mark.unit
def test_content_length_raw_reply_delivers_binary_body_and_rejects_duplicate_reply() -> None:
    relay = Relay("test-secret")
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    binary_body = b"\x00\xff\xfe\x80raw-bytes\nsecond-line"
    result: list[tuple[int, str, bytes] | BaseException] = []

    def call_local() -> None:
        try:
            with urllib.request.urlopen(
                post(f"http://127.0.0.1:{local_server.server_port}/bin", {}), timeout=5
            ) as resp:
                result.append((resp.status, resp.headers["Content-Type"], resp.read()))
        except BaseException as exc:
            result.append(exc)

    client = threading.Thread(target=call_local)
    try:
        client.start()
        poll = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/next", headers={"x-relay-secret": "test-secret"}
        )
        with urllib.request.urlopen(poll, timeout=5) as resp:
            request_id = json.loads(resp.read())["id"]

        header_line = json.dumps({"status": 200, "headers": {"Content-Type": "application/octet-stream"}}).encode(
            "utf-8"
        )
        payload = header_line + b"\n" + binary_body
        request = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/reply/{request_id}",
            data=payload,
            headers={"x-relay-secret": "test-secret", "Content-Type": "application/octet-stream"},
        )
        with urllib.request.urlopen(request, timeout=5) as resp:
            assert resp.status == 200

        client.join(5)
        assert result == [(200, "application/octet-stream", binary_body)]
        with pytest.raises(urllib.error.HTTPError) as duplicate:
            urllib.request.urlopen(request, timeout=5)
        assert duplicate.value.code == 410
    finally:
        client.join(5)
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


@pytest.mark.unit
def test_streaming_reply_rejects_unauthenticated_request_without_reading_body() -> None:
    relay = Relay("test-secret")
    tunnel_server = serve(relay.tunnel_handler())
    try:
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            # Send headers only (no chunked body bytes) to confirm 403 does not wait to read the stream.
            sock.sendall(
                b"POST /reply/unauth HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"x-relay-secret: wrong\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            response = sock.recv(4096)
    finally:
        tunnel_server.shutdown()
        tunnel_server.server_close()
    assert response.startswith(b"HTTP/1.1 403 ")
    assert b"connection: close" in response.lower()


@pytest.mark.unit
def test_streaming_reply_handles_truncation_410_and_oversized_header() -> None:
    relay = Relay("test-secret")
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    result: list[BaseException | bytes] = []

    def call_local() -> None:
        try:
            with urllib.request.urlopen(
                post(f"http://127.0.0.1:{local_server.server_port}/trunc", {}), timeout=5
            ) as resp:
                result.append(resp.read())
        except BaseException as exc:
            result.append(exc)

    client = threading.Thread(target=call_local)
    try:
        # Unknown/cancelled ID gets 410 and Connection: close without reading the body.
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(
                b"POST /reply/missing HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"x-relay-secret: test-secret\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            missing_response = sock.recv(4096)
        assert missing_response.startswith(b"HTTP/1.1 410 ")
        assert b"connection: close" in missing_response.lower()

        client.start()
        poll = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/next", headers={"x-relay-secret": "test-secret"}
        )
        with urllib.request.urlopen(poll, timeout=5) as resp:
            request_id = json.loads(resp.read())["id"]

        # Oversized header line (> MAX_STREAM_HEADER_BYTES) is rejected with 400.
        oversized = json.dumps({"status": 200, "headers": {"X-Pad": "x" * relay_module.MAX_STREAM_HEADER_BYTES}})
        oversized_bytes = (oversized + "\n").encode("utf-8")
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(
                f"POST /reply/{request_id} HTTP/1.1\r\n".encode("ascii")
                + b"Host: 127.0.0.1\r\n"
                + b"x-relay-secret: test-secret\r\n"
                + f"Content-Length: {len(oversized_bytes)}\r\n\r\n".encode("ascii")
                + oversized_bytes
            )
            oversized_response = sock.recv(4096)
        assert oversized_response.startswith(b"HTTP/1.1 400 ")

        # Truncated chunked body after valid header delivers IncompleteRead to the sandbox client.
        head_line = json.dumps({"status": 200, "headers": {"Content-Type": "text/event-stream"}}).encode("utf-8")
        head_line += b"\n"
        partial = b"data: partial\n\n"
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(
                f"POST /reply/{request_id} HTTP/1.1\r\n".encode("ascii")
                + b"Host: 127.0.0.1\r\n"
                + b"x-relay-secret: test-secret\r\n"
                + b"Transfer-Encoding: chunked\r\n\r\n"
                + b"%x\r\n%s\r\n" % (len(head_line), head_line)
                + b"%x\r\n%s\r\n" % (len(partial), partial)
            )
            sock.shutdown(socket.SHUT_WR)
            trunc_response = sock.recv(4096)
        assert trunc_response.startswith(b"HTTP/1.1 400 ")
        client.join(5)
        assert len(result) == 1
        assert isinstance(result[0], http.client.IncompleteRead)
        assert result[0].partial == partial
    finally:
        client.join(5)
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


@pytest.mark.unit
def test_a_caller_gets_a_502_at_once_when_the_relay_refuses_a_head_after_body_bytes_went_out(monkeypatch) -> None:
    monkeypatch.setattr(relay_module, "MAX_STREAM_HEADER_BYTES", 1024)
    relay = Relay("test-secret")
    with connected(relay, relay.tunnel_handler()) as (_, local_url), pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(post(f"{local_url}/padded", {}), timeout=10)
    assert refused.value.code == 502


@pytest.mark.unit
def test_a_relay_that_stops_reading_a_reply_ends_the_reply_post_and_the_caller_gets_a_502(monkeypatch) -> None:
    monkeypatch.setattr(remote_module, "REPLY_WRITE_TIMEOUT_S", 0.5)
    relay = Relay("test-secret")
    handler = relay.tunnel_handler()
    finished = threading.Event()
    stalled: list[str] = []

    class StopReadingOnce(handler):
        def do_POST(self) -> None:  # noqa: N802
            if not self.path.startswith("/reply/") or stalled:
                super().do_POST()
                return
            stalled.append(self.path)
            # Read nothing of the first reply until the test ends.
            finished.wait(30)
            self.close_connection = True

    try:
        with connected(relay, StopReadingOnce) as (_, local_url), pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(post(f"{local_url}/large", {}), timeout=20)
        assert refused.value.code == 502
        assert len(stalled) == 1
    finally:
        finished.set()


@pytest.mark.unit
def test_a_relay_that_stops_reading_at_the_last_chunk_still_ends_the_reply_post(monkeypatch) -> None:
    import aiohttp.http_writer

    monkeypatch.setattr(remote_module, "REPLY_WRITE_TIMEOUT_S", 0.5)
    stalled: list[bool] = []
    write_eof = aiohttp.http_writer.StreamWriter.write_eof

    async def stalled_write_eof(writer: aiohttp.http_writer.StreamWriter, chunk: bytes = b"") -> None:
        # The first chunked reply waits in its final flush as a transport that the relay stopped reading does.
        if writer.chunked and not stalled:
            stalled.append(True)
            await asyncio.Event().wait()
        await write_eof(writer, chunk)

    monkeypatch.setattr(aiohttp.http_writer.StreamWriter, "write_eof", stalled_write_eof)
    served = threading.Event()
    serve_request = TunnelPump.serve

    async def noted_serve(pump: TunnelPump, *args: Any) -> bool:
        try:
            return await serve_request(pump, *args)
        finally:
            served.set()

    monkeypatch.setattr(TunnelPump, "serve", noted_serve)
    relay = Relay("test-secret")
    with connected(relay, relay.tunnel_handler()) as (_, local_url):
        with contextlib.suppress(OSError, http.client.HTTPException):
            urllib.request.urlopen(post(f"{local_url}/echo", {"a": 1}), timeout=20).close()
        # The poller gives the stalled POST up after the write deadline, instead of waiting in the flush.
        assert served.wait(10), "the reply POST stayed open in its final flush"
    assert stalled == [True]


@pytest.mark.unit
def test_tunnel_pump_bounds_taken_request_ids(monkeypatch) -> None:
    monkeypatch.setattr(remote_module, "MAX_TAKEN_REQUESTS", 4)
    gateway = Gateway()
    relay = Relay("test-secret")
    seen_ids: list[str] = []
    original_enqueue = relay.enqueue

    def tracking_enqueue(method: str, path: str, headers: dict[str, str], body: bytes):
        pending = original_enqueue(method, path, headers, body)
        seen_ids.append(pending.id)
        return pending

    monkeypatch.setattr(relay, "enqueue", tracking_enqueue)
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    pump = TunnelPump(f"http://127.0.0.1:{tunnel_server.server_port}", "test-secret", gateway.port, pollers=1)
    try:
        pump.start(timeout=10)
        for index in range(10):
            with urllib.request.urlopen(
                post(f"http://127.0.0.1:{local_server.server_port}/echo", {"i": index}), timeout=10
            ) as response:
                assert response.status == 201
                assert json.loads(response.read())["body"] == {"i": index}
        import time

        deadline = time.monotonic() + 5.0
        while seen_ids[-1] not in pump.taken and time.monotonic() < deadline:
            time.sleep(0.01)
        pump.stop()
        assert list(pump.taken.keys()) == seen_ids[-4:]
    finally:
        pump.stop()
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()
        gateway.close()


@pytest.mark.unit
def test_relay_rejects_boundary_oversized_nested_and_invalid_headers() -> None:
    relay = Relay("test-secret")
    local_server = serve(relay.local_handler())
    tunnel_server = serve(relay.tunnel_handler())
    result: list[object] = []

    def call_local() -> None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{local_server.server_port}/check", timeout=5) as resp:
                result.append((resp.status, resp.read()))
        except Exception as exc:
            result.append(exc)

    def send_reply(request_id: str, payload: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port), timeout=2.0) as sock:
            sock.settimeout(2.0)
            sock.sendall(
                f"POST /reply/{request_id} HTTP/1.1\r\n".encode("ascii")
                + b"Host: 127.0.0.1\r\n"
                + b"x-relay-secret: test-secret\r\n"
                + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                + payload
            )
            return sock.recv(4096)

    client = threading.Thread(target=call_local)
    client.start()
    try:
        poll = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/next", headers={"x-relay-secret": "test-secret"}
        )
        with urllib.request.urlopen(poll, timeout=5) as resp:
            request_id = json.loads(resp.read())["id"]

        base = json.dumps({"status": 200, "headers": {"X-Pad": ""}}).encode("utf-8")
        pad = relay_module.MAX_STREAM_HEADER_BYTES - len(base)
        exact_limit = json.dumps({"status": 200, "headers": {"X-Pad": "x" * pad}}).encode("utf-8") + b"\n"
        assert exact_limit.find(b"\n") == relay_module.MAX_STREAM_HEADER_BYTES

        deeply_nested = ("[" * 5000 + "]" * 5000 + "\n").encode("utf-8")
        non_latin1 = (json.dumps({"status": 200, "headers": {"X-Note": "caf€"}}, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        crlf_header = (json.dumps({"status": 200, "headers": {"X-Note": "ok\r\nX-Injected: 1"}}) + "\n").encode(
            "utf-8"
        )
        bad_name = (json.dumps({"status": 200, "headers": {"Bad Name": "ok"}}) + "\n").encode("utf-8")

        for bad_payload in (exact_limit, deeply_nested, non_latin1, crlf_header, bad_name):
            assert send_reply(request_id, bad_payload).startswith(b"HTTP/1.1 400 ")

        valid = (json.dumps({"status": 200, "headers": {"Content-Type": "text/plain"}}) + "\n").encode("utf-8") + b"ok"
        assert send_reply(request_id, valid).startswith(b"HTTP/1.1 200 ")
        client.join(5)
        assert result == [(200, b"ok")]
    finally:
        client.join(5)
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


@pytest.mark.unit
def test_tunnel_pump_keeps_active_request_id_while_completed_history_evicts(monkeypatch) -> None:
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(remote_module, "MAX_TAKEN_REQUESTS", 2)

    async def exercise() -> None:
        slow_entered = asyncio.Event()
        release_slow = asyncio.Event()
        local_hits: list[str] = []
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        finished: dict[str, asyncio.Event] = {}

        async def local_handler(request: web.Request) -> web.Response:
            local_hits.append(request.path)
            if request.path == "/slow":
                slow_entered.set()
                await release_slow.wait()
            return web.Response(text=request.path)

        async def tunnel_next(request: web.Request) -> web.Response:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.05)
            except TimeoutError:
                return web.Response(status=204)
            return web.json_response(item)

        async def tunnel_reply(request: web.Request) -> web.Response:
            await request.read()
            event = finished.get(request.match_info["id"])
            if event is not None:
                event.set()
            return web.Response(status=200)

        async def tunnel_ready(request: web.Request) -> web.Response:
            return web.Response(status=200)

        local_app = web.Application()
        local_app.router.add_get("/{name}", local_handler)
        tunnel_app = web.Application()
        tunnel_app.router.add_get("/ready", tunnel_ready)
        tunnel_app.router.add_get("/next", tunnel_next)
        tunnel_app.router.add_post("/reply/{id}", tunnel_reply)

        async with TestServer(local_app) as local_server, TestServer(tunnel_app) as tunnel_server:
            pump = TunnelPump(str(tunnel_server.make_url("")), "test-secret", local_server.port, pollers=2)
            for rid in ("slow-1", "fast-1", "fast-2", "fast-3"):
                finished[rid] = asyncio.Event()
            await queue.put({"id": "slow-1", "method": "GET", "path": "/slow", "headers": {}, "body": ""})
            await asyncio.to_thread(pump.start, 10)
            try:
                await asyncio.wait_for(slow_entered.wait(), timeout=5)
                for rid in ("fast-1", "fast-2", "fast-3"):
                    await queue.put({"id": rid, "method": "GET", "path": f"/{rid}", "headers": {}, "body": ""})
                    await asyncio.wait_for(finished[rid].wait(), timeout=5)
                # Reoffering slow-1 while it is still active must not start a second local request.
                await queue.put({"id": "slow-1", "method": "GET", "path": "/slow", "headers": {}, "body": ""})
                await asyncio.sleep(0.15)
                assert "slow-1" in pump.active
                assert local_hits.count("/slow") == 1
                assert len(pump.taken) <= 2
                release_slow.set()
                await asyncio.wait_for(finished["slow-1"].wait(), timeout=5)
                await asyncio.sleep(0.05)
                assert "slow-1" not in pump.active
                assert "slow-1" in pump.taken
            finally:
                release_slow.set()
                await asyncio.to_thread(pump.stop)

    asyncio.run(exercise())


@pytest.mark.unit
def test_tunnel_pump_resets_stream_finished_across_retry_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from contextlib import asynccontextmanager

    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def exercise() -> None:
        attempts = 0
        server_hits = 0

        async def local_empty(request: web.Request) -> web.Response:
            return web.Response(status=204)

        delivered = asyncio.Event()
        delivered_ids: list[str] = []

        async def tunnel_ready(request: web.Request) -> web.Response:
            return web.Response(status=200)

        async def tunnel_next(request: web.Request) -> web.Response:
            if not delivered_ids:
                delivered_ids.append("empty-1")
                return web.json_response({"id": "empty-1", "method": "GET", "path": "/empty", "headers": {}})
            await asyncio.sleep(0.05)
            return web.Response(status=204)

        async def tunnel_reply(request: web.Request) -> web.Response:
            nonlocal server_hits
            server_hits += 1
            await request.read()
            if server_hits == 1:
                return web.Response(status=503)
            delivered.set()
            return web.Response(status=200)

        local_app = web.Application()
        local_app.router.add_get("/empty", local_empty)
        tunnel_app = web.Application()
        tunnel_app.router.add_get("/ready", tunnel_ready)
        tunnel_app.router.add_get("/next", tunnel_next)
        tunnel_app.router.add_post("/reply/{id}", tunnel_reply)

        real_post = aiohttp.ClientSession.post

        @asynccontextmanager
        async def flaky_post(self, url, *args, **kwargs):
            nonlocal attempts
            if str(url).endswith("/reply/empty-1"):
                attempts += 1
                if attempts == 2:
                    raise aiohttp.ClientConnectionError("connect failed on retry")
            async with real_post(self, url, *args, **kwargs) as response:
                yield response

        monkeypatch.setattr(aiohttp.ClientSession, "post", flaky_post)

        async with TestServer(local_app) as local_server, TestServer(tunnel_app) as tunnel_server:
            pump = TunnelPump(str(tunnel_server.make_url("")), "test-secret", local_server.port, pollers=1)
            await asyncio.to_thread(pump.start, 10)
            try:
                await asyncio.wait_for(delivered.wait(), timeout=10)
            finally:
                await asyncio.to_thread(pump.stop)

        assert attempts == 3
        assert server_hits == 2

    asyncio.run(exercise())


@pytest.mark.unit
def test_tunnel_pump_retains_unresolved_request_id_across_taken_evictions(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    monkeypatch.setattr(remote_module, "MAX_TAKEN_REQUESTS", 2)

    async def exercise() -> None:
        local_hits: list[str] = []
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        finished: dict[str, asyncio.Event] = {}

        async def local_handler(request: web.Request) -> web.Response:
            local_hits.append(request.path)
            return web.Response(text=request.path)

        async def tunnel_ready(request: web.Request) -> web.Response:
            return web.Response(status=200)

        async def tunnel_next(request: web.Request) -> web.Response:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.05)
            except TimeoutError:
                return web.Response(status=204)
            return web.json_response(item)

        async def tunnel_reply(request: web.Request) -> web.Response:
            rid = request.match_info["id"]
            await request.read()
            if rid == "unconfirmed-1":
                return web.Response(status=503)
            event = finished.get(rid)
            if event is not None:
                event.set()
            return web.Response(status=200)

        local_app = web.Application()
        local_app.router.add_get("/{name}", local_handler)
        tunnel_app = web.Application()
        tunnel_app.router.add_get("/ready", tunnel_ready)
        tunnel_app.router.add_get("/next", tunnel_next)
        tunnel_app.router.add_post("/reply/{id}", tunnel_reply)

        async with TestServer(local_app) as local_server, TestServer(tunnel_app) as tunnel_server:
            pump = TunnelPump(str(tunnel_server.make_url("")), "test-secret", local_server.port, pollers=1)
            for rid in ("ok-1", "ok-2", "ok-3", "ok-4"):
                finished[rid] = asyncio.Event()
            await queue.put(
                {"id": "unconfirmed-1", "method": "GET", "path": "/unconfirmed", "headers": {}, "body": ""}
            )
            await asyncio.to_thread(pump.start, 10)
            try:
                for rid in ("ok-1", "ok-2", "ok-3", "ok-4"):
                    await queue.put({"id": rid, "method": "GET", "path": f"/{rid}", "headers": {}, "body": ""})
                    await asyncio.wait_for(finished[rid].wait(), timeout=5)
                await queue.put(
                    {"id": "unconfirmed-1", "method": "GET", "path": "/unconfirmed", "headers": {}, "body": ""}
                )
                await asyncio.sleep(0.15)
                assert "unconfirmed-1" in pump.unresolved
                assert "unconfirmed-1" not in pump.taken
                assert len(pump.taken) == 2
                assert local_hits.count("/unconfirmed") == 1
                pump.unresolved["unconfirmed-1"] = pump.loop.time() - 1.0
                pump.prune_unresolved()
                assert "unconfirmed-1" not in pump.unresolved
            finally:
                await asyncio.to_thread(pump.stop)

    asyncio.run(exercise())


@pytest.mark.unit
def test_tunnel_pump_sends_502_when_relay_rejects_oversized_empty_body_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import time

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def exercise() -> None:
        oversized_headers = {f"X-Pad-{index}": "x" * 7000 for index in range(10)}

        async def local_huge_headers(request: web.Request) -> web.Response:
            return web.Response(status=204, headers=oversized_headers)

        local_app = web.Application()
        local_app.router.add_get("/huge", local_huge_headers)
        relay = Relay("test-secret")
        seen_ids: list[str] = []
        original_enqueue = relay.enqueue

        def tracking_enqueue(method: str, path: str, headers: dict[str, str], body: bytes):
            pending = original_enqueue(method, path, headers, body)
            seen_ids.append(pending.id)
            return pending

        monkeypatch.setattr(relay, "enqueue", tracking_enqueue)
        relay_local = serve(relay.local_handler())
        relay_tunnel = serve(relay.tunnel_handler())

        async with TestServer(local_app) as local_server:
            pump = TunnelPump(f"http://127.0.0.1:{relay_tunnel.server_port}", "test-secret", local_server.port)
            await asyncio.to_thread(pump.start, 10)
            try:

                def fetch_status() -> int:
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{relay_local.server_port}/huge", timeout=10
                        ) as resp:
                            return resp.status
                    except urllib.error.HTTPError as err:
                        return err.code

                status = await asyncio.to_thread(fetch_status)
                assert status == 502
                deadline = time.monotonic() + 5.0
                while seen_ids[0] not in pump.taken and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert seen_ids[0] in pump.taken
                assert seen_ids[0] not in pump.unresolved
            finally:
                await asyncio.to_thread(pump.stop)
                for server in (relay_local, relay_tunnel):
                    server.shutdown()
                    server.server_close()

    asyncio.run(exercise())


@pytest.mark.unit
def test_expired_write_deadline_after_stream_finished_falls_back_to_502(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_module, "REPLY_WRITE_TIMEOUT_S", 0.2)
    release = threading.Event()
    stalled: list[bool] = []
    served_results: list[bool] = []
    served = threading.Event()
    serve_request = TunnelPump.serve

    async def noted_serve(pump: TunnelPump, *args: Any) -> bool:
        try:
            outcome = await serve_request(pump, *args)
            served_results.append(outcome)
            return outcome
        finally:
            served.set()

    monkeypatch.setattr(TunnelPump, "serve", noted_serve)
    relay = Relay("test-secret")
    base_handler = relay.tunnel_handler()

    class StallingHeadHandler(base_handler):  # type: ignore[valid-type,misc]
        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked" and not stalled:
                stalled.append(True)
                release.wait(5)
                self.close_connection = True
                return
            super().do_POST()

    try:
        with connected(relay, StallingHeadHandler) as (_, local_url):
            with pytest.raises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(post(f"{local_url}/echo", {"a": 1}), timeout=10)
            assert raised.value.code == 502
            assert served.wait(10)
    finally:
        release.set()
    assert stalled == [True]
    assert served_results == [True]


@pytest.mark.unit
def test_upstream_failure_after_body_chunk_with_oversized_head_sends_502(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def exercise() -> None:
        oversized_headers = {f"X-Pad-{index}": "x" * 7000 for index in range(10)}
        oversized_headers["Content-Length"] = "1000"

        async def huge_then_cut(request: web.Request) -> web.StreamResponse:
            response = web.StreamResponse(status=200, headers=oversized_headers)
            await response.prepare(request)
            await response.write(b"first")
            if request.transport is not None:
                request.transport.close()
            return response

        local_app = web.Application()
        local_app.router.add_get("/huge-cut", huge_then_cut)
        relay = Relay("test-secret")
        seen_ids: list[str] = []
        original_enqueue = relay.enqueue

        def tracking_enqueue(method: str, path: str, headers: dict[str, str], body: bytes):
            pending = original_enqueue(method, path, headers, body)
            seen_ids.append(pending.id)
            return pending

        monkeypatch.setattr(relay, "enqueue", tracking_enqueue)
        served_results: list[bool] = []
        serve_request = TunnelPump.serve

        async def noted_serve(pump: TunnelPump, *args: Any) -> bool:
            outcome = await serve_request(pump, *args)
            served_results.append(outcome)
            return outcome

        monkeypatch.setattr(TunnelPump, "serve", noted_serve)
        relay_local = serve(relay.local_handler())
        relay_tunnel = serve(relay.tunnel_handler())

        async with TestServer(local_app) as local_server:
            pump = TunnelPump(f"http://127.0.0.1:{relay_tunnel.server_port}", "test-secret", local_server.port)
            await asyncio.to_thread(pump.start, 10)
            try:

                def fetch_status() -> int:
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{relay_local.server_port}/huge-cut", timeout=10
                        ) as resp:
                            return resp.status
                    except urllib.error.HTTPError as err:
                        return err.code

                status = await asyncio.to_thread(fetch_status)
                assert status == 502
                deadline = time.monotonic() + 5.0
                while seen_ids[0] not in pump.taken and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert served_results == [True]
                assert seen_ids[0] in pump.taken
                assert seen_ids[0] not in pump.unresolved
            finally:
                await asyncio.to_thread(pump.stop)
                for server in (relay_local, relay_tunnel):
                    server.shutdown()
                    server.server_close()

    asyncio.run(exercise())

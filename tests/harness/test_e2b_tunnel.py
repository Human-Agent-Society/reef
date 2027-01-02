"""The E2B executor's tunnel and file copies, run locally: the relay as the sandbox runs it, a pump as Reef does."""

from __future__ import annotations

import base64
import http.client
import io
import json
import re
import shlex
import socket
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox import relay as relay_module
from reef.execution.sandbox import tunnel as tunnel_module
from reef.execution.sandbox.e2b.executor import TRAFFIC_ACCESS_TOKEN_HEADER, E2BExecutor, E2BSession, template_alias
from reef.execution.sandbox.process import (
    ProcessOutcome,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.relay import Relay
from reef.execution.sandbox.remote import RELAY_SCRIPT, pack, remote_command, remote_root, unpack
from reef.execution.sandbox.tunnel import LoopbackPort, RelayDestination, TunnelPump
from reef.harness.harbor import bridge_client
from tests.support.polling import wait_until


@pytest.mark.integration
@pytest.mark.parametrize(
    "drops, elapsed, failure",
    [
        (1, 2, None),
        (2, 2, None),
        (3, 2, ProgramLaunchError),
        (1, 60, ProgramTimeoutError),
        (2, 59, ProgramTimeoutError),
    ],
)
def test_disconnected_process_resumes_only_within_both_retry_and_time_budgets(
    tmp_path, monkeypatch, drops, elapsed, failure
):
    pytest.importorskip("e2b")
    rpc = pytest.importorskip("connectrpc.errors")
    from connectrpc.code import Code

    from reef.execution.sandbox.e2b import commands, executor

    events = []
    now = 0
    clock = SimpleNamespace(monotonic=lambda: now, sleep=lambda delay: None)
    for module in (executor, commands):
        monkeypatch.setattr(module, "time", clock)

    class Process:
        pid = 42

        def wait(self):
            nonlocal now
            now += elapsed
            if now <= drops * elapsed:
                raise rpc.ConnectError(Code.INTERNAL, "connection interrupted")
            return SimpleNamespace(exit_code=0, stdout="complete output", stderr="")

        def disconnect(self):
            events.append("disconnect")

    class Commands:
        def run(self, command, *, background, **kwargs):
            assert background
            events.append("start")
            return Process()

        def connect(self, pid, *, timeout):
            events.append(("resume", pid, timeout))
            return Process()

        def kill(self, pid):
            events.append(("kill", pid))

    sandbox = SimpleNamespace(commands=Commands(), kill=lambda **kwargs: None)
    with closing(E2BSession(sandbox)) as session:
        monkeypatch.setattr(session, "push", lambda root: events.append(("push", root)))
        monkeypatch.setattr(session, "pull", lambda root: events.append(("pull", root)))

        def launch():
            return session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)

        if failure:
            with pytest.raises(failure, match="connection" if failure == ProgramLaunchError else "60 s"):
                launch()
        else:
            assert launch() == ProcessOutcome(0, "complete output", "")
    expected = [("push", tmp_path), "start"]
    for attempt in range(1, min(2, drops) + 1):
        expected.append("disconnect")
        if attempt * elapsed < 60:
            expected.append(("resume", 42, 60 - attempt * elapsed))
    if failure:
        expected.append(("kill", 42))
    assert events == [*expected, ("pull", tmp_path)]


@pytest.mark.parametrize("step", ["copy", "start"])
def test_a_timeout_before_the_program_runs_is_a_failed_launch(tmp_path, monkeypatch, step) -> None:
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import executor

    now = 0.0

    def time_out(*args: object, **kwargs: object) -> None:
        nonlocal now
        now += 60
        raise e2b.TimeoutException("no answer")

    sandbox = Mock()
    with closing(E2BSession(sandbox)) as session:
        monkeypatch.setattr(session, "push", time_out if step == "copy" else lambda root: None)
        monkeypatch.setattr(session, "pull", lambda root: None)
        monkeypatch.setattr(executor, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda delay: None))
        sandbox.commands.run.side_effect = time_out
        with pytest.raises(ProgramLaunchError, match="no answer"):
            session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 99999), st.integers(1, 120), st.booleans())
@example(42, 60, True)
@example(42, 60, False)
def test_timed_out_command_is_killed_before_pull_and_the_session_accepts_a_new_process(
    pid: int, limit: int, ran_to_its_limit: bool
) -> None:
    """A timeout that the SDK raises before the program's limit is its own request's, so the program did not fail."""
    e2b = pytest.importorskip("e2b")
    from reef.execution.sandbox.e2b import executor

    now = 0.0

    def wait_until_the_timeout() -> None:
        nonlocal now
        now += limit if ran_to_its_limit else max(0, limit - 2)
        raise e2b.TimeoutException("deadline exceeded")

    limit += 2
    waits = [wait_until_the_timeout, lambda: SimpleNamespace(exit_code=0, stdout="retry", stderr="")]
    sandbox = Mock()
    command = sandbox.commands.run.return_value
    command.pid = pid
    command.wait.side_effect = lambda: waits.pop(0)()
    pulled = []

    def pull(root):
        sandbox.commands.kill.assert_called_once_with(pid)
        pulled.append(root)

    with (
        TemporaryDirectory() as folder,
        closing(E2BSession(sandbox)) as session,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        tmp_path = Path(folder)
        monkeypatch.setattr(session, "push", lambda root: None)
        monkeypatch.setattr(session, "pull", pull)
        monkeypatch.setattr(executor, "time", SimpleNamespace(monotonic=lambda: now, sleep=lambda delay: None))
        with pytest.raises(ProgramTimeoutError if ran_to_its_limit else ProgramLaunchError):
            session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=limit)
        assert pulled == [tmp_path]
        command.pid = pid + 1
        assert session.launch(["pi"], root=tmp_path, workspace=tmp_path, env={}, timeout=60) == ProcessOutcome(
            0, "retry", ""
        )
    assert pulled == [tmp_path, tmp_path]
    sandbox.commands.connect.assert_not_called()


class Gateway:
    """The Reef-side port the tunnel reaches: a JSON answer, a stream held open between pieces, and a request that
    waits for another to arrive, as a trial waits on the model calls it makes. ``received`` holds the headers of each
    request, with lowercase names."""

    pump: TunnelPump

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
                        gateway.release.wait(60)  # the client reads the first piece before the second exists
                    self.wfile.write(b"0\r\n\r\n")
                elif self.path == "/wait":
                    gateway.waiting.set()
                    ok = gateway.arrived.wait(60)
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
                elif self.path == "/broken":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"b\r\ndata: one\n\n\r\n")
                    self.wfile.flush()
                    self.close_connection = True
                elif self.path == "/sse50":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for index in range(50):
                        chunk = f"data: {index}\n\n".encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                elif self.path == "/json1k":
                    body = json.dumps({"pad": "x" * 1024}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = serve(Handler)
        self.port = self.server.server_port

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def relay_command(tmp_path: Path) -> list[str]:
    secret_file = tmp_path / "secret"
    secret_file.write_text("s3cret")
    return [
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
    ]


@contextmanager
def standalone_relay(command: list[str], port: int, limit: float | None = None) -> Iterator[tuple[int, int]]:
    relay = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        # The relay binds both ports before it names them, so no other process can take them.
        assert relay.stdout is not None
        ready = re.fullmatch(r"relay ready port=(\d+) tunnel-port=(\d+)", relay.stdout.readline().strip())
        assert ready is not None
        local_port, tunnel_port = int(ready[1]), int(ready[2])
        assert 0 not in (local_port, tunnel_port) and local_port != tunnel_port
        pump = TunnelPump(
            f"http://127.0.0.1:{tunnel_port}", "s3cret", LoopbackPort(port), pollers=3, answer_seconds=limit
        )
        try:
            pump.start(timeout=60)
            yield local_port, tunnel_port
        finally:
            pump.stop()
    finally:
        relay.kill()
        relay.wait()


@pytest.fixture
def tunnel(tmp_path: Path):
    """A gateway, the relay in front of it on another port, and a pump between them."""
    with closing(Gateway()) as gateway, standalone_relay(relay_command(tmp_path), gateway.port) as ports:
        try:
            yield (gateway, *ports)
        finally:
            gateway.release.set()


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


def recording_server(received: list[dict[str, str]]) -> ThreadingHTTPServer:
    """Record any requests which reach a different port from the one specified."""

    class Target(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            received.append(dict(self.headers.items()))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            self.do_GET()

    return serve(Target)


@contextmanager
def forwarded(
    relay: Relay,
    tunnel_handler: type[BaseHTTPRequestHandler],
    port: int,
    *,
    pollers: int = 1,
    tunnel_headers: Mapping[str, str] | None = None,
    limit: float | None = None,
) -> Iterator[tuple[TunnelPump, str]]:
    local_server, tunnel_server = serve(relay.local_handler()), serve(tunnel_handler)
    pump = TunnelPump(
        f"http://127.0.0.1:{tunnel_server.server_port}",
        "test-secret",
        LoopbackPort(port),
        pollers=pollers,
        tunnel_headers=tunnel_headers,
        answer_seconds=limit if limit is not None else relay.answer_seconds,
    )
    try:
        pump.start(timeout=60)
        assert pump.failure is None
        yield pump, f"http://127.0.0.1:{local_server.server_port}"
    finally:
        pump.stop()
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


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
    with (
        closing(Gateway()) as gateway,
        forwarded(relay, tunnel_handler, gateway.port, pollers=pollers, tunnel_headers=tunnel_headers) as session,
    ):
        gateway.pump, url = session
        try:
            yield gateway, url
        finally:
            gateway.release.set()


#: The traffic access token of a private sandbox in these tests.
TRAFFIC_TOKEN = "traffic-token"


@pytest.mark.integration
def test_standalone_relay_recovers_after_rejection_and_truncation_with_three_requests_in_flight(tunnel) -> None:
    gateway, local_port, _ = tunnel
    reached: list[dict[str, str]] = []
    other = recording_server(reached)
    try:
        for target_form in ("@127.0.0.1:{port}/collect", "http://127.0.0.1:{port}/collect", "*"):
            connection = http.client.HTTPConnection("127.0.0.1", local_port, timeout=60)
            connection.putrequest("GET", target_form.format(port=other.server_port))
            connection.endheaders()
            response = connection.getresponse()
            assert response.status == 400 and b"is not a path of the Reef host's port" in response.read()
            connection.close()
    finally:
        other.shutdown()
        other.server_close()
    assert reached == gateway.received == []
    with (
        urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/broken", {}), timeout=60) as response,
        pytest.raises(http.client.IncompleteRead),
    ):
        response.read()
    request = post(f"http://127.0.0.1:{local_port}/echo", {"x": 1}, {"Authorization": "Bearer inside"})
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 201 and response.headers["Content-Type"] == "application/json"
        assert json.loads(response.read()) == {"body": {"x": 1}, "auth": "Bearer inside"}

    # A stream arrives piece by piece: the first is read while the gateway still holds the second back.
    with urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/stream", {}), timeout=60) as response:
        assert response.readline() == b"data: one\n"
        # A request that waits on another does not hold up the tunnel: a trial waits on the model calls it makes.
        waited: list[bytes] = []
        waiter = threading.Thread(
            target=lambda: waited.append(
                urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/wait", {}), timeout=90).read()
            )
        )
        waiter.start()
        assert gateway.waiting.wait(60)
        urllib.request.urlopen(post(f"http://127.0.0.1:{local_port}/arrive", {}), timeout=60).read()
        waiter.join(90)
        assert waited == [b"waited"]
        gateway.release.set()
        assert response.read() == b"\ndata: two\n\n"
    assert len(gateway.received) == 5


@pytest.mark.integration
def test_tunnel_authenticates_each_operation_before_dispatch(tunnel) -> None:
    gateway, _, tunnel_port = tunnel
    for path, data in (("/ready", None), ("/next", None), ("/reply/unknown", b"{}")):
        for secret in (None, "wrong"):
            headers = {} if secret is None else {"x-relay-secret": secret}
            request = urllib.request.Request(f"http://127.0.0.1:{tunnel_port}{path}", data=data, headers=headers)
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(request, timeout=60)
            assert refused.value.code == 403
    assert gateway.received == []
    ready = urllib.request.Request(f"http://127.0.0.1:{tunnel_port}/ready", headers={"x-relay-secret": "s3cret"})
    with urllib.request.urlopen(ready, timeout=60) as response:
        assert response.status == 200


@pytest.mark.parametrize("disconnect", [BrokenPipeError, ConnectionResetError])
def test_disconnected_client_during_timeout_releases_the_request_without_a_server_error(disconnect, monkeypatch):
    relay = Relay("test-secret", answer_seconds=0.01)
    handler = relay.local_handler()
    monkeypatch.setattr(handler, "disable_nagle_algorithm", False)  # A socket pair has no TCP options.
    reply = Mock(side_effect=disconnect)
    monkeypatch.setattr(handler, "send_error", reply)
    client, server = socket.socketpair()
    with client, server:
        client.sendall(b"POST /model HTTP/1.1\r\nHost: relay\r\nContent-Length: 0\r\n\r\n")
        client.shutdown(socket.SHUT_WR)
        handler(server, ("127.0.0.1", 1), None)
    reply.assert_called_once_with(504, "Reef did not answer through the tunnel")
    assert not relay.open and not relay.waiting and not relay.given


@pytest.mark.integration
def test_reset_poll_and_expired_upload_leave_the_relay_empty_and_ready_to_reuse(monkeypatch, capfd) -> None:
    monkeypatch.setattr(relay_module, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.2)
    relay = Relay("test-secret")
    polling = threading.Event()
    take = relay.take

    def noted_take():
        polling.set()
        value = take()
        finished.set()
        return value

    finished = threading.Event()
    local_server = serve(relay.local_handler())
    monkeypatch.setattr(relay, "take", noted_take)
    tunnel_server = ThreadingHTTPServer(("127.0.0.1", 0), relay.tunnel_handler())
    # The close of the server then waits for the thread of the poll.
    tunnel_server.daemon_threads = False
    threading.Thread(target=tunnel_server.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(("127.0.0.1", tunnel_server.server_port)) as poller:
            poller.sendall(b"GET /next HTTP/1.1\r\nHost: relay\r\nx-relay-secret: test-secret\r\n\r\n")
            # The poll runs before the server stops, so its answer is what the test checks.
            assert polling.wait(60), "the relay did not take the poll"
            # Close with a reset, so that the answer at the end of the poll finds the connection gone.
            poller.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        assert finished.wait(60)
        request = post(f"http://127.0.0.1:{local_server.server_port}/model", {"prompt": "x" * 65536})
        with pytest.raises(urllib.error.HTTPError) as expired:
            urllib.request.urlopen(request, timeout=60)
        assert expired.value.code == 504
        assert not relay.open
        assert not relay.waiting

        poll = urllib.request.Request(
            f"http://127.0.0.1:{tunnel_server.server_port}/next", headers={"x-relay-secret": "test-secret"}
        )
        with urllib.request.urlopen(poll, timeout=60) as response:
            assert response.status == 204
    finally:
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()
    assert "Traceback" not in capfd.readouterr().err

    relay.answer_seconds = 10
    with connected(relay, relay.tunnel_handler()) as (gateway, url):
        with urllib.request.urlopen(post(f"{url}/echo", {"fresh": True}), timeout=60) as reply:
            assert json.loads(reply.read())["body"] == {"fresh": True}
        assert len(gateway.received) == 1


@pytest.mark.integration
def test_acknowledgement_loss_after_eof_and_midstream_does_not_poison_the_next_stream(monkeypatch) -> None:
    drop_at = "start"
    relay = Relay("test-secret")
    handler = relay.tunnel_handler()
    dropped: list[str] = []

    def loss_recorded() -> bool:
        return drop_at in dropped

    class LoseAcknowledgement(handler):
        def answer(self, status: int, body: bytes = b"") -> None:
            if drop_at == "after_eof" and self.path.startswith("/reply/") and status == 200 and drop_at not in dropped:
                dropped.append("after_eof")
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            super().answer(status, body)

        def handle_stream_reply(self, reader) -> None:
            if drop_at == "mid_stream" and drop_at not in dropped:
                dropped.append("mid_stream")
                request_id = self.path[len("/reply/") :]
                with relay.lock:
                    pending = relay.open.get(request_id)
                assert pending is not None
                pending.pieces.put(
                    {"status": 200, "headers": {"Content-Type": "text/event-stream"}, "data": b"data: one\n\n"}
                )
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            super().handle_stream_reply(reader)

    with connected(relay, LoseAcknowledgement) as (gateway, local_url):
        gateway.release.set()
        # Depending on timing, aiohttp can lose its protocol before reading the acknowledgement.
        # Force this once, then let the abort and every later request use the real connection.
        send = tunnel_module.ClientSession.post

        def disconnected(*args, **kwargs):
            if not dropped:
                dropped.append("start")
                raise AttributeError("protocol gone")
            return send(*args, **kwargs)

        monkeypatch.setattr(tunnel_module.ClientSession, "post", disconnected)
        with pytest.raises(urllib.error.HTTPError) as aborted:
            urllib.request.urlopen(post(f"{local_url}/stream", {}), timeout=10)
        with closing(aborted.value):
            assert aborted.value.code == 502
        for drop_at in ("after_eof", "mid_stream"):
            with urllib.request.urlopen(post(f"{local_url}/stream", {}), timeout=60) as response:
                if drop_at == "after_eof":
                    assert response.read() == b"data: one\n\ndata: two\n\n"
                else:
                    with pytest.raises(http.client.IncompleteRead):
                        response.read()
            # The client has the whole content before the relay answers the post that carried it.
            wait_until(loss_recorded)
            with urllib.request.urlopen(post(f"{local_url}/stream", {}), timeout=60) as response:
                assert response.read() == b"data: one\n\ndata: two\n\n"
        assert dropped == ["start", "after_eof", "mid_stream"] and len(gateway.received) == 5


@pytest.mark.integration
def test_length_rewriting_proxy_delivers_one_post_per_reply_and_evicts_only_old_completed_ids(monkeypatch) -> None:
    reply_posts: list[str] = []
    # Let the last idle GET finish during teardown, before another test captures stderr.
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.2)
    # A proxy that has the whole chunked reply before it sends the headers on can give it a Content-Length.
    relay = Relay("test-secret")
    relay_server = serve(relay.tunnel_handler())
    framings: list[tuple[str, int]] = []

    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send_on(self, body: bytes) -> None:
            connection = http.client.HTTPConnection("127.0.0.1", relay_server.server_port, timeout=60)
            try:
                sent = {
                    name: value
                    for name, value in self.headers.items()
                    if name.lower() not in ("host", "transfer-encoding", "content-length")
                }
                connection.request(self.command, self.path, body=body or None, headers=sent)
                answer = connection.getresponse()
                data = answer.read()
            finally:
                connection.close()
            if self.command == "POST":
                reply_posts.append(self.path.removeprefix("/reply/"))
                framings.append((self.headers["Transfer-Encoding"], answer.status))
            self.send_response(answer.status)
            if answer.status != 204:
                self.send_header("Content-Type", answer.getheader("Content-Type", ""))
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:  # A 204 has no body. The stopped pump can already have closed its poll.
                self.wfile.write(data)

        def do_GET(self) -> None:
            self.send_on(b"")

        def do_POST(self) -> None:
            body = b""
            while size := int(self.rfile.readline(), 16):
                body += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
            self.send_on(body)

        def log_message(self, *args) -> None:
            pass

    try:
        with connected(relay, Proxy) as (gateway, local_url):
            with urllib.request.urlopen(post(f"{local_url}/echo", {"n": 1}), timeout=60) as response:
                assert response.status == 201
                assert json.loads(response.read())["body"] == {"n": 1}
            assert len(gateway.received) == 1
            wait_until(lambda: framings == [("chunked", 200)])
            with urllib.request.urlopen(post(f"{local_url}/sse50", {}), timeout=60) as r:
                body = r.read()
            assert body == b"".join(f"data: {i}\n\n".encode() for i in range(50))
            with urllib.request.urlopen(post(f"{local_url}/json1k", {}), timeout=60) as r:
                assert json.loads(r.read()) == {"pad": "x" * 1024}
            pump = gateway.pump
            wait_until(lambda: not pump.active and len(pump.completed) == 3)
            assert list(pump.completed) == reply_posts
            assert framings == [("chunked", 200)] * 3
            assert len(gateway.received) == 3
        # The pump thread has stopped. Exercise both age and count eviction independently.
        future = pump.loop.time() + 600
        for index in range(pump.MAX_COMPLETED_REQUESTS + 50):
            pump.completed[f"old-{index}"] = future
        pump.evict_completed()
        assert list(pump.completed) == [f"old-{i}" for i in range(50, pump.MAX_COMPLETED_REQUESTS + 50)]
        pump.completed["old-50"] = pump.loop.time()
        pump.evict_completed()
        assert "old-50" not in pump.completed and len(pump.completed) == pump.MAX_COMPLETED_REQUESTS - 1
    finally:
        relay_server.shutdown()
        relay_server.server_close()


@pytest.mark.integration
@pytest.mark.parametrize("is_inline", [False, True])
def test_bridge_subprocess_replays_a_piece_and_finishes_the_reply_without_repeating_bytes(
    tmp_path: Path, is_inline: bool
) -> None:
    relay = Relay("test-secret")
    local_server, tunnel_server = serve(relay.local_handler()), serve(relay.tunnel_handler())
    secret, piece = tmp_path / "secret", tmp_path / "piece.json"
    secret.write_text("test-secret")
    answers: list[tuple[int, bytes]] = []

    def exchange(*reply: str) -> str:
        command = [sys.executable, bridge_client.__file__, str(tunnel_server.server_port), str(secret), *reply]
        return subprocess.run(command, capture_output=True, text=True, timeout=60, check=True).stdout

    def call() -> None:
        with urllib.request.urlopen(
            post(f"http://127.0.0.1:{local_server.server_port}/echo", {}), timeout=60
        ) as reply:
            answers.append((reply.status, reply.read()))

    caller = threading.Thread(target=call)
    caller.start()
    try:
        request = json.loads(exchange())
        assert request["path"] == "/echo"
        for number, chunk in ((0, b"from "), (0, b"from "), (1, b"the bridge")):
            data = base64.b64encode(chunk).decode()
            piece.write_text(
                json.dumps({"status": 201, "headers": {}, "data": data, "end": number == 1, "sequence": number})
            )
            relay.enqueue("GET", "/next-call", {}, b"")
            reply = piece.read_text() if is_inline else str(piece)
            assert json.loads(exchange(request["id"], reply))["path"] == "/next-call"
            assert piece.exists() == is_inline
        caller.join(60)
        assert answers == [(201, b"from the bridge")]
        wait_until(lambda: request["id"] not in relay.open)
        # The relay no longer knows the request and answers 410, as for a try that already arrived.
        relay.enqueue("GET", "/next-call", {}, b"\xff" * 3_000_000)
        last = json.loads(exchange(request["id"], piece.read_text() if is_inline else str(piece)))
        assert base64.b64decode(last["body"]) == b"\xff" * 3_000_000
        secret.write_text("another-secret")
        with pytest.raises(subprocess.CalledProcessError) as refused:
            exchange()
        assert "the relay answered 403" in refused.value.stderr
    finally:
        for server in (local_server, tunnel_server):
            server.shutdown()
            server.server_close()


@pytest.mark.integration
def test_lost_handout_then_repeated_slow_handouts_reach_the_gateway_once_each(monkeypatch) -> None:
    offered: list[str] = []
    # The pump's first poll loses the answer that carried the request, as a failed sandbox exchange does.
    monkeypatch.setattr(relay_module, "REOFFER_SECONDS", 0.1)
    relay = Relay("test-secret")
    lost: list[str] = []

    class LoseHandout(relay.tunnel_handler()):
        def answer(self, status: int, body: bytes = b"") -> None:
            if self.path == "/next" and status == 200:
                offered.append(json.loads(body)["path"])
            if self.path == "/next" and status == 200 and not lost:
                lost.append(json.loads(body)["id"])
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            super().answer(status, body)

    waited: list[bytes] = []
    with connected(relay, LoseHandout, pollers=3) as (gateway, local_url):
        with urllib.request.urlopen(post(f"{local_url}/echo", {"x": 1}), timeout=60) as response:
            assert response.status == 201 and json.loads(response.read())["body"] == {"x": 1}
        assert len(lost) == 1
        assert len(gateway.received) == 1
        assert offered.count("/echo") >= 2
        waiter = threading.Thread(
            target=lambda: waited.append(urllib.request.urlopen(post(f"{local_url}/wait", {}), timeout=60).read())
        )
        waiter.start()
        assert gateway.waiting.wait(60)
        # The relay gives the unanswered request out again several times while the gateway holds it.
        wait_until(lambda: offered.count("/wait") >= 3)
        urllib.request.urlopen(post(f"{local_url}/arrive", {}), timeout=60).read()
        waiter.join(60)
        assert waited == [b"waited"]
        assert len(gateway.received) == 3
        wait_until(lambda: not relay.open)
        assert not relay.given and not relay.waiting


@pytest.mark.integration
def test_private_relay_retries_refusals_and_redirects_without_leaking_headers_or_replaying_the_call() -> None:
    """A redirect from the relay's address fails the one request it answers. Neither the provider's token nor the
    relay's secret reaches the redirect's target, and an answer the relay did not take never counts as delivered."""
    relay = Relay("test-secret")
    redirected: list[str] = []
    stolen: list[dict[str, str]] = []

    target = recording_server(stolen)
    refused: list[str] = []
    seen: list[tuple[str, str | None, str | None]] = []

    class PrivatePort(relay.tunnel_handler()):
        def allowed(self) -> bool:
            token = self.headers.get(TRAFFIC_ACCESS_TOKEN_HEADER)
            seen.append((self.path.split("/")[1], token, self.headers.get("x-relay-secret")))
            if token != TRAFFIC_TOKEN:
                self.answer(403)
                return False
            path = self.path.split("/")[1]
            if path == "ready" and not refused:
                refused.append(self.path)
                self.answer(502)
                return False
            if path in redirected or (path == "reply" and not redirect_reply.is_set()):
                return super().allowed()
            redirected.append(path)
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/collect")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False

    tunnel_headers = {TRAFFIC_ACCESS_TOKEN_HEADER: TRAFFIC_TOKEN}
    redirect_reply = threading.Event()
    try:
        with connected(relay, PrivatePort, tunnel_headers=tunnel_headers) as (gateway, local_url):
            request = post(f"{local_url}/echo", {"x": 1}, {"Authorization": "Bearer in"})
            with urllib.request.urlopen(request, timeout=60) as response:
                assert json.loads(response.read()) == {"body": {"x": 1}, "auth": "Bearer in"}
            redirect_reply.set()
            # The relay did not take the answer's first piece, so the process gets an error and not the answer.
            with pytest.raises(urllib.error.HTTPError) as failed:
                urllib.request.urlopen(request, timeout=60)
            assert failed.value.code == 502
            failed.value.close()
            with urllib.request.urlopen(request, timeout=60) as response:
                assert json.loads(response.read()) == {"body": {"x": 1}, "auth": "Bearer in"}
    finally:
        target.shutdown()
        target.server_close()
    assert refused == ["/ready"] and sorted(redirected) == ["departed", "next", "ready", "reply"]
    assert stolen == []
    assert {path for path, _, _ in seen} == {"ready", "next", "departed", "reply"}
    assert all(token == TRAFFIC_TOKEN and secret == "test-secret" for _, token, secret in seen)
    # The Reef port gets the process's request only: neither the provider's token nor the relay's secret.
    assert len(gateway.received) == 3
    for received in gateway.received:
        assert received["authorization"] == "Bearer in"
        assert TRAFFIC_ACCESS_TOKEN_HEADER not in received and "x-relay-secret" not in received


@pytest.mark.property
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
    # The message may name the offending header but never its value.
    for headers in (tunnel_headers, {name.swapcase(): value for name, value in reversed(tunnel_headers.items())}):
        with pytest.raises(ValueError, match=message) as refused:
            TunnelPump("https://relay.example", "test-secret", LoopbackPort(9000), tunnel_headers=headers)
        assert not any(value and value in str(refused.value) for value in headers.values())


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.text(alphabet="abc é.-_", min_size=1, max_size=14), st.text(max_size=80), st.binary(max_size=100))
@example("abc", "it's here", b"A")
def test_sandbox_round_trip_preserves_tree_bytes_and_shell_argument_boundaries(
    name: str, prompt: str, contents: bytes
) -> None:
    with TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        root = tmp_path / f"reef-agent-{name}"
        (root / "workspace" / "harness" / "skills").mkdir(parents=True)
        (root / "workspace" / "harness" / "skills" / "a.md").write_bytes(contents)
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
        assert (copy / "workspace/harness/skills/a.md").read_bytes() == contents
        assert (copy / "pi-agent/models.json").read_text() == "{}"
        # A member that would land outside the directory, or link there, is left out and the rest still comes back:
        # pulseaudio leaves such a link in a trial's home when an extension plays sound.
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            archive.addfile(tarfile.TarInfo("../escape"), io.BytesIO(b""))
            for name in (".config", ".config/pulse", "pi-agent", "pi-agent/sessions"):
                directory = tarfile.TarInfo(name)
                directory.type = tarfile.DIRTYPE
                archive.addfile(directory)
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
        ["/opt/agents/pi", "--mode", "json", "-p", prompt],
        {"HOME": str(root), "PI_CODING_AGENT_DIR": f"{root}/pi-agent", "PATH": "/host/bin", "REEF_TOKEN": "t"},
        root,
    )
    target_root = f"/home/user/reef/{root.name}"
    assert remote_root(root) == target_root
    assert shlex.split(command) == ["/opt/agents/pi", "--mode", "json", "-p", prompt]
    if prompt == "it's here":
        assert command == "/opt/agents/pi --mode json -p 'it'\"'\"'s here'"
    assert env == {
        "HOME": target_root,
        "PI_CODING_AGENT_DIR": f"{target_root}/pi-agent",
        "REEF_TOKEN": "t",
    }
    assert template_alias("pi", "0.84.2") == "reef-pi-0-84-2-runs-v1"


@pytest.mark.integration
def test_an_e2b_executor_needs_its_key() -> None:
    for variable in ("E2B_API_KEY", "DEPLOYMENT_E2B_KEY"):
        section = {"e2b_api_key_env": variable}
        with pytest.raises(SandboxUnavailableError, match="E2B_API_KEY"):
            E2BExecutor.from_config(section, {variable: "  "}).preflight()
        executor = E2BExecutor.from_config(section, {variable: " sk-e2b "})
        assert executor.api_key == "sk-e2b" and "sk-e2b" not in repr(executor)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.permutations(range(4)), st.integers(1, 4))
@example([0, 1, 2, 3], 4)
def test_failed_sandbox_sweep_retries_all_and_only_owned_leftovers_across_pages(order, page_size):
    tmp_path = Path("/tmp")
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
        # A sandbox that this process started after a failed sweep is no leftover.
        SimpleNamespace(
            sandbox_id="live",
            metadata={"reef": "sandbox", "reef_owner": mine, "reef_process": remote_executor.PROCESS_ID},
        ),
    ]
    queries, killed, unreachable = [], [], {"left-1"}
    # A stop waits for the other one: Reef sends them at the same time.
    stopping = threading.Barrier(2)

    class Pages:
        has_next = True

        def next_items(self):
            result = [running[index] for index in order[self.offset : self.offset + page_size]]
            self.offset += page_size
            self.has_next = self.offset < len(order)
            return result

        offset = 0

    def listing(query=None, **opts):
        queries.append((query.metadata, opts["api_key"]))
        return Pages()

    def kill(sandbox_id, **opts):
        stopping.wait(timeout=60)
        if sandbox_id in unreachable:
            raise OSError("connection lost")
        killed.append(sandbox_id)
        return True

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(e2b.Sandbox, "list", staticmethod(listing))
        monkeypatch.setattr(e2b.Sandbox, "kill", staticmethod(kill))

        executor = E2BExecutor(api_key="k", owner=mine)
        assert executor.labels() == {"reef": "sandbox", "reef_owner": mine}
        monkeypatch.setattr(remote_executor, "REAPED_OWNERS", set())
        # After a stop that failed, the next sandbox looks for the leftovers again.
        with pytest.raises(OSError, match="connection lost"):
            executor.reap()
        executor.reap_once()
        assert killed == ["left-2", "left-2"] and len(queries) == 2
        unreachable.clear()
        killed.clear()
        queries.clear()
        executor.reap_once()
        assert sorted(killed) == ["left-1", "left-2"]
        # Once per process: the sandboxes it starts itself are never taken for leftovers.
        executor.reap_once()
        assert len(queries) == 1
        assert queries == [({"reef": "sandbox", "reef_owner": mine}, "k")]
        # No owner, no deployment to speak for: nothing is listed or stopped.
        E2BExecutor(api_key="k").reap_once()
        assert E2BExecutor(api_key="k").reap() == 0 and len(queries) == 1


@pytest.mark.property
def test_a_listing_that_fails_on_a_later_page_still_stops_the_leftovers_it_found(monkeypatch) -> None:
    e2b = pytest.importorskip("e2b")
    killed = []

    class Pages:
        has_next, read = True, 0

        def next_items(self):
            self.read += 1
            if self.read == failed_page:
                raise OSError("listing failed")
            return [
                SimpleNamespace(sandbox_id=f"{owner}-{self.read}", metadata={"reef": "sandbox", "reef_owner": owner})
                for owner in ("team", "other")
            ]

    monkeypatch.setattr(e2b.Sandbox, "list", staticmethod(lambda query=None, **opts: Pages()))
    monkeypatch.setattr(e2b.Sandbox, "kill", staticmethod(lambda sandbox_id, **opts: killed.append(sandbox_id)))
    for failed_page in range(1, 5):
        killed.clear()
        with pytest.raises(OSError, match="listing failed"):
            E2BExecutor(api_key="k", owner="team").reap()
        assert sorted(killed) == [f"team-{i}" for i in range(1, failed_page)]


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

        def kill(self, *, request_timeout):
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
        assert renewed.wait(60), "the keeper never extended the sandbox deadline"
        assert extended[0] == 3600
    session.keeper.join(timeout=60)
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

    def kill(self, *, request_timeout: float) -> bool:
        return True


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.lists(st.one_of(st.none(), st.text(alphabet="abxy01-", min_size=1, max_size=10)), max_size=4))
def test_reused_executor_scopes_traffic_headers_to_each_new_sandbox(tokens: list[str | None]) -> None:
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

        def __init__(
            self, url: str, secret: str, destination: RelayDestination, *, tunnel_headers: dict[str, str]
        ) -> None:
            started.append((url, tunnel_headers))

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(e2b.Sandbox, "create", staticmethod(create))
        monkeypatch.setattr(remote_executor, "TunnelPump", RecordingPump)
        executor = E2BExecutor(api_key="fleet-api-key", template="reef-pi", forward_ports=(9000,))
        expected = []
        for traffic_access_token in (TRAFFIC_TOKEN, None, *tokens):
            executor.open().close()
            headers = {TRAFFIC_ACCESS_TOKEN_HEADER: traffic_access_token} if traffic_access_token else {}
            expected.append(("https://21080-sandbox-id.agentenv.example", headers))
            assert started == expected
            assert len(created) == len(started) and all("network" not in options for options in created)


@pytest.mark.integration
def test_malformed_length_never_allocates_a_relay_request() -> None:
    relay = Relay("test-secret")
    local = serve(relay.local_handler())
    tunnel = serve(relay.tunnel_handler())
    try:
        for server, path, extra in ((local, "/echo", b""), (tunnel, "/reply/abc", b"x-relay-secret: test-secret\r\n")):
            for length in (b"abc", b"-1", b"-2048", b"1.5"):
                with socket.create_connection(("127.0.0.1", server.server_port), timeout=60) as sock:
                    sock.sendall(
                        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n".encode()
                        + extra
                        + b"Content-Length: "
                        + length
                        + b"\r\nConnection: close\r\n\r\n{}"
                    )
                    response = http.client.HTTPResponse(sock)
                    with response:
                        response.begin()
                        assert response.status == 400
                assert not relay.open and not relay.waiting and not relay.given
    finally:
        for server in (local, tunnel):
            server.shutdown()
            server.server_close()


@pytest.mark.integration
def test_a_request_whose_reply_never_reaches_the_relay_reaches_the_gateway_once(monkeypatch) -> None:
    # The relay gives the request out again until its process gives up, long after a delivered reply is forgotten.
    monkeypatch.setattr(relay_module, "REOFFER_SECONDS", 0.2)
    monkeypatch.setattr(TunnelPump, "COMPLETED_RETENTION_S", 0.0)
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.1)

    def check_delivery(answer_seconds: float | None) -> None:
        relay = Relay("test-secret", answer_seconds=answer_seconds)
        lost: list[str] = []
        reoffers: list[str] = []

        class LoseEachReply(relay.tunnel_handler()):
            def handle_stream_reply(self, reader) -> None:
                lost.append(self.path)
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)

            def answer(self, status: int, body: bytes = b"") -> None:
                if self.path == "/next" and status == 200 and len(lost) >= 4:
                    reoffers.append(json.loads(body)["id"])
                super().answer(status, body)

        with connected(relay, LoseEachReply, pollers=2) as (gateway, local_url):
            with closing(http.client.HTTPConnection(local_url.removeprefix("http://"), timeout=0.5)) as caller:
                caller.request("POST", "/echo", body=b"{}")
                # Observe two more offers after losing the reply and all three attempts to abort it.
                wait_until(lambda: len(reoffers) >= 2)
                with pytest.raises(TimeoutError):
                    caller.getresponse()
            assert len(gateway.received) == 1
            assert len(lost) == 4
            assert set(lost) == {f"/reply/{request_id}" for request_id in reoffers}

    check_delivery(None)
    check_delivery(60.0)


@pytest.mark.integration
def test_single_poller_aborts_a_stalled_upload_and_serves_a_new_call_before_it_unblocks(monkeypatch) -> None:
    monkeypatch.setattr(TunnelPump, "UPLOAD_STALL_S", 0.5)
    relay = Relay("test-secret")
    replies: list[str] = []
    hold = threading.Event()

    class LargeAnswer(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/small":
                self.send_response(204)
                self.end_headers()
                return
            piece = b"x" * (1 << 20)
            self.send_response(200)
            self.send_header("Content-Length", str(64 * len(piece)))
            self.end_headers()
            try:
                for _ in range(64):
                    self.wfile.write(piece)
            except OSError:
                pass

        def log_message(self, *args) -> None:
            pass

    class StopReadingTheFirstReply(relay.tunnel_handler()):
        def handle_stream_reply(self, reader) -> None:
            replies.append(self.path)
            if len(replies) == 1:
                hold.wait(120)
                self.close_connection = True
                return
            super().handle_stream_reply(reader)

    gateway_server = serve(LargeAnswer)
    try:
        with forwarded(relay, StopReadingTheFirstReply, gateway_server.server_port) as (pump, url):
            with pytest.raises(urllib.error.HTTPError) as failed:
                urllib.request.urlopen(post(f"{url}/large", {}), timeout=10)
            with closing(failed.value):
                assert failed.value.code == 502
            wait_until(lambda: len(replies) == 2 and not pump.active)
            assert replies[0] == replies[1]
            with urllib.request.urlopen(post(f"{url}/small", {}), timeout=10) as recovered:
                assert recovered.status == 204 and recovered.read() == b""
            wait_until(lambda: len(replies) == 3 and not pump.active)
            assert replies[2] != replies[1]
            assert not hold.is_set()
    finally:
        hold.set()
        gateway_server.shutdown()
        gateway_server.server_close()


@pytest.mark.integration
def test_answer_deadline_distinguishes_pump_timeout_from_trial_outcome_in_process_and_on_cli(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(relay_module, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(tunnel_module, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(relay_module, "POLL_SECONDS", 0.05)
    payload = json.dumps({"ran": True, "timed_out": "the trial ran past its 4000 s limit"}).encode()

    class DelayedGateway(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/trial":
                time.sleep(0.2)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    gateway_server = serve(DelayedGateway)
    try:
        # Both the relay and the pump honor an explicit answer_seconds above the module default.
        for limit in (0.05, 2.0):
            relay = Relay("test-secret", answer_seconds=2.0)
            with forwarded(relay, relay.tunnel_handler(), gateway_server.server_port, limit=limit) as (_, url):
                started = time.monotonic()
                if limit == 0.05:
                    with pytest.raises(urllib.error.HTTPError) as failed:
                        urllib.request.urlopen(post(f"{url}/trial", {}), timeout=10)
                    assert failed.value.code == 502
                    failed.value.close()
                else:
                    with urllib.request.urlopen(post(f"{url}/trial", {}), timeout=10) as r:
                        assert r.status == 200 and json.loads(r.read()) == json.loads(payload)
                    assert time.monotonic() - started >= 0.15
                    with urllib.request.urlopen(post(f"{url}/fast", {}), timeout=10) as r:
                        assert r.status == 200 and json.loads(r.read()) == json.loads(payload)
        command = [*relay_command(tmp_path), "--answer-seconds"]
        for bad_limit in ("0", "-1", "nan", "inf"):
            bad = subprocess.run([*command, bad_limit], capture_output=True, text=True, timeout=10, check=False)
            assert bad.returncode != 0
        with (
            standalone_relay([*command, "2.0"], gateway_server.server_port, 2.0) as ports,
            urllib.request.urlopen(post(f"http://127.0.0.1:{ports[0]}/trial", {}), timeout=10) as r,
        ):
            assert r.status == 200 and json.loads(r.read()) == json.loads(payload)
    finally:
        gateway_server.shutdown()
        gateway_server.server_close()

    for bad_value in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="answer_seconds"):
            Relay("test-secret", answer_seconds=bad_value)
        with pytest.raises(ValueError, match="answer_seconds"):
            TunnelPump("http://127.0.0.1:1", "test-secret", LoopbackPort(1), answer_seconds=bad_value)

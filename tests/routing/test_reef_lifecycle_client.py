"""Private lifecycle calls reach the REEF child only over its Unix socket."""

import contextlib
import json
import math
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from itertools import product
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from types import SimpleNamespace

import pytest
from tests.support.polling import wait_until

import reef.routing.managed.reef_lifecycle_client as client_module
from reef.routing.managed.reef_lifecycle_client import (
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
    RoutingControlTimeoutError,
    UnixHTTPConnection,
    lifecycle_status,
)


def status_json(revision: int = -1, **changes: object) -> dict[str, object]:
    """A closed child's status in its wire form, with ``changes`` applied unchecked."""
    status = LifecycleStatus("test", "generation", "snapshot", "", False, False, revision, 0, 0, 0, 0, 0, 0, False)
    return {**status.to_json(), **changes}


class UnixHTTPServer(ThreadingUnixStreamServer):
    """A threaded HTTP server on a Unix socket whose handler threads never block process exit."""

    daemon_threads = True


class SlowChild:
    """A lifecycle endpoint that applies each revision once and answers request ``n`` after ``delays[n]`` seconds.

    A request after the last delay is answered at once, with a closed child's status at its last applied
    revision. ``bodies`` lists every request body in arrival order, repeats included, and ``applied`` each
    revision when it was first seen. ``reply`` is False to close each connection without any answer;
    ``reply_body`` replaces the status, so malformed replies stay possible. With ``headers_first`` the status
    line and headers go out at once and only the body waits; ``closed`` then records, for each waiting request, whether the client closed its connection meanwhile.
    ``protocol`` is the HTTP version it answers with. ``handler`` makes a request handler class bound to
    this child; ``serving`` serves it on a temporary Unix socket and shuts it down.
    """

    def __init__(
        self,
        delays: list[float],
        *,
        reply: bool = True,
        reply_body: bytes | None = None,
        protocol: str = "HTTP/1.0",
        headers_first: bool = False,
    ) -> None:
        self.delays = delays
        self.reply = reply
        self.reply_body = reply_body
        self.protocol = protocol
        self.headers_first = headers_first
        self.bodies: list[bytes] = []
        self.applied: list[int] = []
        self.closed: list[bool] = []
        self.revision = -1
        self.lock = threading.Lock()

    def handler(self) -> type[BaseHTTPRequestHandler]:
        child = self

        class Handler(BaseHTTPRequestHandler):
            """One connection to this child: it records the request in ``child`` and answers as configured."""

            protocol_version = child.protocol

            def do_GET(self) -> None:
                self.answer(b"")

            def do_POST(self) -> None:
                self.answer(self.rfile.read(int(self.headers["Content-Length"])))

            def answer(self, body: bytes) -> None:
                with child.lock:
                    index = len(child.bodies)
                    child.bodies.append(body)
                    # A candidate check has no revision and applies nothing.
                    revision = json.loads(body).get("control_revision", child.revision) if body else child.revision
                    if revision > child.revision:
                        child.revision = revision
                        child.applied.append(revision)
                    reply = child.reply_body or json.dumps(status_json(child.revision)).encode()
                delay = child.delays[index] if index < len(child.delays) else 0
                if not child.headers_first:
                    time.sleep(delay)
                if not child.reply:
                    return
                # The client may have stopped waiting and closed the connection.
                with contextlib.suppress(OSError):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(reply)))
                    self.end_headers()
                    if child.headers_first and delay:
                        self.connection.settimeout(delay)
                        try:
                            closed = self.connection.recv(1) == b""
                        except TimeoutError:
                            closed = False
                        child.closed.append(closed)
                        if closed:
                            return
                    self.wfile.write(reply)

            def finish(self) -> None:
                with contextlib.suppress(OSError):
                    super().finish()

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Handler


@contextlib.contextmanager
def serving(child: SlowChild) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="reef-ctl-") as directory:
        path = Path(directory) / "control.sock"
        server = UnixHTTPServer(str(path), child.handler())
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield path
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


class RecordingClient(ReefLifecycleClient):
    """A client that records each attempt: in ``attempt_ends``, the time on the ``time.monotonic`` clock at which it
    must end, and in ``allowances``, the seconds left before that time at its start. The tests check these limits and
    not the time that an attempt takes, which a slow machine makes longer."""

    def __init__(self, path: Path, *, timeout_seconds: float, open_timeout_seconds: float) -> None:
        super().__init__(
            path,
            "test",
            "generation",
            "private-test-token",
            timeout_seconds=timeout_seconds,
            open_timeout_seconds=open_timeout_seconds,
        )
        self.attempt_ends: list[float] = []
        self.allowances: list[float] = []

    def exchange(
        self, method: str, path: str, body: bytes | None, end: float, *, refusal_bytes: int = 0
    ) -> tuple[int, bytes]:
        self.attempt_ends.append(end)
        self.allowances.append(end - time.monotonic())
        return super().exchange(method, path, body, end, refusal_bytes=refusal_bytes)


def client_for(path: Path, *, timeout_seconds: float = 0.2, open_timeout_seconds: float = 30.0) -> RecordingClient:
    return RecordingClient(path, timeout_seconds=timeout_seconds, open_timeout_seconds=open_timeout_seconds)


@pytest.mark.integration
@pytest.mark.parametrize("action", [None, "close"])
def test_a_reply_that_times_out_is_requested_again_with_the_same_bytes_and_applied_once(action: str | None) -> None:
    child = SlowChild([5.0])
    with serving(child) as path:
        client = client_for(path)
        status = client.request(action)
    # The first attempt's reply came too late; the second, on a new connection, read the same revision.
    expected_revision = -1 if action is None else 1
    assert status == LifecycleStatus.from_json(status_json(expected_revision))
    # On a slow machine, the second attempt can time out too.
    assert len(child.bodies) >= 2 and len(set(child.bodies)) == 1
    assert child.applied == ([] if action is None else [1])


@pytest.mark.integration
def test_persistent_timeouts_end_after_three_attempts_of_the_ordinary_allowance() -> None:
    child = SlowChild([1.0, 1.0, 1.0])
    with serving(child) as path:
        client = client_for(path)
        started = time.monotonic()
        with pytest.raises(RoutingControlError, match="timed out") as error:
            client.request("close")
        elapsed = time.monotonic() - started
        wait_until(lambda: len(child.bodies) == 3)
    assert error.value.retryable
    assert len(set(child.bodies)) == 1 and child.applied == [1]
    assert len(client.allowances) == 3 and max(client.allowances) <= 0.2
    assert elapsed >= 0.6


@pytest.mark.integration
@pytest.mark.parametrize(
    ("reply", "failure", "retryable"),
    [({"reply": False}, "request failed", True), ({"reply_body": b"not json"}, "not a lifecycle status", False)],
    ids=["no_reply", "invalid_json"],
)
def test_only_a_timeout_is_requested_again(reply: dict[str, bool | bytes], failure: str, retryable: bool) -> None:
    """HTTP statuses other than 200 are checked, also with a single request, in the socket test below."""
    child = SlowChild([], **reply)
    with serving(child) as path, pytest.raises(RoutingControlError, match=failure) as error:
        # Time enough for a busy machine: an attempt that times out is sent again.
        client_for(path, timeout_seconds=10.0).request("close")
    assert not isinstance(error.value, RoutingControlTimeoutError)
    assert error.value.retryable is retryable
    assert len(child.bodies) == 1


@pytest.mark.integration
def test_invalid_child_replies_do_not_retry_or_poison_the_next_revision() -> None:
    valid = status_json(1)
    malformed = [
        status_json(1, unexpected=True),
        status_json(1, stopping=True, accepting=True),
        status_json(1, pending_writes=0, drain_pending_writes=1),
        status_json(1, router_config_hash="not-a-runtime-hash"),
    ]
    for field, value in valid.items():
        # bool and int compare equal in Python but are distinct wire types.
        if type(value) is bool:
            malformed.append({**valid, field: int(value)})
        if type(value) is int:
            malformed.append({**valid, field: bool(value)})
        malformed.append({name: v for name, v in valid.items() if name != field})
    child = SlowChild([])
    with serving(child) as path:
        client = client_for(path, timeout_seconds=10.0)
        for reply in malformed:
            child.reply_body = json.dumps(reply).encode()
            sent = len(child.bodies)
            with pytest.raises(RoutingControlError, match="not a lifecycle status") as error:
                client.request("close")
            assert not isinstance(error.value, RoutingControlTimeoutError) and not error.value.retryable
            assert len(child.bodies) == sent + 1
        child.reply_body = None
        status = client.request("close")
        assert status.control_revision == child.revision
        assert child.applied == list(range(1, len(malformed) + 2))


@pytest.mark.integration
@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
def test_each_attempt_whose_body_times_out_closes_its_reply_and_the_retries_end_at_the_callers_deadline(
    protocol: str,
) -> None:
    """Headers arrive at once but no body does. An HTTP/1.0 reply holds the connection's socket by itself."""
    child = SlowChild([3.0, 3.0, 3.0], protocol=protocol, headers_first=True)
    with serving(child) as path:
        client = client_for(path)
        deadline = time.monotonic() + 0.5
        with pytest.raises(RoutingControlTimeoutError) as error:
            client.request("close", deadline=deadline)
        ended = time.monotonic()
        # The error held here keeps the client's frames alive; no reply socket may stay open with it.
        wait_until(lambda: len(child.closed) == len(client.attempt_ends))
        assert error.value.retryable
    assert all(child.closed)
    assert len(set(child.bodies)) == 1 and child.applied == [1]
    # Two ordinary 0.2-second attempts, then the 0.1 seconds left in the phase. A slow machine has time for fewer.
    assert 1 <= len(client.attempt_ends) <= 3 and max(client.allowances) <= 0.2
    assert max(client.attempt_ends) <= deadline <= ended


@pytest.mark.integration
def test_each_blocking_step_gets_only_the_time_left_before_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now))
    with serving(SlowChild([])) as path:
        connection = UnixHTTPConnection(path, deadline=now + 8.0)
        with contextlib.closing(connection):
            connection.connect()
            assert connection.connected_socket is not None
            assert connection.connected_socket.gettimeout() == 8.0
            now += 6.0
            connection.limit_next_step()
            assert connection.connected_socket.gettimeout() == 2.0
            now += 2.0
            with pytest.raises(TimeoutError, match="deadline passed"):
                connection.limit_next_step()


@pytest.mark.integration
def test_a_callers_deadline_ends_the_attempts_and_is_the_opens_deadline() -> None:
    child = SlowChild([1.0, 1.0, 1.0])
    with serving(child) as path:
        client = client_for(path, open_timeout_seconds=5)
        deadline = time.monotonic() + 0.3
        with pytest.raises(RoutingControlError, match="timed out"):
            client.request("open", deadline=deadline)
        # The caller's deadline ended the only attempt.
        assert client.attempt_ends == [deadline] and time.monotonic() >= deadline
        wait_until(lambda: len(child.bodies) == 1)
        # Without time left in the phase, nothing is sent.
        with pytest.raises(RoutingControlError, match="timed out"):
            client.request(deadline=time.monotonic())
    # The open's deadline is the caller's deadline, which ended its attempt.
    [body] = child.bodies
    assert json.loads(body)["open_deadline_monotonic"] == deadline


@pytest.mark.integration
def test_a_reply_within_the_callers_deadline_is_accepted() -> None:
    child = SlowChild([0.05])
    with serving(child) as path:
        assert client_for(path).request("close", deadline=time.monotonic() + 1).control_revision == 1


@pytest.mark.integration
@pytest.mark.parametrize("action", ["open", "abort_policy"])
def test_an_open_carries_the_end_of_its_first_attempt_and_every_retry_reuses_it(action: str) -> None:
    child = SlowChild([5.0])
    with serving(child) as path:
        client = client_for(path, timeout_seconds=10.0, open_timeout_seconds=0.3)
        started = time.monotonic()
        assert client.request(action, policy_close_revision=0).control_revision == 1
    first, retry = child.bodies
    assert first == retry
    assert json.loads(first)["policy_close_revision"] == 0
    deadline = json.loads(first)["open_deadline_monotonic"]
    # A retry waits at most the ordinary allowance and never moves the open's deadline.
    assert deadline == client.attempt_ends[0] >= started + 0.3 and client.allowances[0] <= 0.3
    assert child.applied == [1]


@pytest.mark.integration
@pytest.mark.parametrize(("status", "retryable"), [(200, None), (302, False), (409, True), (503, True)])
def test_control_uses_its_socket_ignores_proxies_and_never_follows_redirects(
    monkeypatch: pytest.MonkeyPatch, status: int, retryable: bool | None
) -> None:
    requests = []
    reply = json.dumps(status_json()).encode()

    class Handler(BaseHTTPRequestHandler):
        """Records each POST in ``requests`` and answers with the parametrized ``status``, maybe a redirect."""

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers["Authorization"], body))
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/credential-sink")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def address_string(self) -> str:
            return "control-socket"

        def log_message(self, format: str, *args: object) -> None:
            pass

    with tempfile.TemporaryDirectory(prefix="reef-ctl-") as directory:
        path = Path(directory) / "control.sock"
        server = UnixHTTPServer(str(path), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        client = ReefLifecycleClient(path, "test", "generation", "private-test-token")
        try:
            if status == 200:
                assert client.request("close") == LifecycleStatus.from_json(status_json())
            else:
                with pytest.raises(RoutingControlError, match=str(status)) as error:
                    client.request("close")
                assert error.value.retryable is retryable and error.value.status_code == status
            [(path_seen, authorization, body)] = requests
            assert path_seen == "/reef/lifecycle" and authorization == "Bearer private-test-token"
            assert b'"control_revision": 1' in body and b'"action": "close"' in body
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


@pytest.mark.integration
@pytest.mark.parametrize("late_step", ["on_time", "exchange", "decode"])
def test_a_candidate_check_confirmed_after_its_deadline_rejects_the_update(
    monkeypatch: pytest.MonkeyPatch, late_step: str
) -> None:
    """The child confirms the candidate, but the owner's clock passes the deadline right after one step."""
    clock = {"offset": 0.0}
    monkeypatch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + clock["offset"]))

    def then_late(function: Callable[..., object]) -> Callable[..., object]:
        def late(*arguments: object, **options: object) -> object:
            result = function(*arguments, **options)
            clock["offset"] = 60.0
            return result

        return late

    if late_step == "exchange":
        monkeypatch.setattr(ReefLifecycleClient, "exchange", then_late(ReefLifecycleClient.exchange))
    elif late_step == "decode":
        monkeypatch.setattr(client_module, "json", SimpleNamespace(dumps=json.dumps, loads=then_late(json.loads)))
    child = SlowChild([], reply_body=json.dumps({"snapshot_version": "candidate"}).encode())
    with serving(child) as path:
        client = client_for(path)

        def check() -> None:
            client.check_candidate("/m.yaml", "candidate", "current", deadline=time.monotonic() + 30)

        if late_step == "on_time":
            check()
        else:
            with pytest.raises(RoutingControlTimeoutError, match="after its deadline") as error:
                check()
            assert error.value.retryable is False
    # One attempt, which neither the client nor the child counts as a command.
    assert len(child.bodies) == 1 and child.applied == [] and client.revision == 0
    assert "control_revision" not in json.loads(child.bodies[0])


@pytest.mark.integration
def test_the_client_never_connects_over_tcp(tmp_path: Path) -> None:
    """A socket path that names a TCP listener's address is never dialed as TCP."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    try:
        port = listener.getsockname()[1]
        client = ReefLifecycleClient(Path(f"127.0.0.1:{port}"), "test", "generation", "private-test-token")
        with pytest.raises(RoutingControlError, match="request failed") as error:
            client.request()
        assert error.value.retryable
        listener.settimeout(0.1)
        with pytest.raises(TimeoutError):
            listener.accept()
    finally:
        listener.close()


@pytest.mark.property
@pytest.mark.parametrize("body", [b"invalid", b"\xff", b"[]", b"null"])
def test_invalid_control_json_is_a_typed_error(body: bytes) -> None:
    for left, right in product((b"", b" ", b"\n", b"\t", b"\r"), repeat=2):
        with pytest.raises(RoutingControlError) as error:
            lifecycle_status(left + body + right)
        assert error.value.retryable is False


@pytest.mark.property
@pytest.mark.parametrize(
    "changes",
    [
        {"deployment_id": ""},
        {"generation": None},
        {"snapshot_version": None},
        {"stopping": "no"},
        {"control_revision": -2},
        {"control_revision": 1.0},
        {"active_requests": -1},
        {"failed_writes": False},
        {"forced_requests": None},
        {"pending_selections": 1, "active_requests": 0},
        {"pending_selections": True},
        {"policy_closed": True, "accepting": True},
        {"policy_closed": True, "stopping": True},
    ],
)
def test_a_lifecycle_status_refuses_values_outside_its_domains(changes: dict[str, object]) -> None:
    assert_invalid_status(status_json(**changes))


def assert_invalid_status(body: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LifecycleStatus.from_json(body)
    with pytest.raises(RoutingControlError) as error:
        lifecycle_status(json.dumps(body).encode())
    assert error.value.retryable is False


@pytest.mark.property
def test_published_status_counts_round_trip_and_determine_idle() -> None:
    for active, selecting, pending, draining in product(range(3), repeat=4):
        body = status_json(
            4,
            router_config_hash="a" * 64,
            accepting=True,
            active_requests=active,
            pending_selections=selecting,
            pending_writes=pending,
            drain_pending_writes=draining,
        )
        if selecting > active or draining > pending:
            assert_invalid_status(body)
            continue
        status = lifecycle_status(json.dumps(body).encode())
        assert status.to_json() == body
        assert status.idle == (active == draining == 0)


@pytest.mark.property
def test_no_lifecycle_status_field_can_be_omitted() -> None:
    status = status_json(2, active_requests=1, policy_closed=True, pending_selections=1)
    assert lifecycle_status(json.dumps(status).encode()).to_json() == status
    for name in status:
        assert_invalid_status({k: v for k, v in status.items() if k != name})


@pytest.mark.property
def test_control_deadlines_and_identifiers_reject_malformed_fields() -> None:
    client = ReefLifecycleClient(Path("control.sock"), "test", "generation", "token")
    for field_name in ("generation", "token", "deployment_id"):
        with pytest.raises(ValueError):
            replace(client, **{field_name: ""})
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            replace(client, revision=invalid)
    for seconds in (math.inf, -math.inf, math.nan, 0, -1):
        for field_name in ("timeout_seconds", "open_timeout_seconds"):
            with pytest.raises(ValueError):
                replace(client, **{field_name: seconds})
        if not math.isfinite(seconds):
            with pytest.raises(ValueError):
                UnixHTTPConnection(client.socket_path, seconds)


@pytest.mark.property
@pytest.mark.parametrize("retryable", [False, True])
def test_control_error_accepts_exactly_http_status_codes(retryable: bool) -> None:
    for status in range(700):
        if status // 100 in (1, 2, 3, 4, 5):
            error = RoutingControlError("failed", status_code=status, retryable=retryable)
            assert error.status_code == status and error.retryable is retryable
        else:
            with pytest.raises(ValueError):
                RoutingControlError("failed", status_code=status, retryable=retryable)
    with pytest.raises(ValueError):
        RoutingControlError("failed", retryable="yes")


@pytest.mark.property
def test_a_deadline_that_already_passed_is_a_timeout_not_an_invalid_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now))
    for now in (0.0, 1.0, 1_000_000.0):
        for deadline in (now - 1, math.nextafter(now, -math.inf), now):
            connection = UnixHTTPConnection(tmp_path / "control.sock", deadline)
            with pytest.raises(TimeoutError, match="deadline passed"):
                connection.connect()
            assert connection.connected_socket is None


@pytest.mark.integration
def test_lifecycle_client_reuses_keep_alive_reconnects_once_on_stale_get_and_closes() -> None:
    connections_opened = 0
    requests_served = 0
    lock = threading.Lock()
    drop_after_request: set[int] = {2}

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            nonlocal requests_served
            with lock:
                requests_served += 1
                number = requests_served
            if number == 3:
                # Simulate the server closing an idle pooled socket before answering the next GET.
                self.close_connection = True
                return
            reply = json.dumps(status_json(number)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
            if number in drop_after_request:
                self.wfile.flush()

        def address_string(self) -> str:
            return "control-socket"

        def log_message(self, format: str, *args: object) -> None:
            pass

    class CountingUnixServer(ThreadingUnixStreamServer):
        daemon_threads = True

        def process_request(self, request: object, client_address: object) -> None:
            nonlocal connections_opened
            with lock:
                connections_opened += 1
            super().process_request(request, client_address)

    with tempfile.TemporaryDirectory(prefix="reef-ctl-") as directory:
        path = Path(directory) / "control.sock"
        server = CountingUnixServer(str(path), KeepAliveHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = client_for(path, timeout_seconds=5.0)
        try:
            first = client.request()
            second = client.request()
            assert first.control_revision == 1 and second.control_revision == 2
            assert connections_opened == 1
            # Third GET hits the server closing the idle socket; client reconnects once and succeeds.
            third = client.request()
            assert third.control_revision == 4
            assert connections_opened == 2
            assert client.pooled_connection is not None
            client.close()
            assert client.pooled_connection is None
            client.close()
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            worker.join()

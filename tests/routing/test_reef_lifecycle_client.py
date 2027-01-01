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
from hypothesis import example, given, settings
from hypothesis import strategies as st

import reef.routing.managed.reef_lifecycle_client as client_module
from reef.routing.managed.reef_lifecycle_client import (
    LifecycleStatus,
    ReefLifecycleClient,
    RoutingControlError,
    RoutingControlTimeoutError,
    UnixHTTPConnection,
    lifecycle_status,
)
from tests.support.polling import wait_until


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
        self.status = 200
        self.addresses: list[tuple[str, str]] = []
        self.connections = 0
        self.drop: set[int] = set()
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

            def setup(self) -> None:
                super().setup()
                with child.lock:
                    child.connections += 1

            def do_GET(self) -> None:
                self.answer(b"")

            def do_POST(self) -> None:
                self.answer(self.rfile.read(int(self.headers["Content-Length"])))

            def answer(self, body: bytes) -> None:
                with child.lock:
                    index = len(child.bodies)
                    child.bodies.append(body)
                    child.addresses.append((self.path, self.headers["Authorization"]))
                    if index in child.drop:
                        self.close_connection = True
                        return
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
                    self.close_connection = True
                    return
                # The client may have stopped waiting and closed the connection.
                with contextlib.suppress(OSError):
                    self.send_response(child.status)
                    if child.status == 302:
                        self.send_header("Location", "/credential-sink")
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
        self.allowances.append(end - client_module.time.monotonic())
        return super().exchange(method, path, body, end, refusal_bytes=refusal_bytes)


def client_for(path: Path, *, timeout_seconds: float = 0.2, open_timeout_seconds: float = 30.0) -> RecordingClient:
    return RecordingClient(path, timeout_seconds=timeout_seconds, open_timeout_seconds=open_timeout_seconds)


@pytest.mark.integration
def test_dropped_replies_replay_the_exact_command_once_without_advancing_the_read_revision() -> None:
    child = SlowChild([])
    with serving(child) as path:
        client = client_for(path, open_timeout_seconds=0.3)
        for revision, action in enumerate((None, "close", "open", "abort_policy")):
            first = len(child.bodies)
            child.delays = [0.0] * first + [5.0]
            started = time.monotonic()
            opening = action in {"open", "abort_policy"}
            status = client.request(action, policy_close_revision=0 if opening else None)
            assert status == LifecycleStatus.from_json(status_json(revision or -1))
            assert child.applied == list(range(1, revision + 1))
            assert client.revision == revision
            sent = child.bodies[first:]
            assert 2 <= len(sent) <= 3 and len(set(sent)) == 1
            if opening:
                command = json.loads(sent[0])
                assert command["policy_close_revision"] == 0
                assert command["open_deadline_monotonic"] == client.attempt_ends[first] >= started + 0.3
                assert client.allowances[first] <= 0.3
            else:
                assert bool(sent[0]) == bool(action)
            assert max(client.allowances[first + 1 :]) <= 0.2


@pytest.mark.integration
def test_exhausted_attempts_leave_the_child_revision_readable_for_the_next_command() -> None:
    child = SlowChild([])
    with serving(child) as path:
        client = client_for(path, timeout_seconds=5.0)
        # Expire each attempt when the server receives its bytes. A busy worker must still have time to send them.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: 5.0 * len(child.bodies)))
            with pytest.raises(RoutingControlTimeoutError, match="timed out") as error:
                client.request("close")
        assert error.value.retryable
        assert client.allowances == [5.0] * 3 and client.attempt_ends == [5.0, 10.0, 15.0]
        assert len(child.bodies) == 3 and len(set(child.bodies)) == 1 and child.applied == [1]
        assert client.request().control_revision == 1
        child.delays = [0.0] * 4 + [0.05]
        status = client.request("close", deadline=time.monotonic() + 1)
        assert status.control_revision == 2 and child.applied == [1, 2]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(statuses=st.lists(st.sampled_from([200, 302, 400, 409, 429, 500, 503]), min_size=1, max_size=6))
@example(statuses=[302, 409, 503, 200])
def test_only_transport_timeouts_retry_and_proxies_and_redirects_never_receive_the_token(statuses: list[int]) -> None:
    child = SlowChild([])
    with serving(child) as path, pytest.MonkeyPatch.context() as patch:
        patch.setenv("http_proxy", "http://127.0.0.1:1")
        patch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        client = client_for(path, timeout_seconds=10)
        for revision, status in enumerate(statuses, 1):
            child.status = status
            if status == 200:
                assert client.request("close") == LifecycleStatus.from_json(status_json(revision))
            else:
                with pytest.raises(RoutingControlError, match=str(status)) as error:
                    client.request("close")
                assert error.value.retryable == (status in {409, 500, 503}) and error.value.status_code == status
            assert len(child.bodies) == revision
            body = json.loads(child.bodies[-1])
            assert body["control_revision"] == revision and body["action"] == "close"

        child.status = 200
        child.reply = False
        with pytest.raises(RoutingControlError, match="request failed") as missing:
            client.request("close")
        assert missing.value.retryable and not isinstance(missing.value, RoutingControlTimeoutError)
        child.reply = True
        child.reply_body = b"not json"
        with pytest.raises(RoutingControlError, match="not a lifecycle status") as malformed:
            client.request("close")
        assert not malformed.value.retryable and not isinstance(malformed.value, RoutingControlTimeoutError)
        child.reply_body = None
        assert client.request("close").control_revision == len(statuses) + 3
        assert child.addresses == [("/reef/lifecycle", "Bearer private-test-token")] * (len(statuses) + 3)
        assert child.applied == list(range(1, len(statuses) + 4))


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
def test_timed_out_bodies_close_every_socket_and_expired_opens_send_nothing_else(protocol: str) -> None:
    """Headers arrive at once but no body does. An HTTP/1.0 reply holds the connection's socket by itself."""
    child = SlowChild([3.0, 3.0, 3.0], protocol=protocol, headers_first=True)
    with serving(child) as path, contextlib.closing(client_for(path, open_timeout_seconds=5)) as client:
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

        first = len(child.bodies)
        child.delays = [0.0] * first + [1.0]
        child.headers_first = False
        deadline = time.monotonic() + 0.3
        with pytest.raises(RoutingControlTimeoutError, match="timed out"):
            client.request("open", deadline=deadline)
        assert client.attempt_ends[first:] == [deadline] and time.monotonic() >= deadline
        wait_until(lambda: len(child.bodies) == first + 1)
        with pytest.raises(RoutingControlTimeoutError, match="timed out"):
            client.request(deadline=time.monotonic())
        [body] = child.bodies[first:]
        assert json.loads(body)["open_deadline_monotonic"] == deadline
        assert client.request().control_revision == 2
        assert child.applied == [1, 2]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(budget=st.integers(2, 30), steps=st.lists(st.integers(1, 10), min_size=1, max_size=6))
@example(budget=8, steps=[6, 2])
def test_every_socket_step_spends_the_same_absolute_budget(budget: int, steps: list[int]) -> None:
    now = 100.0
    with serving(SlowChild([])) as path, pytest.MonkeyPatch.context() as patch:
        patch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now))
        with contextlib.closing(UnixHTTPConnection(path, deadline=now + budget)) as connection:
            connection.connect()
            assert connection.connected_socket is not None
            remaining = budget
            for elapsed in [*steps, budget]:
                assert connection.connected_socket.gettimeout() == remaining
                now += elapsed
                remaining -= elapsed
                if remaining <= 0:
                    with pytest.raises(TimeoutError, match="deadline passed"):
                        connection.limit_next_step()
                    break
                connection.limit_next_step()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(exchange=st.integers(0, 60), decode=st.integers(0, 60))
@example(exchange=0, decode=0)
@example(exchange=60, decode=0)
@example(exchange=0, decode=60)
@example(exchange=10, decode=20)
def test_candidate_confirmation_spends_one_budget_for_exchange_and_decode(exchange: int, decode: int) -> None:
    now = 100.0
    decoded = False

    def after_exchange(function: Callable[..., object]) -> Callable[..., object]:
        def measured(*args: object, **kwargs: object) -> object:
            nonlocal now
            reply = function(*args, **kwargs)
            now += exchange
            return reply

        return measured

    def loads(body: bytes) -> object:
        nonlocal now, decoded
        decoded = True
        now += decode
        return json.loads(body)

    child = SlowChild([], reply_body=json.dumps({"snapshot_version": "candidate"}).encode())
    with serving(child) as path, pytest.MonkeyPatch.context() as patch:
        patch.setattr(client_module, "time", SimpleNamespace(monotonic=lambda: now))
        patch.setattr(client_module, "json", SimpleNamespace(dumps=json.dumps, loads=loads))
        patch.setattr(ReefLifecycleClient, "exchange", after_exchange(ReefLifecycleClient.exchange))
        client = ReefLifecycleClient(path, "test", "generation", "private-test-token")

        def check() -> None:
            client.check_candidate("/m.yaml", "candidate", "current", deadline=130.0)

        if exchange + decode <= 30:
            check()
        else:
            with pytest.raises(RoutingControlTimeoutError, match="after its deadline") as error:
                check()
            assert not error.value.retryable
        assert decoded == (exchange <= 30)
        [body] = child.bodies
        assert json.loads(body) == {
            "deployment_id": "test",
            "generation": "generation",
            "manifest_path": "/m.yaml",
            "snapshot_version": "candidate",
            "expected_snapshot_version": "current",
            "check_deadline_monotonic": 130.0,
        }
        assert not child.applied and client.revision == 0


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


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(groups=st.lists(st.integers(1, 4), min_size=2, max_size=4))
@example(groups=[2, 1])
def test_stale_keep_alive_recovers_each_get_once_but_never_replays_a_post(groups: list[int]) -> None:
    child = SlowChild([], protocol="HTTP/1.1")
    with serving(child) as path, contextlib.closing(client_for(path, timeout_seconds=5)) as client:
        served = 0
        for connection, count in enumerate(groups, 1):
            if served:
                child.drop.add(served)
                served += 1
            for _ in range(count):
                served += 1
                child.reply_body = json.dumps(status_json(served)).encode()
                assert client.request().control_revision == served
                assert child.connections == connection and client.pooled_connection is not None
                assert len(child.bodies) == served
        child.drop.add(served)
        with pytest.raises(RoutingControlError, match="request failed"):
            client.request("close")
        assert len(child.bodies) == served + 1 and client.pooled_connection is None
        child.reply_body = None
        assert client.request("close").control_revision == 2
        assert child.connections == len(groups) + 1 and child.applied == [2]
        client.close()
        assert client.pooled_connection is None
        client.close()

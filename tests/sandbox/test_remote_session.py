"""What a run of whole containers needs from a session: a chosen destination behind the relay, and copies of trees."""

from __future__ import annotations

import http.client
import socket
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.local_session import LocalSession

from reef.execution.sandbox import remote
from reef.execution.sandbox.modal.executor import ModalExecutor, ModalSession
from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.remote import LoopbackPort, RelayDestination, RemoteExecutor, TunnelPump

pytestmark = pytest.mark.integration


class Service:
    """A service of the Reef host. ``seen`` holds the method, target, body and cookie of each request."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, bytes, str | None]] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                service.seen.append((self.command, self.path, body, self.headers.get("Cookie")))
                self.send_response(302 if self.path.endswith("/moved") else 200)
                self.send_header("Location", f"http://127.0.0.1:{service.port}/admin")
                self.send_header("Set-Cookie", "session=1; Path=/")
                self.send_header("Content-Length", str(len(self.command)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(self.command.encode())

            def do_GET(self) -> None:
                self.answer()

            def do_HEAD(self) -> None:
                self.answer()

            def do_POST(self) -> None:
                self.answer()

            def do_PUT(self) -> None:
                self.answer()

            def do_PATCH(self) -> None:
                self.answer()

            def do_DELETE(self) -> None:
                self.answer()

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def service() -> Iterator[Service]:
    with closing(Service()) as running:
        yield running


@pytest.fixture
def session(tmp_path: Path) -> Iterator[LocalSession]:
    home = tmp_path / "home"
    home.mkdir()
    with closing(LocalSession(home)) as running:
        yield running


def free_ports(count: int) -> list[int]:
    sockets = [socket.create_server(("127.0.0.1", 0)) for _ in range(count)]
    try:
        return [open_socket.getsockname()[1] for open_socket in sockets]
    finally:
        for open_socket in sockets:
            open_socket.close()


def ask(address: str, port: int, method: str, target: str, body: bytes | None = None) -> tuple[int, bytes, str | None]:
    with closing(http.client.HTTPConnection(address, port, timeout=60)) as connection:
        connection.putrequest(method, target, skip_host=True)
        connection.putheader("Host", "reef")
        if body is not None:
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, response.read(), response.headers.get("Location")


class RoundRoutes(RelayDestination):
    """Some routes of a service, under another path there."""

    def __init__(self, port: int) -> None:
        self.port = port

    def url(self, method: str, target: object) -> str:
        if not isinstance(target, str) or not target.startswith("/round/") or method == "PATCH":
            raise ValueError(f"{method} {target} is not a route of the round")
        return f"http://127.0.0.1:{self.port}/v1/scenarios/s{target}"


def test_a_destination_answers_at_another_address_of_the_sandbox_and_only_for_its_routes(
    service: Service, session: LocalSession
) -> None:
    # macOS has one loopback address; there, the relay listens on every address.
    address, called = ("127.0.0.2",) * 2 if sys.platform == "linux" else ("0.0.0.0", "127.0.0.1")
    port, tunnel_port = free_ports(2)
    session.forward_to(RoundRoutes(service.port), port, tunnel_port, address=address)
    for method in ("GET", "POST", "PUT", "DELETE"):
        body = b"state" if method in ("POST", "PUT") else None
        assert ask(called, port, method, "/round/state?key=a%2Fb", body)[:2] == (200, method.encode())
    assert [seen[:3] for seen in service.seen] == [
        (method, "/v1/scenarios/s/round/state?key=a%2Fb", b"state" if method in ("POST", "PUT") else b"")
        for method in ("GET", "POST", "PUT", "DELETE")
    ]
    assert ask(called, port, "HEAD", "/round/state")[:2] == (200, b"")
    # No cookie of one answer goes with a later request: the pump serves every process of the sandbox.
    assert {seen[3] for seen in service.seen} == {None}
    service.seen.clear()
    for method, target in (("GET", "/admin"), ("PATCH", "/round/state"), ("GET", f"http://127.0.0.1:{service.port}/")):
        assert ask(called, port, method, target) == (
            400,
            f"{method} {target} is not a route of the round".encode(),
            None,
        )
    assert service.seen == []
    if address != "0.0.0.0":
        with pytest.raises(ConnectionRefusedError):
            ask("127.0.0.1", port, "GET", "/round/state")


def test_a_redirect_goes_back_and_the_target_reaches_the_destination_unchanged(
    service: Service, session: LocalSession
) -> None:
    port, tunnel_port = free_ports(2)
    session.forward(port, tunnel_port)
    session.pumps[0].destination = LoopbackPort(service.port)
    location = f"http://127.0.0.1:{service.port}/admin"
    assert ask("127.0.0.1", port, "POST", "/moved", b"x") == (302, b"POST", location)
    assert ask("127.0.0.1", port, "GET", "/a/../b/%2e%2e/c%2Fd//e?x=/../y")[0] == 200
    assert [seen[:2] for seen in service.seen] == [("POST", "/moved"), ("GET", "/a/../b/%2e%2e/c%2Fd//e?x=/../y")]


def test_two_destinations_share_a_port_at_two_addresses(monkeypatch, session: LocalSession) -> None:
    started: list[tuple[str, str]] = []

    class RecordingPump:
        def __init__(self, url: str, secret: str, destination: RelayDestination, *, tunnel_headers) -> None:
            started.append((url, secret))

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    commands: list[str] = []
    monkeypatch.setattr(remote, "TunnelPump", RecordingPump)
    monkeypatch.setattr(session, "start", lambda command, as_root: commands.append(command))
    session.forward(80, 21080)
    session.forward_to(LoopbackPort(81), 80, 21081, address="172.17.0.1")
    assert [command.split(" --address ")[1] for command in commands] == ["127.0.0.1", "172.17.0.1"]
    for command, (url, secret) in zip(commands, started, strict=True):
        secret_file = command.split("--secret-file ")[1].split()[0]
        assert session.read_file(secret_file).decode() == secret and url.rsplit(":", 1)[1] in secret_file


def test_a_tree_goes_in_and_an_untrusted_one_comes_back(tmp_path: Path, session: LocalSession) -> None:
    task = tmp_path / "task"
    (task / "src").mkdir(parents=True)
    (task / "src" / "run.sh").write_text("#!/bin/sh\n")
    (task / "src" / "run.sh").chmod(0o755)
    place = tmp_path / "sandbox's tree"
    session.write_tree(task, str(place))
    # A second copy goes over the first one and keeps what is there.
    (place / "kept").write_text("")
    session.write_tree(task, str(place))
    assert (place / "kept").exists() and (place / "src" / "run.sh").stat().st_mode & 0o777 == 0o755
    (place / "out").symlink_to("/etc")
    (place / "kept").unlink()
    copy = tmp_path / "copies" / "round"
    session.read_tree(str(place), copy, max_bytes=100_000, max_files=10)
    assert sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*")) == ["src", "src/run.sh"]
    # Neither copy leaves its archive behind.
    assert list(session.home.iterdir()) == [] and list(copy.parent.iterdir()) == [copy]
    with pytest.raises(FileExistsError):
        session.read_tree(str(place), copy, max_bytes=100_000, max_files=10)


# Fixes: b4881694c
@settings(deadline=None, max_examples=12)
@given(
    st.sampled_from([0o022, 0o027, 0o077]),
    st.lists(st.sampled_from([0o600, 0o640, 0o644, 0o700, 0o750, 0o755]), min_size=1, max_size=6),
)
@example(0o077, [0o755, 0o600])
def test_copying_a_task_keeps_its_file_modes_under_the_session_mask(mask, modes):
    class MaskedSession(LocalSession):
        def execute(self, command, *, env, timeout):
            return super().execute(f"umask {mask:o}; {command}", env=env, timeout=timeout)

    with TemporaryDirectory() as directory, closing(MaskedSession(Path(directory))) as local:
        source = Path(directory) / "source"
        source.mkdir()
        for index, mode in enumerate(modes):
            path = source / str(index)
            path.write_bytes(b"task")
            path.chmod(mode)
        target = Path(directory) / "task"
        local.write_tree(source, str(target))
        assert [(target / str(i)).stat().st_mode & 0o777 for i in range(len(modes))] == modes


def test_a_tree_over_a_limit_is_refused_without_reading_on(tmp_path: Path, monkeypatch, session: LocalSession) -> None:
    place = tmp_path / "tree"
    place.mkdir()
    (place / "zeros").write_bytes(b"\0" * 5000)
    copy = tmp_path / "copy"
    with pytest.raises(
        ProgramLaunchError, match=r"refused .*/tree of the local sandbox: it holds more than 4000 bytes"
    ):
        session.read_tree(str(place), copy, max_bytes=4000, max_files=10)
    with pytest.raises(ProgramLaunchError, match="more than 1 files"):
        session.read_tree(str(place), copy, max_bytes=100_000, max_files=1)
    with pytest.raises(ProgramLaunchError, match=r"could not pack .*/missing"):
        session.read_tree(str(tmp_path / "missing"), copy, max_bytes=100_000, max_files=10)
    # The packed copy counts too: the sandbox can give bytes without an end.
    session.pieces_read = 0

    def endless(path: str):
        while True:
            session.pieces_read += 1
            yield b"\0" * 1000

    monkeypatch.setattr(session, "read_stream", endless)
    with pytest.raises(ProgramLaunchError, match="more than 4000 bytes"):
        session.read_tree(str(place), copy, max_bytes=4000, max_files=10)
    assert session.pieces_read == 5

    def dropped(path: str):
        yield b"\0"
        raise OSError("connection lost")

    monkeypatch.undo()
    monkeypatch.setattr(session, "read_stream", dropped)
    with pytest.raises(ProgramLaunchError, match="connection lost"):
        session.read_tree(str(place), copy, max_bytes=100_000, max_files=10)
    assert not copy.exists() and list(session.home.iterdir()) == []


def test_a_tree_that_changes_while_it_is_packed_still_comes(
    tmp_path: Path, monkeypatch, session: LocalSession
) -> None:
    place = tmp_path / "tree"
    place.mkdir()
    (place / "log").write_text("line")
    ran = session.execute

    def changed(command: str, **options):
        outcome = ran(command, **options)
        return remote.ProcessOutcome(1 if "tar czf" in command else 0, outcome.stdout, "file changed as we read it")

    monkeypatch.setattr(session, "execute", changed)
    session.read_tree(str(place), tmp_path / "copy", max_bytes=100_000, max_files=10)
    assert (tmp_path / "copy" / "log").read_text() == "line"


def test_a_tree_that_the_sandbox_cannot_take_raises(tmp_path: Path, monkeypatch, session: LocalSession) -> None:
    (tmp_path / "file").write_text("")
    task = tmp_path / "task"
    task.mkdir()
    with pytest.raises(ProgramLaunchError, match=r"could not copy .*/file to the local sandbox"):
        session.write_tree(task, str(tmp_path / "file"))
    # The archive does not stay, also when the sandbox could not unpack it.
    assert list(session.home.iterdir()) == []


def test_two_threads_can_close_a_session(monkeypatch, session: LocalSession) -> None:
    stops: list[str] = []
    stopping, go_on = threading.Event(), threading.Event()

    def stop() -> None:
        stops.append("stop")
        stopping.set()
        assert go_on.wait(10)

    monkeypatch.setattr(session, "stop", stop)
    contenders = threading.Barrier(4, timeout=10)

    def close_together():
        contenders.wait()
        session.close()
        return session.closed

    with ThreadPoolExecutor(4) as pool:
        closers = [pool.submit(close_together) for _ in range(4)]
        try:
            assert stopping.wait(10)
            assert not any(closer.done() for closer in closers)
        finally:
            go_on.set()
        assert all(closer.result(10) for closer in closers)
    session.close()
    assert stops == ["stop"] and session.closed


def test_a_session_closes_while_its_tunnel_starts_and_keeps_no_tunnel(monkeypatch, session: LocalSession) -> None:
    starting, go_on = threading.Event(), threading.Event()
    stopped: list[TunnelPump] = []

    def start(pump: TunnelPump) -> None:
        starting.set()
        assert go_on.wait(10)

    monkeypatch.setattr(TunnelPump, "start", start)
    original_stop = TunnelPump.stop

    def stop(pump):
        stopped.append(pump)
        original_stop(pump)

    monkeypatch.setattr(TunnelPump, "stop", stop)
    monkeypatch.setattr(session, "start", lambda command, as_root: None)
    with ThreadPoolExecutor(1) as pool:
        forward = pool.submit(session.forward, 80, 21080)
        assert starting.wait(10)
        session.close()
        assert session.closed and not forward.done()
        go_on.set()
        with pytest.raises(ProgramLaunchError, match="the local sandbox is closed"):
            forward.result(10)
    assert len(stopped) == 1 and session.pumps == []


def test_a_provider_without_the_parts_of_a_container_run_says_so() -> None:
    from reef.core.plugins import PluginConfigError
    from reef.execution.sandbox.config import round_executor_class

    assert not RemoteExecutor.limits_network and not ModalExecutor.limits_network
    with pytest.raises(PluginConfigError, match="cannot limit the network"):
        round_executor_class({"provider": ModalExecutor.provider, "modal_image": "registry/recipe:1"})
    session = ModalSession(None)
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox cannot limit its network"):
        session.limit_network(["example.com"])
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox runs no command outside the jail"):
        session.execute("true", env={}, timeout=1)
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox cannot give a file piece by piece"):
        session.read_stream("/etc/hostname")


def test_the_url_of_a_target_with_characters_no_request_line_holds_is_encoded(
    service: Service, session: LocalSession
) -> None:
    class Injected(RelayDestination):
        def url(self, method: str, target: object) -> str:
            return f"http://127.0.0.1:{service.port}/a b\r\nX: é"

    port, tunnel_port = free_ports(2)
    session.forward_to(Injected(), port, tunnel_port)
    assert ask("127.0.0.1", port, "GET", "/")[0] == 200
    assert [seen[1] for seen in service.seen] == ["/a%20b%0D%0AX:%20%C3%A9"]


# Fixes: c8a361d37
@given(st.booleans(), st.integers(1, 4))
def test_a_pump_creates_its_coroutine_only_if_its_thread_starts(started, stops):
    with patch.object(TunnelPump, "main", autospec=True) as main:
        main.side_effect = lambda pump: pump.ready.set()
        pump = TunnelPump("http://relay.invalid", "local", LoopbackPort(8000))
        try:
            main.assert_not_called()
            if started:
                pump.start(timeout=5)
        finally:
            for _ in range(stops):
                pump.stop()
        assert main.call_count == main.await_count == int(started)
        assert pump.loop.is_closed() and not pump.thread.is_alive()

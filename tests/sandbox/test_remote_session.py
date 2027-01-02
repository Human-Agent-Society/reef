"""What a run of whole containers needs from a session: a chosen destination behind the relay, and copies of trees."""

from __future__ import annotations

import http.client
import random
import socket
import subprocess
import sys
import tarfile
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

from reef.execution.sandbox import remote
from reef.execution.sandbox.modal.executor import ModalExecutor, ModalSession
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from reef.execution.sandbox.remote import RemoteExecutor, RemoteSession
from reef.execution.sandbox.tunnel import RELAY_SECRET_HEADER, LoopbackPort, RelayDestination, TunnelPump
from reef.execution.sandbox.untrusted_archive import UntrustedArchiveError
from tests.support.local_session import LocalSession
from tests.support.remote_sandbox_plugin import StandInRemoteExecutor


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


@pytest.mark.integration
def test_parallel_relays_isolate_their_routes_and_preserve_request_and_redirect_targets(
    service: Service, session: LocalSession
) -> None:
    class Encoded(RelayDestination):
        def url(self, method: str, target: object) -> str:
            return f"http://127.0.0.1:{service.port}/a b\r\nX: é"

    port, other, first, second = free_ports(4)
    # Linux lets the two actual listeners bind the same port on different loopback addresses.
    address, restricted = ("127.0.0.2", port) if sys.platform == "linux" else ("127.0.0.1", other)
    session.forward_to(RoundRoutes(service.port), restricted, first, address=address)
    if address != "127.0.0.1":
        with pytest.raises(ConnectionRefusedError):
            ask("127.0.0.1", port, "GET", "/round/state")
    session.forward(port, second)
    session.pumps[1].destination = LoopbackPort(service.port)
    for tunnel, pump in zip((first, second), session.pumps, strict=True):
        secret_file = session.home / f"reef-relay-{tunnel}.secret"
        assert secret_file.stat().st_mode & 0o777 == 0o600
        assert secret_file.read_text() == pump.headers[RELAY_SECRET_HEADER] and pump.url.endswith(f":{tunnel}")
    expected = []
    for method in ("GET", "POST", "PUT", "DELETE", "HEAD"):
        body = b"state" if method in ("POST", "PUT") else b""
        assert ask(address, restricted, method, "/round/state?key=a%2Fb", body)[:2] == (
            200,
            b"" if method == "HEAD" else method.encode(),
        )
        expected.append((method, "/v1/scenarios/s/round/state?key=a%2Fb", body, None))
    location = f"http://127.0.0.1:{service.port}/admin"
    assert ask("127.0.0.1", port, "POST", "/moved", b"x") == (302, b"POST", location)
    path = "/a/../b/%2e%2e/c%2Fd//e?x=/../y"
    assert ask("127.0.0.1", port, "GET", path)[0] == 200
    expected.extend([("POST", "/moved", b"x", None), ("GET", path, b"", None)])
    for method, target in (("GET", "/admin"), ("PATCH", "/round/state"), ("GET", f"http://127.0.0.1:{service.port}/")):
        assert ask(address, restricted, method, target) == (
            400,
            f"{method} {target} is not a route of the round".encode(),
            None,
        )
    session.pumps[1].destination = Encoded()
    assert ask("127.0.0.1", port, "GET", "/")[0] == 200
    expected.append(("GET", "/a%20b%0D%0AX:%20%C3%A9", b"", None))
    assert ask(address, restricted, "GET", "/round/ok")[0] == 200
    assert service.seen == [*expected, ("GET", "/v1/scenarios/s/round/ok", b"", None)]
    pumps = list(session.pumps)
    session.close()
    assert len(pumps) == 2 and all(pump.loop.is_closed() and not pump.thread.is_alive() for pump in pumps)
    assert all(process.poll() is not None for process in session.relays)


# Fixes: b4881694c
@pytest.mark.property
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

    with TemporaryDirectory() as directory, closing(MaskedSession(Path(directory) / "home")) as local:
        local.home.mkdir()
        source = Path(directory) / "source"
        (source / "src").mkdir(parents=True)
        script = source / "src" / "run.sh"
        script.write_text("#!/bin/sh\n")
        script.chmod(0o755)
        for index, mode in enumerate(modes):
            path = source / str(index)
            path.write_bytes(b"task")
            path.chmod(mode)
        target = Path(directory) / "sandbox's tree"
        blocked = Path(directory) / "file"
        blocked.touch()
        with pytest.raises(ProgramLaunchError, match=r"could not copy .*/file to the local sandbox"):
            local.write_tree(source, str(blocked))
        assert not list(local.home.iterdir())
        local.write_tree(source, str(target))
        assert [(target / str(i)).stat().st_mode & 0o777 for i in range(len(modes))] == modes
        (target / "kept").write_text("keep")
        for i in range(len(modes)):
            (source / str(i)).write_text(f"updated {i}")
        local.write_tree(source, str(target))
        assert [(target / str(i)).stat().st_mode & 0o777 for i in range(len(modes))] == modes
        assert (target / "kept").read_text() == "keep"
        assert (target / "src" / "run.sh").stat().st_mode & 0o777 == 0o755
        (target / "out").symlink_to(source)
        copy = Path(directory) / "copies" / "round"
        local.read_tree(str(target), copy, max_bytes=100000, max_files=len(modes) + 5)
        assert not (copy / "out").is_symlink() and not (copy / "out").exists()
        assert {p.relative_to(copy).as_posix(): p.read_text() for p in copy.rglob("*") if p.is_file()} == {
            "kept": "keep",
            "src/run.sh": script.read_text(),
            **{str(i): f"updated {i}" for i in range(len(modes))},
        }
        with pytest.raises(FileExistsError):
            local.read_tree(str(target), copy, max_bytes=100000, max_files=10)
        assert not list(local.home.iterdir()) and list(copy.parent.iterdir()) == [copy]


class RunSession(LocalSession):
    """Keeps the run's root and the archives of its copies in ``home`` too. ``read`` holds the size of each archive
    that the Reef host read."""

    def __init__(self, home: Path) -> None:
        super().__init__(home)
        self.read: list[int] = []

    def here(self, text: str) -> str:
        home = self.home.as_posix()
        return text.replace("/tmp/reef-pull-", f"{home}/reef-pull-").replace(remote.REMOTE_BASE, home)

    def read_file(self, path: str) -> bytes:
        data = super().read_file(path)
        self.read.append(len(data))
        return data


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.lists(st.integers(0, 3000), max_size=4),
    st.booleans(),
    st.sampled_from([-1, 0, 1]),
    st.sampled_from([-1, 0, 1]),
)
@example([3000], True, -1, 0)
@example([3000], False, -1, 0)
@example([0, 0], True, 0, -1)
def test_a_run_brings_back_its_whole_root_or_nothing_when_it_is_over_a_limit(sizes, zeros, spare_bytes, spare_files):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        host, home = Path(directory) / "host" / "run", Path(directory) / "home"
        sandbox = home / "run" / "workspace"
        host.mkdir(parents=True)
        sandbox.mkdir(parents=True)
        (host / "input").write_text("kept")
        made = {f"workspace/{i}": b"\0" * n if zeros else random.Random(i).randbytes(n) for i, n in enumerate(sizes)}
        for name, data in made.items():
            (home / "run" / name).write_bytes(data)
        # Each copy also holds its root and the workspace; an archive of little data is larger than the data.
        max_bytes, max_files = max(sum(sizes) + spare_bytes, 400), len(sizes) + 2 + spare_files
        patch.setattr(remote, "MAX_RUN_BYTES", max_bytes)
        patch.setattr(remote, "MAX_RUN_FILES", max_files)
        with closing(RunSession(home)) as session:
            try:
                session.pull(host)
                over = False
            except UntrustedArchiveError:
                over = True
            assert all(size <= max_bytes for size in session.read)
        found = {path.relative_to(host).as_posix(): path.read_bytes() for path in host.rglob("*") if path.is_file()}
        assert found == ({"input": b"kept"} if over else made)
        if sum(sizes) > max_bytes or spare_files < 0:
            assert over
        elif zeros:
            assert not over
        assert not list(home.glob("reef-pull-*")) and not list(host.parent.glob("reef-copy-*"))


class AgedSession(RunSession):
    """``tar`` ends with ``status``, as GNU tar does with 1 when a file changed while it read it."""

    def __init__(self, home: Path, status: int) -> None:
        super().__init__(home)
        self.status = status

    def run(self, command: str, *, as_root: bool = False) -> None:
        super().run(f'tar() {{ command tar "$@"; return {self.status}; }}; {command}', as_root=as_root)


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.dictionaries(st.sampled_from("abc"), st.binary(max_size=50)), st.sampled_from([0, 1, 2]))
@example({"a": b"log"}, 1)
@example({"a": b"log"}, 2)
def test_a_file_that_changes_during_the_copy_does_not_lose_the_run(files, status):
    with TemporaryDirectory() as directory:
        host, home = Path(directory) / "host" / "run", Path(directory) / "home"
        host.mkdir(parents=True)
        (home / "run").mkdir(parents=True)
        (host / "input").write_text("kept")
        for name, data in files.items():
            (home / "run" / name).write_bytes(data)
        with closing(AgedSession(home, status)) as session:
            if status == 2:
                with pytest.raises(subprocess.CalledProcessError):
                    session.pull(host)
            else:
                session.pull(host)
        expected = {"input": b"kept"} if status == 2 else files
        assert {path.name: path.read_bytes() for path in host.iterdir()} == expected
        assert not list(home.glob("reef-pull-*"))


def test_root_packs_the_root_of_a_run_and_no_directory_that_the_run_can_replace(tmp_path, monkeypatch):
    """A link to a directory of root, in place of the workspace, must lead to what the run itself could read."""
    (tmp_path / "home" / "run" / "workspace").mkdir(parents=True)
    with closing(RunSession(tmp_path / "home")) as session:
        packed: list[bool] = []
        run = session.run

        def noted(command: str, *, as_root: bool = False) -> None:
            if "tar --use" in command:
                packed.append(as_root)
            run(command, as_root=as_root)

        monkeypatch.setattr(session, "run", noted)
        session.pull(tmp_path / "run")
        session.pull(tmp_path / "run", "workspace")
    assert packed == [True, False]


@pytest.mark.parametrize("options", ["--use-compress-program", "czf"])
def test_a_tree_is_packed_with_the_tar_of_gnu_and_of_busybox(tmp_path, monkeypatch, options):
    """BusyBox lists no option for a compression program in its help, and refuses it."""
    tree = tmp_path / "a tree"
    tree.mkdir()
    (tree / "file").write_bytes(b"text")
    tar = tmp_path / "bin" / "tar"
    tar.parent.mkdir()
    tar.write_text(
        f"""#!/bin/sh
case "$1" in
  --help) echo "options: {options}" ;;
  {options}*) PATH=/usr/bin:/bin exec tar "$@" ;;
  *) echo "tar: unrecognized option" >&2; exit 1 ;;
esac
"""
    )
    tar.chmod(0o755)
    monkeypatch.setenv("PATH", str(tar.parent), prepend=":")
    subprocess.run(["/bin/sh", "-c", remote.pack_command(str(tmp_path / "tree.tgz"), str(tree))], check=True)
    with tarfile.open(tmp_path / "tree.tgz", "r:gz") as archive:
        assert archive.extractfile("./file").read() == b"text"


@pytest.mark.property
@given(
    st.sampled_from([ProcessOutcome(0, "done", ""), ProgramTimeoutError("too long"), ProgramLaunchError("no start")]),
    st.booleans(),
)
@example(ProcessOutcome(0, "done", ""), True)
@example(ProgramTimeoutError("too long"), True)
def test_a_sandbox_that_does_not_stop_does_not_change_how_its_program_ended(end, stop_fails):
    """A launch error says that the program did not run, so it drops the score of a run that ended."""
    closed = []

    class Session(LocalSession):
        def launch(self, argv, **options) -> ProcessOutcome:
            if isinstance(end, Exception):
                raise end
            return end

        def stop(self) -> None:
            closed.append(True)
            if stop_fails:
                raise OSError("connection lost")

    class Executor(StandInRemoteExecutor):
        def open(self) -> RemoteSession:
            return Session(Path("/unused"))

    def launch() -> ProcessOutcome:
        return Executor().launch(["true"], root=Path("/r"), workspace=Path("/r/w"), env={}, timeout=1)

    if isinstance(end, Exception):
        with pytest.raises(type(end)) as raised:
            launch()
        assert raised.value is end
    else:
        assert launch() is end
    assert closed == [True]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(2500, 8000), st.integers(400, 1250))
@example(4000, 1000)
def test_a_partial_download_leaves_no_tree_and_retry_at_the_exact_limit_succeeds(limit, chunk):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        place, copy, home = root / "tree", root / "copy", root / "home"
        home.mkdir()
        place.mkdir()
        (place / "zeros").write_bytes(b"\0" * (limit + 1000))
        with closing(LocalSession(home)) as local:

            def rejected(source, match, size, count=10):
                with pytest.raises(ProgramLaunchError, match=match):
                    local.read_tree(str(source), copy, max_bytes=size, max_files=count)
                assert not copy.exists() and not list(home.iterdir())

            rejected(place, f"refused .*/tree of the local sandbox: it holds more than {limit} bytes", limit)
            rejected(place, "more than 1 files", 100000, 1)
            rejected(root / "missing", r"could not pack .*/missing", 100000)
            reads = []

            def endless(path):
                for i in range(limit // chunk + 1):
                    reads.append(i)
                    yield b"\0" * chunk
                raise AssertionError("read past the first excess byte")

            def dropped(path):
                yield b"\0"
                raise OSError("connection lost")

            with patch.object(local, "read_stream", endless):
                rejected(place, f"more than {limit} bytes", limit)
                assert len(reads) == limit // chunk + 1
            with patch.object(local, "read_stream", dropped):
                rejected(place, "connection lost", 100000)
            # GNU tar marks a complete archive of a changing log with exit code 1.
            execute = local.execute

            def changed(command, **options):
                outcome = execute(command, **options)
                if "tar --use" in command:
                    return remote.ProcessOutcome(1, outcome.stdout, "file changed as we read it")
                return outcome

            with patch.object(local, "execute", changed):
                local.read_tree(str(place), copy, max_bytes=limit + 1000, max_files=2)
            assert (copy / "zeros").read_bytes() == (place / "zeros").read_bytes()
            assert not list(home.iterdir())


@pytest.mark.integration
def test_all_closers_wait_for_the_provider_and_release_both_running_and_late_pumps(
    monkeypatch, session: LocalSession
) -> None:
    stopping, release_stop, starting, release_start = (threading.Event() for _ in range(4))
    stops = []
    stopped = []

    def stop_provider():
        stops.append("stop")
        stopping.set()
        assert release_stop.wait(10)

    def start(pump):
        if session.pumps:
            starting.set()
            assert release_start.wait(10)

    original_stop = TunnelPump.stop

    def stop(pump):
        stopped.append(pump)
        original_stop(pump)

    monkeypatch.setattr(session, "stop", stop_provider)
    monkeypatch.setattr(session, "start", lambda command, as_root: None)
    monkeypatch.setattr(TunnelPump, "start", start)
    monkeypatch.setattr(TunnelPump, "stop", stop)
    session.forward(80, 21080)
    (first,) = session.pumps
    contenders = threading.Barrier(4, timeout=10)

    def compete():
        contenders.wait()
        session.close()
        return session.closed

    with ThreadPoolExecutor(5) as pool:
        late = pool.submit(session.forward, 81, 21081)
        try:
            assert starting.wait(10)
            closers = [pool.submit(compete) for _ in range(4)]
            assert stopping.wait(10)
            assert stopped == [first] and not any(result.done() for result in closers)
            release_stop.set()
            assert all(result.result(10) for result in closers)
            assert session.closed and not late.done()
        finally:
            release_stop.set()
            release_start.set()
        with pytest.raises(ProgramLaunchError, match="the local sandbox is closed"):
            late.result(10)
    session.close()
    assert stops == ["stop"] and not session.pumps
    assert len(set(stopped)) == len(stopped) == 2 and all(p.loop.is_closed() for p in stopped)


@pytest.mark.integration
def test_a_provider_refused_for_rounds_cannot_start_any_step_through_its_session() -> None:
    from reef.core.plugins import PluginConfigError
    from reef.execution.sandbox.config import round_executor, round_executor_class

    assert not RemoteExecutor.limits_network and not ModalExecutor.limits_network
    with pytest.raises(PluginConfigError, match="cannot limit the network"):
        round_executor_class({"provider": ModalExecutor.provider, "modal_image": "registry/recipe:1"})
    with TemporaryDirectory() as directory:
        anchor = Path(directory) / "rounds"
        with pytest.raises(PluginConfigError, match="cannot limit the network"):
            round_executor(
                {"provider": ModalExecutor.provider, "modal_image": "registry/recipe:1"}, {}, owner_anchor=anchor
            )
        assert not anchor.exists()
    session = ModalSession(None)
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox cannot limit its network"):
        session.limit_network(["example.com"])
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox runs no command outside the jail"):
        session.execute("true", env={}, timeout=1)
    with pytest.raises(ProgramLaunchError, match="a Modal sandbox cannot give a file piece by piece"):
        session.read_stream("/etc/hostname")
    assert not session.pumps


# Fixes: c8a361d37
@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.lists(st.booleans(), min_size=1, max_size=5), st.integers(1, 4))
@example([True, False], 4)
def test_a_pump_creates_its_coroutine_only_if_its_thread_starts(starts, stops):
    ran = []
    with TemporaryDirectory() as directory, closing(LocalSession(Path(directory))) as session:
        pumps = [TunnelPump("http://relay.invalid", "local", LoopbackPort(8000)) for _ in starts]
        session.pumps.extend(pumps)
        with patch.object(TunnelPump, "main", autospec=True) as main:

            def ready(pump):
                ran.append(threading.current_thread())
                pump.ready.set()

            main.side_effect = ready
            main.assert_not_called()
            for pump, started in zip(pumps, starts, strict=True):
                if started:
                    pump.start(timeout=5)
            # The public close operation serializes callers while it drains the pumps.
            with ThreadPoolExecutor(stops) as pool:
                list(pool.map(lambda _: session.close(), range(stops)))
            assert main.call_count == main.await_count == sum(starts)
            assert ran == [p.thread for p, s in zip(pumps, starts, strict=True) if s]
            assert not session.pumps
            for pump in pumps:
                for _ in range(stops):
                    pump.stop()
                assert pump.loop.is_closed() and not pump.thread.is_alive()


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.sampled_from([AttributeError, TypeError, LookupError]), st.text(max_size=40))
@example(AttributeError, "readiness failed")
@example(TypeError, "")
def test_tunnel_start_reports_unexpected_readiness_failure(error, message):
    pump = TunnelPump("http://relay.invalid", "local", LoopbackPort(8000))
    with patch.object(pump, "wait_ready", side_effect=error(message)):
        try:
            with pytest.raises(ProgramLaunchError) as caught:
                pump.start(timeout=5)
            assert str(caught.value).endswith(message or error.__name__)
            assert pump.loop.is_closed() and not pump.thread.is_alive()
        finally:
            pump.stop()

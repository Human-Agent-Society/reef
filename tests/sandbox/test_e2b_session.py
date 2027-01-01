"""``E2BSession`` for a run of whole containers: a long command, the network limit and a file read piece by piece.

The stand-in for the SDK runs each command on this computer, so the shell part of ``execute`` runs for real.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.polling import wait_until

from reef.execution.sandbox.e2b.executor import E2BExecutor, E2BSession
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError

e2b = pytest.importorskip("e2b")
commands = pytest.importorskip("reef.execution.sandbox.e2b.commands")
pytestmark = pytest.mark.integration

#: ``setsid`` of util-linux, which macOS does not have.
SETSID = f"""#!{sys.executable}
import os, sys
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""


class Stream:
    """One output stream of a command, as the SDK's ``CommandHandle``. ``failure`` ends it before the command, and
    ``timeout`` after that many seconds, or never when it is 0."""

    def __init__(
        self, process: subprocess.Popen[bytes], failure: Exception | None, after_exit: bool, timeout: float
    ) -> None:
        self.process = process
        self.pid = process.pid
        self.failure = failure
        self.after_exit = after_exit
        self.timeout = timeout or None

    def wait(self) -> SimpleNamespace:
        if self.failure is not None:
            if self.after_exit:
                self.process.wait()
            raise self.failure
        try:
            exit_code = self.process.wait(self.timeout)
        except subprocess.TimeoutExpired as exc:
            raise e2b.TimeoutException("the stream timed out") from exc
        if exit_code != 0:
            raise e2b.CommandExitException(stdout="", stderr="", exit_code=exit_code, error=None)
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    def disconnect(self) -> None:
        pass


class Commands:
    """The SDK's ``commands`` of a sandbox whose ``/root`` is ``home``.

    ``failures`` holds the error of each output stream in turn, and None for a stream that lasts. With
    ``after_exit``, a stream fails only once the command has ended.
    """

    def __init__(self, home: Path) -> None:
        self.home = home
        self.failures: list[Exception | None] = []
        self.after_exit = False
        self.unreachable = False
        self.started: list[subprocess.Popen[bytes]] = []
        self.options: list[dict[str, object]] = []
        self.connects = 0

    def stream(self, process: subprocess.Popen[bytes], timeout: float) -> Stream:
        return Stream(process, self.failures.pop(0) if self.failures else None, self.after_exit, timeout)

    def run(
        self, command: str, *, background: bool = False, envs: dict[str, str] | None = None, timeout: float, **options
    ) -> Stream:
        if self.unreachable:
            raise e2b.SandboxUnreachableException("no route")
        process = subprocess.Popen(
            ["/bin/bash", "-c", command.replace("/root/", f"{self.home}/")],
            env={"PATH": f"{self.home}/bin:/usr/bin:/bin", **(envs or {})},
            start_new_session=True,
        )
        if not background:
            process.wait(timeout=60)
            return Stream(process, None, False, timeout)
        self.started.append(process)
        self.options.append({"timeout": timeout, **options})
        return self.stream(process, timeout)

    def connect(self, pid: int, timeout: float) -> Stream:
        self.connects += 1
        if self.unreachable:
            raise e2b.SandboxUnreachableException("no route")
        (process,) = self.started
        assert pid == process.pid and timeout > 0
        if process.poll() is not None:
            raise e2b.NotFoundException(f"process {pid} not found")
        return self.stream(process, timeout)

    def kill(self, pid: int) -> bool:
        if self.unreachable:
            raise e2b.SandboxUnreachableException("no route")
        for process in self.started:
            if process.pid == pid and process.poll() is None:
                process.kill()
        return True


class Files:
    """The SDK's ``files``: ``read`` gives pieces of 4096 bytes. ``closed`` counts the readers that were closed."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.closed = 0

    def read(self, path: str, *, format: str, user: str) -> Reader:
        assert (format, user) == ("stream", "root")
        return Reader(self, Path(path.replace("/root/", f"{self.home}/")).read_bytes())


class Reader:
    def __init__(self, files: Files, data: bytes) -> None:
        self.files = files
        self.pieces = iter([data[start : start + 4096] for start in range(0, len(data), 4096)])

    def __iter__(self) -> Iterator[bytes]:
        return self.pieces

    def __enter__(self) -> Reader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.files.closed += 1


class Sandbox:
    def __init__(self, home: Path) -> None:
        self.commands = Commands(home)
        self.files = Files(home)
        self.networks: list[dict[str, object]] = []

    def update_network(self, network: dict[str, object]) -> None:
        self.networks.append(network)

    def set_timeout(self, seconds: int) -> None:
        pass

    def kill(self, *, request_timeout: float) -> bool:
        return True


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch) -> Iterator[Sandbox]:
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "setsid").write_text(SETSID)
    (tmp_path / "bin" / "setsid").chmod(0o755)
    monkeypatch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, pause_s=0.02))
    running = Sandbox(tmp_path)
    yield running
    for process in running.commands.started:
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.fixture
def session(sandbox: Sandbox) -> Iterator[E2BSession]:
    with closing(E2BSession(sandbox, env={"DEPLOYMENT_KEY": "k"})) as running:
        yield running


def records(home: Path) -> list[str]:
    return sorted(path.name.split(".", 1)[1] for path in home.glob("reef-command-*"))


def test_a_command_ends_with_its_status_output_and_environment(
    session: E2BSession, sandbox: Sandbox, tmp_path
) -> None:
    sandbox.commands.unreachable = True
    with pytest.raises(ProgramLaunchError, match="could not run the command: no route"):
        session.execute("true", env={}, timeout=60)
    assert not sandbox.commands.started and not records(tmp_path)
    sandbox.commands.unreachable = False
    command = 'echo "it\'s $NAME $DEPLOYMENT_KEY"; echo wrong >&2; exit 7'
    outcome = session.execute(command, env={"NAME": "here"}, timeout=60)
    # The deployment's own environment stays out of a command that is not its own.
    assert outcome == ProcessOutcome(7, "it's here \n", "wrong\n")
    assert session.execute("true", env={}, timeout=60) == ProcessOutcome(0, "", "")
    assert sandbox.commands.options == [{"user": "root", "timeout": 60}] * 2
    assert records(tmp_path) == ["err", "err", "out", "out", "status", "status"]
    assert sandbox.commands.connects == 0


def test_only_the_end_of_the_output_comes_back(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    monkeypatch.setattr(commands, "MAX_OUTPUT_BYTES", 5000)
    outcome = session.execute("printf 'é%.0s' $(seq 3000); echo end", env={}, timeout=60)
    # The cut falls inside a character: 5000 bytes hold 2498 whole ones, half of another and the last line.
    assert outcome.stdout == "é" * 2498 + "end\n" and outcome.stderr == ""
    # A record that grew after its command wrote it is read no further than the limit.
    record = next(sandbox.commands.home.glob("reef-command-*.out"))
    record.write_bytes(b"x" * 50_000)
    assert session.read_start(f"/root/{record.name}", 5000) == b"x" * 5000
    assert sandbox.files.closed == 3


def drops() -> list[Exception]:
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    return [
        ConnectError(Code.INTERNAL, "stream reset"),
        ConnectError(Code.CANCELED, "stream reset"),
        e2b.SandboxUnreachableException("the proxy lost the sandbox"),
        e2b.TimeoutException("the request was cancelled by a proxy"),
        Exception("Command ended without an end event"),
    ]


def test_a_command_outlives_its_streams(session: E2BSession, sandbox: Sandbox) -> None:
    sandbox.commands.failures = list(drops())
    outcome = session.execute("echo before; sleep 0.5; echo after; exit 3", env={}, timeout=60)
    assert outcome == ProcessOutcome(3, "before\nafter\n", "")
    assert sandbox.commands.connects == len(drops()) and len(sandbox.commands.started) == 1


@pytest.mark.parametrize("exit_code", [0, 5])
def test_a_command_that_ends_while_no_stream_is_open_keeps_its_status_and_output(
    session: E2BSession, sandbox: Sandbox, exit_code: int
) -> None:
    sandbox.commands.failures, sandbox.commands.after_exit = drops()[:1], True
    outcome = session.execute(f"echo done; exit {exit_code}", env={}, timeout=60)
    assert outcome == ProcessOutcome(exit_code, "done\n", "") and sandbox.commands.connects == 1


def test_a_process_that_left_no_status_is_a_lost_command(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    monkeypatch.setattr(commands, "recorded_command", lambda command, record: "exit 0")
    sandbox.commands.failures, sandbox.commands.after_exit = drops()[:1], True
    with pytest.raises(ProgramLaunchError, match="lost the command"):
        session.execute("true", env={}, timeout=60)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def children(tmp_path: Path) -> Iterator[Path]:
    """The file to which :data:`BUSY` writes the process ID of its child."""
    file = tmp_path / "child"
    yield file
    if file.exists() and file.read_text().strip() and alive(int(file.read_text())):
        os.kill(int(file.read_text()), signal.SIGKILL)


#: A command that waits for a child; both ignore a polite stop.
BUSY = 'trap \'\' TERM HUP INT; sleep 600 & echo $! >"$CHILD.new"; mv "$CHILD.new" "$CHILD"; wait'


def test_a_command_past_its_limit_is_killed(session: E2BSession, sandbox: Sandbox, children) -> None:
    with pytest.raises(ProgramTimeoutError, match="ran past its 2 s limit"):
        session.execute(BUSY, env={"CHILD": str(children)}, timeout=2)
    wait_until(lambda: not alive(int(children.read_text())))
    wait_until(lambda: sandbox.commands.started[0].poll() is not None)


def test_a_status_that_comes_after_the_limit_does_not_count(
    session: E2BSession, sandbox: Sandbox, monkeypatch
) -> None:
    """The command ends while no stream is open, and the read of its status takes longer than the command had."""
    sandbox.commands.failures, sandbox.commands.after_exit = drops()[:1], True
    read = session.read_start

    def read_late(path: str, max_bytes: int) -> bytes:
        time.sleep(1.5)
        return read(path, max_bytes)

    monkeypatch.setattr(session, "read_start", read_late)
    with pytest.raises(ProgramTimeoutError, match="ran past its 1 s limit"):
        session.execute("true", env={}, timeout=1)


def test_a_process_is_killed_also_when_its_group_cannot_be(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    process = sandbox.commands.run("exec sleep 30", background=True, user="root", timeout=0).process

    def refused(command: str, **options) -> None:
        raise e2b.SandboxUnreachableException("no route")

    monkeypatch.setattr(sandbox.commands, "run", refused)
    session.kill_command(process.pid, "/root/reef-command-1")
    assert process.wait(10) == -signal.SIGKILL


def test_a_lost_sandbox_ends_the_command_with_an_error(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    sandbox.commands.failures = [e2b.SandboxNotRunningException("the sandbox was killed")]
    with pytest.raises(ProgramLaunchError, match="the sandbox was killed"):
        session.execute("sleep 30", env={}, timeout=600)
    assert sandbox.commands.connects == 0


def test_an_outage_that_does_not_end_is_a_lost_sandbox(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    monkeypatch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, outage_s=0.3))
    ran = sandbox.commands.run

    def run_then_vanish(command: str, **options) -> Stream:
        stream = ran(command, **options)
        sandbox.commands.unreachable = True
        return stream

    monkeypatch.setattr(sandbox.commands, "run", run_then_vanish)
    sandbox.commands.failures = drops()[:1]
    with pytest.raises(ProgramLaunchError, match="lost the command: no route"):
        session.execute("sleep 30", env={}, timeout=600)
    assert sandbox.commands.connects > 2


def test_a_steady_stream_ends_an_outage(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    # Each stream counts as steady, so an old drop does not shorten the time that Reef has for the next one.
    monkeypatch.setattr(commands, "STEADY_STREAM_S", 0.0)
    monkeypatch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, outage_s=0.0))
    sandbox.commands.failures = list(drops())
    assert session.execute("sleep 0.5", env={}, timeout=60).exit_code == 0
    assert sandbox.commands.connects == len(drops())


def test_the_network_is_limited_to_the_hosts_or_closed(session: E2BSession, sandbox: Sandbox, monkeypatch) -> None:
    from pathlib import PurePosixPath
    from reef.core.recipe_rounds.manifest import SrcLimits

    assert E2BExecutor.limits_network
    script = SrcLimits(PurePosixPath("src/run.sh"), 60, egress=("pypi.org", "10.1.0.0/16"))
    session.limit_network(script.egress)
    session.limit_network(replace(script, egress=()).egress)
    assert sandbox.networks == [
        {"allow_out": ["pypi.org", "10.1.0.0/16"], "deny_out": ["0.0.0.0/0"]},
        {"allow_internet_access": False},
    ]

    def refuse(network: dict[str, object]) -> None:
        raise e2b.InvalidArgumentException("invalid denied CIDR")

    monkeypatch.setattr(sandbox, "update_network", refuse)
    with pytest.raises(ProgramLaunchError, match="could not limit the network of the E2B sandbox: invalid denied"):
        session.limit_network([])


def test_file_stream_and_bounded_read_agree_across_chunk_boundaries(
    session: E2BSession, sandbox: Sandbox, tmp_path
) -> None:
    data = bytes(range(256)) * 39 + b"complete payload"
    (tmp_path / "big").write_bytes(data)
    chunks = list(session.read_stream("/root/big"))
    assert list(map(len, chunks)) == [4096, 4096, 1808]
    assert b"".join(chunks) == data
    with closing(session.read_stream("/root/big")) as pieces:
        assert next(pieces) == data[:4096]
    assert sandbox.files.closed == 2
    for boundary in (4096, 8192, len(data)):
        for limit in range(boundary - 1, boundary + 2):
            before = sandbox.files.closed
            assert session.read_start("/root/big", limit) == data[:limit]
            assert sandbox.files.closed == before + 1

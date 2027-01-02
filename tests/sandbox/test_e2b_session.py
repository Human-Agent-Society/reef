"""``E2BSession`` for a run of whole containers: a long command, the network limit and a file read piece by piece.

The stand-in for the SDK runs each command on this computer, so the shell part of ``execute`` runs for real.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.e2b import executor
from reef.execution.sandbox.e2b.executor import E2BExecutor, E2BSession
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from tests.support.polling import wait_until

e2b = pytest.importorskip("e2b")
commands = pytest.importorskip("reef.execution.sandbox.e2b.commands")


#: ``setsid`` of util-linux, which macOS does not have.
SETSID = f"""#!{sys.executable}
import os, sys
os.setsid()
os.execvp(sys.argv[1], sys.argv[1:])
"""


def in_home(text: str, home: Path) -> str:
    """``text`` with the records of root and of the sandbox's user in ``home``."""
    return text.replace("/root/", f"{home}/").replace("/tmp/reef-command-", f"{home}/reef-command-")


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
    """The SDK's ``commands`` of a sandbox whose ``/root`` and records are in ``home``.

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
            ["/bin/bash", "-c", in_home(command, self.home)],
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
        (process,) = [running for running in self.started if running.pid == pid]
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
    """The SDK's ``files``: ``read`` gives pieces of 4096 bytes. ``closed`` counts the readers that were closed.
    ``failures`` holds the errors of the next reads."""

    def __init__(self, home: Path, commands: Commands) -> None:
        self.home = home
        self.commands = commands
        self.closed = 0
        self.failures: list[Exception] = []
        self.consumed = 0

    def write(self, path: str, data: bytes, user: str | None = None) -> None:
        if self.commands.unreachable:
            raise e2b.SandboxUnreachableException("no route")
        Path(in_home(path, self.home)).write_bytes(in_home(data.decode(), self.home).encode())

    def read(self, path: str, *, format: str, user: str) -> Reader:
        assert (format, user) == ("stream", "root")
        if self.failures:
            raise self.failures.pop(0)
        file = Path(in_home(path, self.home))
        if not file.exists():
            raise e2b.NotFoundException(f"{path} not found")
        return Reader(self, file.read_bytes())


class Reader:
    def __init__(self, files: Files, data: bytes) -> None:
        self.files = files
        self.pieces = iter([data[start : start + 4096] for start in range(0, len(data), 4096)])

    def __iter__(self) -> Iterator[bytes]:
        for part in self.pieces:
            self.files.consumed += 1
            yield part

    def __enter__(self) -> Reader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.files.closed += 1


class Sandbox:
    def __init__(self, home: Path) -> None:
        self.commands = Commands(home)
        self.files = Files(home, self.commands)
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


@pytest.mark.integration
def test_recovery_after_a_failed_launch_preserves_command_identity_across_lost_exit_events(
    session: E2BSession, sandbox: Sandbox, tmp_path: Path
) -> None:
    runner = sandbox.commands
    runner.unreachable = True
    with pytest.raises(ProgramLaunchError, match="could not run the command: no route"):
        session.execute("true", env={}, timeout=60)
    assert not runner.started and not records(tmp_path)
    runner.unreachable = False
    expected = []
    for exit_code in (7, 0, 5, 125):
        runner.after_exit = exit_code != 7
        runner.failures = drops()[: int(runner.after_exit)]
        name = "here" if exit_code == 7 else f"trial {exit_code}"
        command = f'echo "it\'s $NAME $DEPLOYMENT_KEY"; echo wrong >&2; exit {exit_code}'
        outcome = session.execute(command, env={"NAME": name}, timeout=60)
        assert outcome == ProcessOutcome(exit_code, f"it's {name} \n", "wrong\n")
        expected.append((exit_code, outcome.stdout, outcome.stderr))
        assert runner.connects == len(expected) - 1 and len(runner.started) == len(expected)
    assert session.execute("true", env={}, timeout=60) == ProcessOutcome(0, "", "")
    expected.append((0, "", ""))
    assert runner.connects == 3
    assert runner.options == [{"user": "root", "cwd": None, "timeout": 60}] * len(expected)
    assert not records(tmp_path)


@pytest.mark.property
def test_both_output_streams_keep_the_last_bytes_and_a_growing_record_is_read_only_to_its_limit(
    session: E2BSession, sandbox: Sandbox, monkeypatch
) -> None:
    text = "é" * 3000 + "end\n"
    for limit in (1, 4095, 4096, 4097, 4999, 5000, 6004, 6005):
        monkeypatch.setattr(executor, "MAX_OUTPUT_BYTES", limit)
        outcome = session.execute(
            'printf "%s" "$OUT"; printf "%s" "$ERR" >&2', env={"OUT": text, "ERR": "ok"}, timeout=60
        )
        assert outcome == ProcessOutcome(0, text.encode()[-limit:].decode(errors="replace"), "ok"[-limit:])
    assert sandbox.files.closed == 16
    record = sandbox.commands.home / "reef-command-1.out"
    record.write_bytes(b"x" * 50000)
    assert session.read_start(f"/root/{record.name}", 5000) == b"x" * 5000
    assert sandbox.files.closed == 17


@pytest.mark.integration
def test_output_that_the_sandbox_could_not_keep_is_no_empty_output(
    session: E2BSession, sandbox: Sandbox, tmp_path: Path
) -> None:
    """The disk is full once the command ends: ``tail`` fails for one of its streams."""
    (tmp_path / "bin" / "tail").write_text(
        '#!/bin/sh\ncase "$3" in *.$FULL) exit 1;; esac\nPATH=/usr/bin:/bin exec tail "$@"\n'
    )
    (tmp_path / "bin" / "tail").chmod(0o755)
    for full in ("out", "err"):
        with pytest.raises(ProgramLaunchError, match="could not read the command's output"):
            session.execute("echo done", env={"FULL": full}, timeout=60)
    assert session.execute("echo done", env={"FULL": "none"}, timeout=60) == ProcessOutcome(0, "done\n", "")
    assert not records(tmp_path)


@pytest.mark.integration
def test_a_lost_connection_while_the_output_is_read_does_not_lose_a_run_that_ended(
    session: E2BSession, sandbox: Sandbox, monkeypatch, tmp_path: Path
) -> None:
    sandbox.files.failures = drops()
    assert session.execute("echo done; exit 4", env={}, timeout=60) == ProcessOutcome(4, "done\n", "")
    monkeypatch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, outage_s=-1.0))
    sandbox.files.failures = drops()[:1]
    with pytest.raises(ProgramLaunchError, match="could not read the command's output"):
        session.execute("true", env={}, timeout=60)
    assert not records(tmp_path)


def drops() -> list[Exception | None]:
    from connectrpc.code import Code
    from connectrpc.errors import ConnectError

    return [
        ConnectError(Code.INTERNAL, "stream reset"),
        ConnectError(Code.CANCELED, "stream reset"),
        e2b.SandboxUnreachableException("the proxy lost the sandbox"),
        e2b.TimeoutException("the request was cancelled by a proxy"),
        Exception("Command ended without an end event"),
    ]


@pytest.mark.integration
def test_stream_drops_reconnect_to_the_original_process_without_repeating_its_side_effects(
    session: E2BSession, sandbox: Sandbox, monkeypatch, tmp_path: Path
) -> None:
    runner = sandbox.commands
    connect = runner.connect
    finished = tmp_path / "finish"
    effects = tmp_path / "effects"

    def reconnect(pid, timeout):
        stream = connect(pid, timeout)
        if not runner.failures and stream.failure is None:
            finished.touch()
        return stream

    monkeypatch.setattr(runner, "connect", reconnect)
    command = 'echo once >>"$EFFECTS"; echo before; while [ ! -f "$GO" ]; do sleep 0.01; done; echo after; exit 3'
    for attempt in (1, 2):
        if attempt == 2:
            # A steady reconnect starts a fresh outage window, even with a budget of zero.
            monkeypatch.setattr(commands, "STEADY_STREAM_S", 0.0)
            monkeypatch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, outage_s=0.0))
        runner.failures = drops()
        try:
            outcome = session.execute(command, env={"GO": str(finished), "EFFECTS": str(effects)}, timeout=60)
        finally:
            finished.touch()
        assert outcome == ProcessOutcome(3, "before\nafter\n", "")
        assert runner.connects == attempt * len(drops()) and len(runner.started) == attempt
        assert effects.read_text().splitlines() == ["once"] * attempt
        finished.unlink()


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(
    st.lists(st.tuples(st.text("ab é'", max_size=5), st.integers(0, 4)), min_size=1, max_size=4),
    st.integers(0, 3),
    st.booleans(),
)
@example([("before", 2), ("after", 4)], 3, False)
@example([("lost", 0)], 0, True)
@example([("'" * 20000, 1)], 0, False)
def test_a_program_keeps_its_output_and_its_time_over_each_drop_of_its_stream(pieces, exit_code, after_exit) -> None:
    """The program prints one piece after another. The stream drops with a different error of the SDK for each."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        home = Path(directory)
        (home / "bin").mkdir()
        (home / "bin" / "setsid").write_text(SETSID)
        (home / "bin" / "setsid").chmod(0o755)
        provider = Sandbox(home)
        provider.commands.after_exit = after_exit
        provider.commands.failures = [drops()[kind] for _, kind in pieces]
        # The jail is tested with a real bwrap elsewhere, and the sandbox's paths do not exist here.
        patch.setattr(executor, "protected_command", lambda command, *jail: command)
        patch.setattr(commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, pause_s=0.0))
        with closing(E2BSession(provider)) as session:
            patch.setattr(session, "push", lambda root: None)
            patch.setattr(session, "pull", lambda root: None)
            script = 'for text; do printf "%s\\n" "$text"; sleep 0.01; done; '
            # A stream that the program opens again keeps what it holds.
            script += f"echo one >&2; echo two >/dev/stderr; echo three >&2; exit {exit_code}"
            outcome = session.launch(
                ["/bin/sh", "-c", script, "sh", *(text for text, _ in pieces)],
                root=home,
                workspace=home,
                env={},
                timeout=60,
            )
        assert outcome == ProcessOutcome(exit_code, "".join(f"{text}\n" for text, _ in pieces), "one\ntwo\nthree\n")
        assert len(provider.commands.started) == 1 and provider.commands.started[0].wait(10) == exit_code
        assert provider.commands.options == [{"user": None, "cwd": f"/home/user/reef/{home.name}/.", "timeout": 60}]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.sets(st.sampled_from(["out", "err", "mkfifo"])), st.integers(0, 3))
@example({"out"}, 0)
@example({"err"}, 0)
@example({"mkfifo"}, 0)
@example(set(), 3)
def test_a_program_whose_output_the_sandbox_could_not_copy_has_no_result(failing, exit_code) -> None:
    """A full disk fails the copy of a stream, or the pipes themselves. TMPDIR plays no part in where they stand."""
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        home = Path(directory)
        (home / "bin").mkdir()
        fail = "\n".join(f'case "$1" in *.{name}) /bin/cat "$1" >/dev/null; exit 1;; esac' for name in failing)
        tools = {"setsid": SETSID, "cat": f'#!/bin/sh\n{fail}\nexec /bin/cat "$@"\n'}
        if "mkfifo" in failing:
            tools["mkfifo"] = "#!/bin/sh\nexit 1\n"
        for name, text in tools.items():
            (home / "bin" / name).write_text(text)
            (home / "bin" / name).chmod(0o755)
        (home / "a b").mkdir()
        patch.setattr(executor, "protected_command", lambda command, *jail: command)
        with closing(E2BSession(Sandbox(home))) as session:
            patch.setattr(session, "push", lambda root: None)
            patch.setattr(session, "pull", lambda root: None)
            with pytest.raises(ProgramLaunchError, match="output") if failing else nullcontext():
                outcome = session.launch(
                    ["/bin/sh", "-c", f"echo done; echo wrong >&2; exit {exit_code}"],
                    root=home,
                    workspace=home,
                    env={"TMPDIR": str(home / "a b")},
                    timeout=60,
                )
                assert outcome == ProcessOutcome(exit_code, "done\n", "wrong\n")
        assert not records(home)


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


@pytest.mark.integration
def test_an_interrupted_wait_stops_the_command_and_its_children(
    session: E2BSession, sandbox: Sandbox, children, monkeypatch
) -> None:
    def interrupt(*args: object) -> None:
        wait_until(children.exists)
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "wait_process", interrupt)
    with pytest.raises(KeyboardInterrupt):
        session.execute(BUSY, env={"CHILD": str(children)}, timeout=600)
    wait_until(lambda: not alive(int(children.read_text())))
    wait_until(lambda: sandbox.commands.started[0].poll() is not None)


@pytest.mark.integration
def test_timeout_stops_the_process_group_and_a_failed_group_stop_still_stops_its_process(
    session: E2BSession, sandbox: Sandbox, children, monkeypatch
) -> None:
    with pytest.raises(ProgramTimeoutError, match="ran past its 2 s limit"):
        session.execute(BUSY, env={"CHILD": str(children)}, timeout=2)
    wait_until(lambda: not alive(int(children.read_text())))
    wait_until(lambda: sandbox.commands.started[0].poll() is not None)
    process = sandbox.commands.run("exec sleep 30", background=True, user="root", timeout=0).process
    refused = []

    def refuse_group(command, **options):
        refused.append(command)
        raise e2b.SandboxUnreachableException("no route")

    with monkeypatch.context() as patch:
        patch.setattr(sandbox.commands, "run", refuse_group)
        session.kill_command(process.pid, "/root/reef-command-1")
        assert len(refused) == 1 and process.wait(10) == -signal.SIGKILL
    assert session.execute("echo recovered", env={}, timeout=60) == ProcessOutcome(0, "recovered\n", "")
    assert all(running.poll() is not None for running in sandbox.commands.started)


@pytest.mark.integration
def test_lost_exit_events_require_a_valid_status_strictly_before_the_deadline(
    session: E2BSession, sandbox: Sandbox, monkeypatch
) -> None:
    read = session.read_start
    runner = sandbox.commands
    runner.after_exit = True
    clock = 0.0
    monkeypatch.setattr(commands, "time", SimpleNamespace(monotonic=lambda: clock))

    def status(path, max_bytes):
        nonlocal clock
        if path.endswith(".status"):
            clock = arrival
        return read(path, max_bytes)

    monkeypatch.setattr(session, "read_start", status)
    for arrival in (0.999, 1.0, 1.5):
        runner.failures = drops()[:1]
        clock = 0.0
        if arrival < 1:
            assert session.execute("echo kept; exit 5", env={}, timeout=1) == ProcessOutcome(5, "kept\n", "")
        else:
            with pytest.raises(ProgramTimeoutError, match="ran past its 1 s limit"):
                session.execute("true", env={}, timeout=1)
    with monkeypatch.context() as patch:
        patch.setattr(commands, "recorded_command", lambda record, max_output: "exit 0")
        runner.failures = drops()[:1]
        with pytest.raises(ProgramLaunchError, match="lost the command"):
            session.execute("true", env={}, timeout=60)
    assert runner.connects == len(runner.started) == 4


@pytest.mark.integration
def test_a_terminal_sandbox_error_never_reconnects_even_after_successful_commands(
    session: E2BSession, sandbox: Sandbox
) -> None:
    assert session.execute("true", env={}, timeout=60).exit_code == 0
    failure = e2b.SandboxNotRunningException("the sandbox was killed")
    sandbox.commands.failures = [failure]
    with pytest.raises(ProgramLaunchError, match="the sandbox was killed") as raised:
        session.execute("true", env={}, timeout=600)
    assert raised.value.__cause__ is failure
    assert sandbox.commands.connects == 0 and len(sandbox.commands.started) == 2


@pytest.mark.property
def test_reconnection_stops_at_the_first_expired_outage_budget(
    session: E2BSession, sandbox: Sandbox, monkeypatch
) -> None:
    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    def unreachable(pid, timeout):
        sandbox.commands.connects += 1
        raise e2b.SandboxUnreachableException("no route")

    monkeypatch.setattr(commands, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(sandbox.commands, "connect", unreachable)
    for budget in (0, 1, 3, 5):
        before = sandbox.commands.connects
        now = 0.0
        monkeypatch.setattr(
            commands, "RECORDED_RETRIES", replace(commands.RECORDED_RETRIES, outage_s=budget, pause_s=1)
        )
        sandbox.commands.failures = drops()[:1]
        with pytest.raises(ProgramLaunchError, match="lost the command: no route"):
            session.execute("true", env={}, timeout=600)
        assert now == budget + 1 and sandbox.commands.connects - before == budget + 2


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.lists(
        st.lists(st.sampled_from(["pypi.org", "10.1.0.0/16", "example.org"]), unique=True), min_size=1, max_size=5
    )
)
@example([["pypi.org", "10.1.0.0/16"], []])
def test_network_updates_replace_the_previous_policy_and_recover_after_a_refusal(updates) -> None:
    from pathlib import PurePosixPath

    from reef.core.recipe_rounds.manifest import SrcLimits

    assert E2BExecutor.limits_network

    def refuse(network):
        raise e2b.InvalidArgumentException("invalid denied CIDR")

    with TemporaryDirectory() as directory:
        provider = Sandbox(Path(directory))
        with closing(E2BSession(provider)) as session:
            expected = []
            for hosts in updates:
                script = SrcLimits(PurePosixPath("src/run.sh"), 60, egress=tuple(hosts))
                session.limit_network(script.egress)
                expected.append(
                    {"allow_out": hosts, "deny_out": ["0.0.0.0/0"]} if hosts else {"allow_internet_access": False}
                )
                assert provider.networks == expected
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(provider, "update_network", refuse)
                with pytest.raises(
                    ProgramLaunchError, match="could not limit the network of the E2B sandbox: invalid denied"
                ):
                    session.limit_network([])
            session.limit_network([])
            assert provider.networks == [*expected, {"allow_internet_access": False}]


@pytest.mark.property
@settings(max_examples=22, deadline=None)
@given(st.binary(min_size=1, max_size=512), st.integers(0, 16400), st.integers(1, 16401))
@example(bytes(range(256)), 10000, 8192)
def test_bounded_reads_stop_at_the_first_covering_chunk_and_always_release_the_reader(pattern, size, bound) -> None:
    data = (pattern * (size // len(pattern) + 1))[:size]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "big").write_bytes(data)
        provider = Sandbox(root)
        with closing(E2BSession(provider)) as session:
            chunks = list(session.read_stream("/root/big"))
            assert chunks == [data[i : i + 4096] for i in range(0, size, 4096)]
            with closing(session.read_stream("/root/big")) as pieces:
                assert next(pieces, b"") == data[:4096]
            files = provider.files
            assert files.closed == 2
            limits = {
                bound,
                *[base + offset for base in (4096, 8192, size) for offset in (-1, 0, 1) if base + offset > 0],
            }
            for limit in limits:
                before = files.consumed
                assert session.read_start("/root/big", limit) == data[:limit]
                assert files.consumed - before == (min(limit, size) + 4095) // 4096
            assert files.closed == 2 + len(limits)

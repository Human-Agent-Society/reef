"""Regression tests for non-blocking binary I/O in ProcessScope.run (#3218, #3219, #3220)."""

from __future__ import annotations

import contextlib
import errno
import os
import select
import selectors
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import IO
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution import processes
from reef.execution.processes import (
    EXIT_DRAIN_MAX_BYTES,
    ExitWatcher,
    ProcessRequest,
    ProcessScope,
    RunningProcess,
    drain_pipes,
    open_exit_watcher,
    queued_pipe_bytes,
)
from tests.support.polling import wait_until, written_pid


def request(tmp_path: Path, source: str, **changes: object) -> ProcessRequest:
    base = ProcessRequest(
        argv=(sys.executable, "-c", source), cwd=tmp_path, env=dict(os.environ), timeout_seconds=10.0
    )
    return replace(base, **changes)


def kill_pid(pid_file: Path) -> None:
    if not pid_file.exists():
        return
    with contextlib.suppress(ValueError, ProcessLookupError, PermissionError):
        os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)


def pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    if sys.platform == "linux":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            # Reaping before open gives ENOENT. Reaping between open and read can give ESRCH.
            return True
        # Comm (field 2) may contain spaces or parentheses; state follows the final ')'.
        _, sep, rest = stat.rpartition(")")
        return bool(sep) and rest.lstrip().startswith("Z")
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not state or state.startswith("Z")


@pytest.mark.property
@given(st.integers(1, 255), st.text(alphabet=" )Z(abc", max_size=15))
@example(errno.ENOENT, "a ) Z")
@example(errno.ESRCH, "(b)")
@example(errno.EACCES, "Z")
def test_exit_probe_distinguishes_disappearance_from_errors_and_zombie_like_process_names(
    number: int, name: str
) -> None:
    with (
        patch.object(sys, "platform", "linux"),
        patch.object(Path, "read_text", side_effect=OSError(number, "reading proc stat")),
    ):
        if number in (errno.ENOENT, errno.ESRCH):
            assert pid_gone(os.getpid())
        else:
            with pytest.raises(OSError) as failure:
                pid_gone(os.getpid())
            assert failure.value.errno == number

    with patch.object(sys, "platform", "linux"), patch.object(Path, "read_text") as read:
        read.return_value = f"1 ({name}) S 2"
        assert not pid_gone(os.getpid())
        read.return_value = f"1 ({name}) Z 2"
        assert pid_gone(os.getpid())


@pytest.mark.integration
def test_scope_reaps_direct_children_on_exit_and_timeout_even_with_detached_pipe_holders(tmp_path: Path) -> None:
    scope = ProcessScope()
    pid_file = tmp_path / "detached.pid"
    source = (
        "import pathlib, subprocess, sys, time; "
        "proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid)); "
        "print('done', flush=True); print('note', file=sys.stderr, flush=True)"
    )
    started = time.monotonic()
    try:
        result = scope.run(request(tmp_path, source))
        elapsed = time.monotonic() - started
        assert pid_file.exists()
    finally:
        kill_pid(pid_file)
    assert scope.pids() == ()
    assert elapsed < 2.0
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 0, "done\n", "note\n")

    pid_file.unlink()
    started = time.monotonic()
    try:
        stopped = scope.run(request(tmp_path, source + "; time.sleep(30)", timeout_seconds=0.5, grace_seconds=0.0))
        elapsed = time.monotonic() - started
    finally:
        kill_pid(pid_file)
    assert elapsed < 2.5 and stopped.reason == "timed_out"
    assert scope.pids() == ()
    assert scope.run(request(tmp_path, "print('next')")).stdout == "next\n"


@pytest.mark.integration
@pytest.mark.parametrize("redirect", [False, True], ids=["inherit-pipes", "devnull"])
def test_exited_child_cleans_up_same_group_background_process(tmp_path: Path, redirect: bool) -> None:
    pids = [tmp_path / "first.pid", tmp_path / "second.pid"]
    source = f"""
import pathlib, subprocess, sys
stream = subprocess.DEVNULL if {redirect} else None
for path in {[str(path) for path in pids]!r}:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], stdin=stream, stdout=stream, stderr=stream
    )
    pathlib.Path(path).write_text(str(proc.pid))
print("done", flush=True)
print("last error", file=sys.stderr, flush=True)
"""
    scope = ProcessScope()
    started = time.monotonic()
    try:
        result = scope.run(request(tmp_path, source))
        elapsed = time.monotonic() - started
        background = {int(path.read_text()) for path in pids}
        assert len(background) == 2
        wait_until(lambda: all(pid_gone(pid) for pid in background))
    finally:
        for path in pids:
            kill_pid(path)
    assert elapsed < 2.0
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 0, "done\n", "last error\n")
    assert scope.pids() == ()
    retry = scope.run(request(tmp_path, "print('next'); raise SystemExit(3)"))
    assert (retry.exit_code, retry.stdout, retry.stderr) == (3, "next\n", "")
    assert scope.pids() == ()


@pytest.mark.integration
def test_watcher_serializes_exit_and_close_even_when_an_empty_selector_wakes_past_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = ProcessScope()
    real_open_exit_watcher = processes.open_exit_watcher
    check_held_lock: list[bool] = []
    close_held_lock: list[bool] = []

    def lock_held_by_caller() -> bool:
        held = False

        def probe() -> None:
            nonlocal held
            acquired = scope.condition.acquire(blocking=False)
            if acquired:
                scope.condition.release()
            else:
                held = True

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        return held

    class RecordingExitWatcher(ExitWatcher):
        """ExitWatcher that checks whether ProcessScope.condition is held."""

        def __init__(self, inner: ExitWatcher) -> None:
            self.inner = inner

        def check(self) -> tuple[bool, bool]:
            if len(check_held_lock) == len(close_held_lock):
                check_held_lock.append(lock_held_by_caller())
            return self.inner.check()

        def close(self) -> None:
            close_held_lock.append(lock_held_by_caller())
            self.inner.close()

    monkeypatch.setattr(
        processes, "open_exit_watcher", lambda proc: RecordingExitWatcher(real_open_exit_watcher(proc))
    )
    result = scope.run(request(tmp_path, "print('ok')"))
    assert (result.reason, result.exit_code, result.stdout) == ("exited", 0, "ok\n")
    assert check_held_lock == [True]
    assert close_held_lock == [True]

    pid_file = tmp_path / "child.pid"
    release_file = tmp_path / "release"
    real_monotonic = time.monotonic
    offset = 0.0
    slept = False

    def fake_monotonic() -> float:
        return real_monotonic() + offset

    def fake_sleep(_seconds: float) -> None:
        nonlocal offset, slept
        if not slept:
            slept = True
            child_pid = written_pid(pid_file)
            release_file.write_text("go")
            wait_until(lambda: pid_gone(child_pid), message="child did not exit after release")
            offset = 10.0

    monkeypatch.setattr(processes, "time", SimpleNamespace(monotonic=fake_monotonic, sleep=fake_sleep))
    source = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "os.close(1); os.close(2); "
        f"release = pathlib.Path({str(release_file)!r}); "
        "\nwhile not release.exists(): time.sleep(0.01)\n"
    )
    result = scope.run(request(tmp_path, source, timeout_seconds=5.0, grace_seconds=0.0))
    assert slept
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 0, "", "")
    assert check_held_lock == close_held_lock == [True, True]
    assert scope.pids() == ()


@pytest.mark.integration
def test_process_pipes_match_universal_newline_decoding_for_every_byte(tmp_path: Path) -> None:
    import io

    stdout = bytes(range(256)) + "🙂".encode() + b"\r\nlast\r"
    stderr = stdout[::-1] + b"\r\n\xff\xfe\r"
    source = f"import sys; sys.stdout.buffer.write({stdout!r}); sys.stderr.buffer.write({stderr!r})"
    result = ProcessScope().run(request(tmp_path, source))
    assert result.reason == "exited"
    assert result.exit_code == 0
    for actual, data in ((result.stdout, stdout), (result.stderr, stderr)):
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace") as reference:
            assert actual == reference.read()


class FakeExitWatcher(ExitWatcher):
    """Fixed ExitWatcher result for Darwin EPERM regression tests."""

    def __init__(self, state: tuple[bool, bool]) -> None:
        self.state = state

    def check(self) -> tuple[bool, bool]:
        return self.state

    def close(self) -> None:
        return None


@pytest.mark.integration
def test_darwin_fallback_suppresses_permission_errors_only_on_confirmed_unreaped_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(select, "kqueue", raising=False)
    real_killpg = os.killpg
    killpg_calls: list[int] = []
    denied_groups: list[int] = []

    def deny_killpg(pgid: int, signum: int) -> None:
        killpg_calls.append(signum)
        denied_groups.append(pgid)
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", deny_killpg)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path)
    watcher = open_exit_watcher(process)
    try:
        child = RunningProcess(process, request(tmp_path, "pass"))
        child.exit_watcher = watcher
        assert watcher.check() == (False, False)
        with pytest.raises(PermissionError):
            child.signal(signal.SIGKILL)
        assert not child.kill_sent
        assert child.signal_error is not None

        child.signal_error = None
        child.exit_watcher = FakeExitWatcher((True, True))
        child.signal(signal.SIGTERM)
        child.signal(signal.SIGKILL)
        assert child.kill_sent
        assert child.signal_error is None
        process.kill()
        wait_until(lambda: watcher.check()[0], message="fallback watcher did not observe exit")
        assert watcher.check() == (True, False)
    finally:
        process.kill()
        watcher.close()
        process.wait()
    assert killpg_calls == [signal.SIGKILL, signal.SIGTERM, signal.SIGKILL]
    killpg_calls.clear()
    denied_groups.clear()
    scope = ProcessScope()
    source = "import time; time.sleep(30)"
    started = time.monotonic()
    try:
        with pytest.raises(PermissionError):
            scope.run(request(tmp_path, source, timeout_seconds=0.2, grace_seconds=0.0))
        elapsed = time.monotonic() - started
        assert elapsed < 2.0
        assert killpg_calls == [signal.SIGKILL]
        assert scope.pids() == ()
        scope.request_stop()
        with pytest.raises(PermissionError):
            scope.wait_closed(0)
    finally:
        for pid in set(denied_groups):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                real_killpg(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError, OSError):
                os.waitpid(pid, 0)


@pytest.mark.property
@given(st.binary(max_size=64), st.binary(max_size=64), st.lists(st.integers(1, 32), min_size=1, max_size=8))
@example(b"o" * 7, b"e" * 9, [10, 1, 5])
def test_successive_drains_account_for_queued_bytes_until_both_pipes_close(left, right, budgets):
    with contextlib.ExitStack() as stack:
        selector = stack.enter_context(selectors.DefaultSelector())

        def pipe(channel, payload):
            read_fd, write_fd = os.pipe()
            stream = stack.enter_context(os.fdopen(read_fd, "rb", buffering=0))
            with os.fdopen(write_fd, "wb") as writer:
                writer.write(payload)
            os.set_blocking(read_fd, False)
            selector.register(stream, selectors.EVENT_READ, channel)
            return stream

        stdout, stderr = pipe("stdout", left), pipe("stderr", right)
        streams = (stdout, stderr)
        assert queued_pipe_bytes(stdout, None) == len(left)
        out, err = [], []
        remaining = len(left) + len(right)
        # The last drain has room to see EOF, even after an exact-budget read.
        for budget in [*budgets, remaining + 1]:
            assert queued_pipe_bytes(stdout, stderr) == remaining
            stdout, stderr, count = drain_pipes(selector, stdout, stderr, out, err, timeout=0, byte_budget=budget)
            assert count == min(remaining, budget)
            remaining -= count
        assert stdout is stderr is None and not selector.get_map()
        assert (b"".join(out), b"".join(err)) == (left, right)
    assert queued_pipe_bytes(*streams, None) == 0


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 48), st.integers(1, 48), st.integers(8, 128))
@example(10, 10, 16)
def test_exit_snapshot_retains_both_queued_streams_up_to_the_shared_cap(left: int, right: int, budget: int) -> None:
    tmp_path = Path.cwd()
    real_open_exit_watcher = processes.open_exit_watcher

    def wait_for_exit_then_watch(process: subprocess.Popen[bytes]) -> ExitWatcher:
        # Let the child write to both pipes and exit before reading starts.
        wait_until(lambda: pid_gone(process.pid), message="child did not exit before watcher opened")
        return real_open_exit_watcher(process)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(processes, "EXIT_DRAIN_MAX_BYTES", 8)
        monkeypatch.setattr(processes, "EXIT_DRAIN_SNAPSHOT_MAX_BYTES", 128)
        monkeypatch.setattr(processes, "open_exit_watcher", wait_for_exit_then_watch)
        source = (
            "import sys; "
            f"sys.stdout.buffer.write(b'o' * {left}); sys.stdout.buffer.flush(); "
            f"sys.stderr.buffer.write(b'e' * {right}); sys.stderr.buffer.flush()"
        )
        result = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
        assert (result.reason, result.exit_code) == ("exited", 0)
        assert result.stdout == "o" * left
        assert result.stderr == "e" * right

        monkeypatch.setattr(processes, "EXIT_DRAIN_SNAPSHOT_MAX_BYTES", budget)
        capped = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
        assert (capped.reason, capped.exit_code) == ("exited", 0)
        assert len(capped.stdout) + len(capped.stderr) == min(left + right, budget)
        assert result.stdout.startswith(capped.stdout) and result.stderr.startswith(capped.stderr)


@pytest.mark.integration
def test_continuous_writes_after_exit_respect_the_budget_and_leave_the_scope_reusable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_drain_pipes = processes.drain_pipes
    drain_calls: list[tuple[int, int]] = []

    def record_drain_pipes(
        selector: selectors.BaseSelector,
        stdout_pipe: IO[bytes] | None,
        stderr_pipe: IO[bytes] | None,
        stdout_chunks: list[bytes],
        stderr_chunks: list[bytes],
        *,
        timeout: float,
        byte_budget: int,
    ) -> tuple[IO[bytes] | None, IO[bytes] | None, int]:
        out, err, count = real_drain_pipes(
            selector,
            stdout_pipe,
            stderr_pipe,
            stdout_chunks,
            stderr_chunks,
            timeout=timeout,
            byte_budget=byte_budget,
        )
        drain_calls.append((byte_budget, count))
        return out, err, count

    monkeypatch.setattr(processes, "EXIT_DRAIN_SECONDS", 1.0)
    monkeypatch.setattr(processes, "drain_pipes", record_drain_pipes)
    pid_file = tmp_path / "writer.pid"
    ready_file = tmp_path / "writer.ready"
    descendant_source = (
        "import os, pathlib, sys, time; "
        "parent = int(sys.argv[1]); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f"pathlib.Path({str(ready_file)!r}).write_text('ready'); "
        "\nwhile os.getppid() == parent:\n"
        "    time.sleep(0.001)\n"
        "out = b'o' * 1000\n"
        "err = b'e' * 1000\n"
        "for _ in range(3000):\n"
        "    try:\n"
        "        os.write(1, out)\n"
        "        os.write(2, err)\n"
        "    except OSError:\n"
        "        break\n"
    )
    parent_source = (
        "import os, pathlib, subprocess, sys, time; "
        f"subprocess.Popen([sys.executable, '-c', {descendant_source!r}, str(os.getpid())], start_new_session=True); "
        f"ready = pathlib.Path({str(ready_file)!r}); "
        "\nwhile not ready.exists():\n"
        "    time.sleep(0.005)\n"
    )
    try:
        scope = ProcessScope()
        result = scope.run(request(tmp_path, parent_source, timeout_seconds=10.0))
    finally:
        kill_pid(pid_file)
    assert drain_calls
    assert all(count <= budget for budget, count in drain_calls)
    total_drained = sum(count for _, count in drain_calls)
    assert 0 < total_drained <= EXIT_DRAIN_MAX_BYTES
    assert result.reason == "exited" and result.exit_code == 0
    assert len(result.stdout) + len(result.stderr) >= total_drained
    assert not set(result.stdout) - {"o"} and not set(result.stderr) - {"e"}
    assert scope.pids() == ()
    assert scope.run(request(tmp_path, "print('next')")).stdout == "next\n"


# Fixes: 5d4c9d623
@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    st.text(alphabet="aβ🙂\r\n\x00", min_size=1, max_size=9),
    st.integers(257, 8193),
    st.booleans(),
)
@example("a🙂\r\nb", 4095, True)
@example("β\r", 257, False)
def test_duplex_pipes_preserve_the_complete_input_after_eof_and_broken_pipe(
    pattern: str, chunk_size: int, capture: bool
) -> None:
    """The child fills stderr before reading stdin and returns its input in independently sized blocks."""
    scope = ProcessScope()
    tmp_path = Path.cwd()
    empty_result = scope.run(
        request(
            tmp_path,
            "import sys, time; time.sleep(0.1); print(repr(sys.stdin.buffer.read()))",
            stdin_text="",
        )
    )
    assert (empty_result.reason, empty_result.exit_code, empty_result.stdout) == ("exited", 0, "b''\n")

    early_exit = scope.run(request(tmp_path, "import sys; print('bye'); sys.exit(7)", stdin_text="x" * 262_144))
    assert (early_exit.reason, early_exit.exit_code, early_exit.stdout) == ("exited", 7, "bye\n")

    payload = pattern * (150_000 // len(pattern) + 1)
    source = (
        "import sys\n"
        r"sys.stderr.buffer.write(b'line\r\n' * 30000 + b'\xff\r')"
        "\n"
        "sys.stderr.buffer.flush()\n"
        "count = 0\n"
        f"while chunk := sys.stdin.buffer.read({chunk_size}):\n"
        "    sys.stdout.buffer.write(chunk)\n"
        "    count += len(chunk)\n"
        "print(count, file=sys.stderr)\n"
    )
    result = scope.run(request(Path.cwd(), source, stdin_text=payload, capture_stdout=capture, timeout_seconds=30))
    assert (result.reason, result.exit_code) == ("exited", 0)
    assert result.stdout == (payload.replace("\r\n", "\n").replace("\r", "\n") if capture else "")
    assert result.stderr == "line\n" * 30000 + f"\ufffd\n{len(payload.encode())}\n"
    assert scope.pids() == ()


# Fixes: 5d4c9d623
@pytest.mark.property
@given(st.integers(1, 512), st.integers(1, 512), st.integers(1, 1024))
@example(8, 8, 10)
def test_live_pipes_preserve_deferred_bytes_before_new_writes_under_a_shared_budget(left, right, budget):
    with contextlib.ExitStack() as stack:
        selector = stack.enter_context(selectors.DefaultSelector())
        streams = []
        writers = []
        for channel, payload in (("stdout", b"x" * left), ("stderr", b"y" * right)):
            read_fd, write_fd = os.pipe()
            stream = stack.enter_context(os.fdopen(read_fd, "rb", buffering=0))
            stack.callback(os.close, write_fd)
            writers.append(write_fd)
            os.set_blocking(read_fd, False)
            selector.register(stream, selectors.EVENT_READ, channel)
            assert os.write(write_fd, payload) == len(payload)
            streams.append(stream)
        out = []
        err = []
        _, _, count = drain_pipes(selector, *streams, out, err, timeout=0.05, byte_budget=budget)
        assert count == min(left + right, budget)
        assert sum(map(len, out + err)) == count
        assert queued_pipe_bytes(*streams) == left + right - count
        assert os.write(writers[0], b"end") == 3
        assert os.write(writers[1], b"tail") == 4
        remaining = left + right - count + 7
        assert queued_pipe_bytes(*streams) == remaining
        _, _, second = drain_pipes(selector, *streams, out, err, timeout=0, byte_budget=budget)
        assert second == min(remaining, budget)
        assert queued_pipe_bytes(*streams) == remaining - second
        for stream, chunks, original in zip(
            streams, (out, err), (b"x" * left + b"end", b"y" * right + b"tail"), strict=True
        ):
            assert b"".join(chunks) + (stream.read() or b"") == original


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs a pidfd")


def require_exit_events() -> None:
    """Skip on a host that refuses the descriptors, where a scope checks at intervals."""
    try:
        for descriptor in (os.pidfd_open(os.getpid()), os.eventfd(0)):
            os.close(descriptor)
    except (AttributeError, OSError) as exc:
        pytest.skip(f"this host gives no event for an exit: {exc}")


def counted_checks(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record the result of each look at a child."""
    checks: list[bool] = []
    real = processes.child_exited

    def counted(process: subprocess.Popen[bytes]) -> tuple[bool, bool]:
        result = real(process)
        checks.append(result[0])
        return result

    monkeypatch.setattr(processes, "child_exited", counted)
    return checks


@linux_only
@pytest.mark.parametrize("open_pipes", [True, False])
def test_a_running_child_costs_its_scope_no_checks(tmp_path: Path, monkeypatch, open_pipes: bool) -> None:
    require_exit_events()
    checks = counted_checks(monkeypatch)
    source = "import os, time; " + ("" if open_pipes else "os.close(1); os.close(2); ") + "time.sleep(0.5)"
    assert ProcessScope().run(request(tmp_path, source)).exit_code == 0
    # One at the start, one for each pipe that closes, and one for the exit.
    assert checks[-1] and len(checks) <= 4


@linux_only
@pytest.mark.parametrize("missing", ["pidfd_open", "eventfd"])
def test_a_child_is_checked_at_intervals_when_the_host_gives_no_event(tmp_path: Path, monkeypatch, missing) -> None:
    def refuse(*args: object) -> int:
        raise OSError(errno.EMFILE, "too many open files")

    checks = counted_checks(monkeypatch)
    monkeypatch.setattr(os, missing, refuse)
    opened = len(os.listdir("/proc/self/fd"))
    assert ProcessScope().run(request(tmp_path, "import time; time.sleep(0.3); print('ok')")).stdout == "ok\n"
    assert len(checks) > 4 and len(os.listdir("/proc/self/fd")) == opened


@linux_only
@pytest.mark.parametrize("room", [0, 1])
def test_a_child_is_checked_at_intervals_when_epoll_has_no_room_for_its_events(
    tmp_path: Path, monkeypatch, room
) -> None:
    class FullSelector(selectors.EpollSelector):
        watched = 0

        def register(self, fileobj, events, data=None):
            if data == "watched":
                self.watched += 1
                if self.watched > room:
                    raise OSError(errno.ENOSPC, "no space left on device")
            return super().register(fileobj, events, data)

    checks = counted_checks(monkeypatch)
    monkeypatch.setattr(selectors, "DefaultSelector", FullSelector)
    assert ProcessScope().run(request(tmp_path, "import time; time.sleep(0.3); print('ok')")).stdout == "ok\n"
    assert len(checks) > 4


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.floats(0.0, 0.1), st.sampled_from([0.0, 0.05, 0.2]), st.booleans())
@example(0.05, 0.2, True)
def test_a_stop_from_another_thread_ends_a_child_that_ignores_it_when_its_grace_ends(delay, grace, started) -> None:
    """The waiting thread sleeps until an event, so the stop has to wake it to keep the new deadline."""
    scope = ProcessScope()
    source = "trap '' TERM; echo ready; while :; do sleep 1; done"
    env = {"PATH": "/usr/bin:/bin"}
    command = ProcessRequest(argv=("/bin/sh", "-c", source), cwd=Path("/"), env=env, timeout_seconds=None)
    results = []
    runner = threading.Thread(target=lambda: results.append(scope.run(command)), daemon=True)
    runner.start()
    wait_until(lambda: bool(scope.pids()), message="the child did not start")
    if started:
        time.sleep(0.05)
    time.sleep(delay)
    asked = time.monotonic()
    scope.request_stop(grace_seconds=grace)
    runner.join(timeout=10)
    assert results and results[0].reason == "stopped"
    assert time.monotonic() - asked < grace + 2

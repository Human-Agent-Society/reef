"""Regression tests for non-blocking binary I/O in ProcessScope.run (#3218, #3219, #3220)."""

from __future__ import annotations

import contextlib
import errno
import hashlib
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
from tests.support.polling import wait_until, written_pid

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

pytestmark = pytest.mark.unit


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


@given(st.integers(min_value=1, max_value=255))
@example(errno.ENOENT)
@example(errno.ESRCH)
@example(errno.EACCES)
def test_only_disappearance_during_a_proc_stat_read_counts_as_exit(number: int) -> None:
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


def test_large_stdin_exceeding_pipe_buffer_is_delivered_to_slow_child(tmp_path: Path) -> None:
    payload = "0123456789abcdef" * 16_384  # 256 KiB
    expected_bytes = payload.encode("utf-8")
    expected_digest = hashlib.sha256(expected_bytes).hexdigest()
    source = (
        "import hashlib, sys, time; "
        "time.sleep(0.3); "
        "data = sys.stdin.buffer.read(); "
        "print(f'{len(data)}:{hashlib.sha256(data).hexdigest()}')"
    )
    result = ProcessScope().run(request(tmp_path, source, stdin_text=payload))
    assert result.reason == "exited"
    assert result.exit_code == 0
    assert result.stdout == f"{len(expected_bytes)}:{expected_digest}\n"
    assert result.stderr == ""


def test_empty_stdin_delivers_eof_and_early_exit_ignores_broken_pipe(tmp_path: Path) -> None:
    empty_result = ProcessScope().run(
        request(
            tmp_path,
            "import sys, time; time.sleep(0.1); print(repr(sys.stdin.buffer.read()))",
            stdin_text="",
        )
    )
    assert (empty_result.reason, empty_result.exit_code, empty_result.stdout) == ("exited", 0, "b''\n")

    early_exit = ProcessScope().run(
        request(tmp_path, "import sys; print('bye'); sys.exit(7)", stdin_text="x" * 262_144)
    )
    assert (early_exit.reason, early_exit.exit_code, early_exit.stdout) == ("exited", 7, "bye\n")


def test_exited_child_returns_promptly_when_detached_grandchild_holds_pipes(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    source = (
        "import pathlib, subprocess, sys; "
        "proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid)); "
        "print('done', flush=True); "
        "print('note', file=sys.stderr, flush=True)"
    )
    started = time.monotonic()
    try:
        result = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
        elapsed = time.monotonic() - started
    finally:
        kill_pid(pid_file)
    assert elapsed < 2.0
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 0, "done\n", "note\n")


def test_exited_child_cleans_up_same_group_background_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "bg.pid"
    source = (
        "import pathlib, subprocess, sys; "
        "proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=False); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid)); "
        "print('done', flush=True)"
    )
    started = time.monotonic()
    try:
        result = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
        elapsed = time.monotonic() - started
        bg_pid = int(pid_file.read_text().strip())
        wait_until(lambda: pid_gone(bg_pid))
    finally:
        kill_pid(pid_file)
    assert elapsed < 2.0
    assert (result.reason, result.exit_code, result.stdout) == ("exited", 0, "done\n")


def test_exited_child_cleans_up_same_group_background_process_with_devnull_output(tmp_path: Path) -> None:
    pid_file = tmp_path / "bg-devnull.pid"
    source = (
        "import pathlib, subprocess, sys; "
        "proc = subprocess.Popen("
        "[sys.executable, '-c', 'import time; time.sleep(30)'], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=False"
        "); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid)); "
        "print('done', flush=True)"
    )
    started = time.monotonic()
    try:
        result = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
        elapsed = time.monotonic() - started
        bg_pid = int(pid_file.read_text().strip())
        wait_until(lambda: pid_gone(bg_pid))
    finally:
        kill_pid(pid_file)
    assert elapsed < 2.0
    assert (result.reason, result.exit_code, result.stdout) == ("exited", 0, "done\n")


def test_child_exiting_during_empty_selector_sleep_is_not_reported_as_timed_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    result = ProcessScope().run(request(tmp_path, source, timeout_seconds=5.0, grace_seconds=0.0))
    assert slept
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 0, "", "")


def test_timed_out_child_does_not_hang_on_detached_grandchild(tmp_path: Path) -> None:
    pid_file = tmp_path / "detached.pid"
    source = (
        "import pathlib, subprocess, sys, time; "
        "proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(proc.pid)); "
        "time.sleep(30)"
    )
    started = time.monotonic()
    try:
        result = ProcessScope().run(request(tmp_path, source, timeout_seconds=0.5, grace_seconds=0.0))
        elapsed = time.monotonic() - started
    finally:
        kill_pid(pid_file)
    assert elapsed < 2.5
    assert result.reason == "timed_out"


def test_non_utf8_output_is_decoded_with_replacement_and_normalized_newlines(tmp_path: Path) -> None:
    raw_source = (
        "import sys; "
        r"sys.stdout.buffer.write(b'ok-\xff\xfe-done\n'); "
        r"sys.stderr.buffer.write(b'ok-\xff\xfe-done\n'); "
        "sys.stdout.buffer.flush(); sys.stderr.buffer.flush()"
    )
    result = ProcessScope().run(request(tmp_path, raw_source))
    assert result.reason == "exited"
    assert result.exit_code == 0
    assert result.stdout == "ok-\ufffd\ufffd-done\n"
    assert result.stderr == "ok-\ufffd\ufffd-done\n"

    crlf_result = ProcessScope().run(request(tmp_path, r"import sys; sys.stdout.buffer.write(b'a\r\nb\rc\n')"))
    assert crlf_result.stdout == "a\nb\nc\n"


class FakeExitWatcher(ExitWatcher):
    """Fixed ExitWatcher result for Darwin EPERM regression tests."""

    def __init__(self, state: tuple[bool, bool]) -> None:
        self.state = state

    def check(self) -> tuple[bool, bool]:
        return self.state

    def close(self) -> None:
        return None


def test_open_exit_watcher_falls_back_when_darwin_lacks_kqueue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(select, "kqueue", raising=False)
    process = subprocess.Popen([sys.executable, "-c", "pass"], cwd=tmp_path)
    watcher = open_exit_watcher(process)
    try:
        wait_until(lambda: watcher.check()[0], message="fallback watcher did not observe exit")
        assert watcher.check() == (True, False)
    finally:
        watcher.close()
        process.wait()


def test_drain_pipes_caps_reads_across_both_pipes_at_byte_budget() -> None:
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    os.set_blocking(out_r, False)
    os.set_blocking(err_r, False)
    selector = selectors.DefaultSelector()
    stdout_pipe = os.fdopen(out_r, "rb", buffering=0)
    stderr_pipe = os.fdopen(err_r, "rb", buffering=0)
    selector.register(stdout_pipe, selectors.EVENT_READ, "stdout")
    selector.register(stderr_pipe, selectors.EVENT_READ, "stderr")
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    try:
        os.write(out_w, b"o" * 8)
        os.write(err_w, b"e" * 8)
        _, _, read_total = drain_pipes(
            selector,
            stdout_pipe,
            stderr_pipe,
            stdout_chunks,
            stderr_chunks,
            timeout=0.5,
            byte_budget=10,
        )
        assert read_total == 10
        assert sum(len(chunk) for chunk in stdout_chunks) + sum(len(chunk) for chunk in stderr_chunks) == 10
    finally:
        os.close(out_w)
        os.close(err_w)
        stdout_pipe.close()
        stderr_pipe.close()
        selector.close()


def test_queued_pipe_bytes_sums_open_pipes_and_ignores_unavailable() -> None:
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    stdout_pipe = os.fdopen(out_r, "rb", buffering=0)
    stderr_pipe = os.fdopen(err_r, "rb", buffering=0)
    try:
        os.write(out_w, b"o" * 7)
        os.write(err_w, b"e" * 5)
        assert queued_pipe_bytes(stdout_pipe, stderr_pipe) == 12
        assert queued_pipe_bytes(stdout_pipe, None) == 7
    finally:
        os.close(out_w)
        os.close(err_w)
        stdout_pipe.close()
        stderr_pipe.close()
    assert queued_pipe_bytes(stdout_pipe, stderr_pipe, None) == 0


def test_post_exit_drain_preserves_queued_output_above_default_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open_exit_watcher = processes.open_exit_watcher

    def wait_for_exit_then_watch(process: subprocess.Popen[bytes]) -> ExitWatcher:
        # Let the child write to both pipes and exit before reading starts.
        wait_until(lambda: pid_gone(process.pid), message="child did not exit before watcher opened")
        return real_open_exit_watcher(process)

    monkeypatch.setattr(processes, "EXIT_DRAIN_MAX_BYTES", 8)
    monkeypatch.setattr(processes, "EXIT_DRAIN_SNAPSHOT_MAX_BYTES", 128)
    monkeypatch.setattr(processes, "open_exit_watcher", wait_for_exit_then_watch)
    source = (
        "import sys; "
        "sys.stdout.buffer.write(b'o' * 10); sys.stdout.buffer.flush(); "
        "sys.stderr.buffer.write(b'e' * 10); sys.stderr.buffer.flush()"
    )
    result = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
    assert (result.reason, result.exit_code) == ("exited", 0)
    assert result.stdout == "o" * 10
    assert result.stderr == "e" * 10

    monkeypatch.setattr(processes, "EXIT_DRAIN_SNAPSHOT_MAX_BYTES", 16)
    capped = ProcessScope().run(request(tmp_path, source, timeout_seconds=10.0))
    assert (capped.reason, capped.exit_code) == ("exited", 0)
    assert len(capped.stdout) + len(capped.stderr) == 16


def test_exit_watcher_check_and_close_are_serialized_with_scope_condition(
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
            if not check_held_lock:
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


def test_post_exit_drain_does_not_exceed_byte_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        ProcessScope().run(request(tmp_path, parent_source, timeout_seconds=10.0))
    finally:
        kill_pid(pid_file)
    assert drain_calls
    assert all(count <= budget for budget, count in drain_calls)
    total_drained = sum(count for _, count in drain_calls)
    assert 0 < total_drained <= EXIT_DRAIN_MAX_BYTES


def test_darwin_permission_error_is_suppressed_only_when_exit_is_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")

    def deny_killpg(_pgid: int, _signum: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", deny_killpg)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path)
    try:
        child = RunningProcess(process, request(tmp_path, "pass"))
        child.exit_watcher = FakeExitWatcher((False, False))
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
    finally:
        process.kill()
        process.wait()


def test_process_scope_run_raises_promptly_on_darwin_eperm_for_live_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_killpg = os.killpg
    killpg_calls: list[int] = []
    pid_file = tmp_path / "live.pid"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(processes, "open_exit_watcher", lambda _proc: FakeExitWatcher((False, False)))

    def deny_killpg(pgid: int, signum: int) -> None:
        killpg_calls.append(signum)
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", deny_killpg)
    scope = ProcessScope()
    source = f"import os, pathlib, time; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(30)"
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
        if pid_file.exists():
            with contextlib.suppress(ValueError, ProcessLookupError, PermissionError):
                real_killpg(int(pid_file.read_text().strip()), signal.SIGKILL)
        if pid_file.exists():
            with contextlib.suppress(ValueError, ChildProcessError, OSError):
                os.waitpid(int(pid_file.read_text().strip()), 0)


# Fixes: 5d4c9d623
@settings(max_examples=5, deadline=None)
@given(
    st.text(alphabet="aβ🙂\r\n\x00", min_size=1, max_size=9),
    st.integers(257, 8193),
    st.booleans(),
)
@example("a🙂\r\nb", 4095, True)
@example("β\r", 257, False)
def test_duplex_pipes_preserve_the_complete_input_while_draining_both_outputs(pattern, chunk_size, capture):
    """The child fills stderr before reading stdin and returns its input in independently sized blocks."""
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
    result = ProcessScope().run(
        request(Path.cwd(), source, stdin_text=payload, capture_stdout=capture, timeout_seconds=30)
    )
    assert (result.reason, result.exit_code) == ("exited", 0)
    assert result.stdout == (payload.replace("\r\n", "\n").replace("\r", "\n") if capture else "")
    assert result.stderr == "line\n" * 30000 + f"\ufffd\n{len(payload.encode())}\n"


# Fixes: 5d4c9d623
@given(st.integers(1, 512), st.integers(1, 512), st.integers(1, 1024))
@example(8, 8, 10)
def test_post_exit_budget_is_shared_across_pipes_and_deferred_bytes_remain_readable(left, right, budget):
    with contextlib.ExitStack() as stack:
        selector = stack.enter_context(selectors.DefaultSelector())
        streams = []
        for channel, payload in (("stdout", b"x" * left), ("stderr", b"y" * right)):
            read_fd, write_fd = os.pipe()
            stream = stack.enter_context(os.fdopen(read_fd, "rb", buffering=0))
            stack.callback(os.close, write_fd)
            os.set_blocking(read_fd, False)
            selector.register(stream, selectors.EVENT_READ, channel)
            assert os.write(write_fd, payload) == len(payload)
            streams.append(stream)
        out = []
        err = []
        _, _, count = drain_pipes(selector, *streams, out, err, timeout=0.05, byte_budget=budget)
        assert count == min(left + right, budget)
        assert sum(map(len, out + err)) == count
        for stream, chunks, original in zip(streams, (out, err), (b"x" * left, b"y" * right), strict=True):
            assert b"".join(chunks) + (stream.read() or b"") == original

"""Regression tests for non-blocking binary I/O in ProcessScope.run (#3218, #3219, #3220)."""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.polling import wait_until, written_pid

from reef.execution import processes
from reef.execution.processes import ProcessRequest, ProcessScope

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
        except FileNotFoundError:
            return True
        # Comm (field 2) may contain spaces or parentheses; state follows the final ')'.
        _, sep, rest = stat.rpartition(")")
        return bool(sep) and rest.lstrip().startswith("Z")
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not state or state.startswith("Z")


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

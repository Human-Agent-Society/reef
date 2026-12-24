"""The owner guard runs one command and retires its process group when the owner goes away."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from tests.support.polling import became_true, written_pid

from reef.execution import owner_guard

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")

#: A command that ignores SIGTERM, writes its process ID to the file named by its first argument, and waits.
STUBBORN = (
    "import os, signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "time.sleep(60)\n"
)
#: As STUBBORN, in a shell: it writes its process ID long before a short timeout, also on a loaded machine.
STUBBORN_SHELL = "trap '' TERM; echo $$ > \"$0\"; exec sleep 60"


def start_guard(*options: str) -> tuple[subprocess.Popen[bytes], int]:
    """A guard that runs the arguments after ``--`` in ``options``, and the write end of its owner pipe."""
    read_fd, write_fd = os.pipe()
    try:
        guard = subprocess.Popen(
            [sys.executable, str(owner_guard.SCRIPT), str(read_fd), *options],
            pass_fds=(read_fd,),
            start_new_session=True,
        )
    finally:
        os.close(read_fd)
    return guard, write_fd


def gone(pid: int) -> bool:
    """Whether ``pid`` names no process within 5 s; a process that init has not reaped yet still counts."""

    def exited() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    return became_true(exited, timeout_seconds=5.0, interval_seconds=0.02)


def test_a_closed_owner_pipe_kills_a_command_that_ignores_sigterm_after_the_grace(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    guard, owner = start_guard("--grace-seconds", "0.2", "--", sys.executable, "-c", STUBBORN, str(pid_file))
    command = written_pid(pid_file)
    started = time.monotonic()
    os.close(owner)

    assert guard.wait(timeout=10) == -signal.SIGKILL
    assert time.monotonic() - started >= 0.2
    assert gone(command)


def test_a_timeout_retires_the_group_while_the_owner_is_present(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    guard, owner = start_guard("--timeout-seconds", "0.5", "--", "/bin/sh", "-c", STUBBORN_SHELL, str(pid_file))
    command = written_pid(pid_file)
    try:
        assert guard.wait(timeout=10) == -signal.SIGKILL
        assert gone(command)
    finally:
        os.close(owner)


def test_the_command_keeps_its_own_double_dash_and_option_like_arguments() -> None:
    read_fd, write_fd = os.pipe()
    try:
        result = subprocess.run(
            [sys.executable, str(owner_guard.SCRIPT), str(read_fd), "--", "printf", "%s|", "--", "--timeout-seconds"],
            pass_fds=(read_fd,),
            start_new_session=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert (result.returncode, result.stdout) == (0, "--|--timeout-seconds|")


@pytest.mark.parametrize(("exit_code", "expected"), [(0, 0), (3, 3), (-signal.SIGTERM, 128 + signal.SIGTERM)])
def test_the_guard_exits_with_the_status_of_a_command_that_exits(exit_code: int, expected: int) -> None:
    ending = f"os.kill(os.getpid(), {-exit_code})" if exit_code < 0 else f"sys.exit({exit_code})"
    guard, owner = start_guard("--", sys.executable, "-c", f"import os, sys\n{ending}")
    try:
        assert guard.wait(timeout=10) == expected
    finally:
        os.close(owner)


def test_retire_group_after_exit_stops_a_descendant_that_outlives_the_command(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    # The guard ends the group 0.1 s after the command: the command stays until its descendant runs.
    script = (
        "import pathlib, subprocess, sys, time\n"
        f"pid_file = pathlib.Path({str(pid_file)!r})\n"
        f"subprocess.Popen([sys.executable, '-c', {STUBBORN!r}, str(pid_file)])\n"
        "while not (pid_file.exists() and pid_file.read_text()):\n"
        "    time.sleep(0.01)\n"
    )
    guard, owner = start_guard(
        "--grace-seconds", "0.1", "--retire-group-after-exit", "--", sys.executable, "-c", script
    )
    try:
        descendant = written_pid(pid_file)
        assert guard.wait(timeout=10) == -signal.SIGKILL
        assert gone(descendant)
    finally:
        os.close(owner)


def test_stop_on_signal_retires_the_group_when_the_guard_is_terminated(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    guard, owner = start_guard(
        "--grace-seconds", "0.1", "--stop-on-signal", "--", sys.executable, "-c", STUBBORN, str(pid_file)
    )
    try:
        command = written_pid(pid_file)
        guard.send_signal(signal.SIGTERM)
        assert guard.wait(timeout=10) == -signal.SIGKILL
        assert gone(command)
    finally:
        os.close(owner)


def test_fast_exit_wakes_immediately_on_sigchld_without_polling_floor() -> None:
    read_fd, write_fd = os.pipe()
    driver = (
        "import importlib.util, sys, time\n"
        f"spec = importlib.util.spec_from_file_location('owner_guard', {str(owner_guard.SCRIPT)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "mod.CHECK_SECONDS = 5.0\n"
        "started = time.monotonic()\n"
        f"code = mod.main([{str(read_fd)!r}, '--', sys.executable, '-c', 'pass'])\n"
        "print(f'{code}:{time.monotonic() - started:.4f}')\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", driver],
            pass_fds=(read_fd,),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    finally:
        os.close(read_fd)
        os.close(write_fd)
    code_text, elapsed_text = result.stdout.strip().split(":", 1)
    assert int(code_text) == 0
    assert float(elapsed_text) < 2.0

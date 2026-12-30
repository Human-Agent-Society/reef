"""Run one command in the process group of this guard, and retire the group when its owner goes away.

Usage: ``python owner_guard.py OWNER_FD [--timeout-seconds S] [--grace-seconds S] [--stop-on-signal]
[--retire-group-after-exit] -- COMMAND...``

The caller starts the guard as the leader of a new session and keeps the write end of a pipe; ``OWNER_FD`` is the
read end. The command runs in the guard's process group, so the guard reaches it and every descendant that stays in
the group. The guard stops the group when one of these happens first:

- the owner closes the pipe, or the owner dies, even by SIGKILL;
- ``--timeout-seconds`` pass;
- the guard receives SIGTERM or SIGINT, with ``--stop-on-signal`` only;
- the command exits, with ``--retire-group-after-exit`` only.

To stop the group, the guard sends SIGTERM to it, waits ``--grace-seconds`` (0 by default) and then sends SIGKILL to
it. The guard reaps the command first, so no zombie outlives it, and stays through the whole grace, since a
descendant that ignores SIGTERM can outlive the command. The SIGKILL also ends the guard. With a grace of 0, the
guard sends SIGKILL at once. When the command exits and nothing stops the group, the guard exits with the command's
status, or with 128 plus the signal that ended the command.

This is lifecycle protection, not a sandbox: a process that leaves the group escapes it. The script imports nothing
from Reef, so a caller runs it by path, ``SCRIPT``, also where Reef cannot be imported.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

#: The path of this script, which callers run with the Python interpreter.
SCRIPT = Path(__file__)
#: The longest time, in seconds, between two checks of the stop conditions.
CHECK_SECONDS = 0.1


def retire_group(command: subprocess.Popen[bytes], grace_seconds: float) -> None:
    """Stop the guard's process group as the module docstring describes. Does not return: SIGKILL ends the guard."""
    if os.getpgrp() != os.getpid():
        raise RuntimeError("the owner guard must lead its process group")
    if grace_seconds > 0:
        # The guard stays to escalate, so it ignores the SIGTERM that it sends to its own group.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        grace_end = time.monotonic() + grace_seconds
        os.killpg(os.getpid(), signal.SIGTERM)
        try:
            command.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            command.kill()
            command.wait()
        time.sleep(max(0.0, grace_end - time.monotonic()))
    os.killpg(os.getpid(), signal.SIGKILL)


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run a command and retire its process group when its owner leaves.")
    parser.add_argument("owner_fd", type=int)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--grace-seconds", type=float, default=0.0)
    parser.add_argument("--stop-on-signal", action="store_true")
    parser.add_argument("--retire-group-after-exit", action="store_true")
    # The command follows the first "--" whole, so argparse never reads its arguments, its own "--" included.
    if "--" not in arguments or arguments.index("--") == len(arguments) - 1:
        parser.error("give the command after --")
    separator = arguments.index("--")
    options = parser.parse_args(arguments[:separator])
    command_arguments = arguments[separator + 1 :]
    stopping = False

    def request_stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    def child_exited(signum: int, frame: object) -> None:
        return

    if options.stop_on_signal:
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
    wake_read, wake_write = os.pipe()
    os.set_blocking(wake_read, False)
    os.set_blocking(wake_write, False)
    previous_chld = signal.signal(signal.SIGCHLD, child_exited)
    previous_wakeup = signal.set_wakeup_fd(wake_write, warn_on_full_buffer=False)
    try:
        command = subprocess.Popen(command_arguments, close_fds=True)
        deadline = None if options.timeout_seconds is None else time.monotonic() + options.timeout_seconds
        with selectors.DefaultSelector() as selector:
            selector.register(options.owner_fd, selectors.EVENT_READ)
            selector.register(wake_read, selectors.EVENT_READ)
            while command.poll() is None and not stopping:
                wait_seconds = CHECK_SECONDS
                if deadline is not None:
                    wait_seconds = min(wait_seconds, deadline - time.monotonic())
                    if wait_seconds <= 0:
                        break
                events = selector.select(wait_seconds)
                owner_closed = False
                for key, _ in events:
                    if key.fd == wake_read:
                        with contextlib.suppress(BlockingIOError):
                            os.read(wake_read, 64)
                    elif key.fd == options.owner_fd and not os.read(options.owner_fd, 1):
                        owner_closed = True
                if owner_closed:
                    break
    finally:
        signal.set_wakeup_fd(previous_wakeup)
        signal.signal(signal.SIGCHLD, previous_chld)
        os.close(wake_read)
        os.close(wake_write)
    os.close(options.owner_fd)
    if command.returncode is None or options.retire_group_after_exit:
        retire_group(command, options.grace_seconds)
    return command.returncode if command.returncode >= 0 else 128 - command.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

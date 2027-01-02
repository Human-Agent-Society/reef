"""Stop the process groups of an owner that ended without stopping them, such as by SIGKILL.

A process that the owner starts in a session of its own gets no signal when the owner is killed: it keeps its port, its
GPU memory and the control lease. So the owner runs one guard beside its groups (``GroupGuard``). The guard is a small
process in its own session, which holds the read end of a pipe; only the owner has the write end, so the pipe ends with
the owner, however it ends. The guard then stops each group that the owner named and did not take back: SIGTERM, up to
``GRACE_SECONDS`` for a clean stop, and SIGKILL.

The guard stands outside the groups, so a group keeps its leader, its process ID, its signals and its exit status, and
the guard can see when it is gone. ``owner_guard`` is the other form: it runs the command below itself, for a caller
whose own children are killed first.

The script imports nothing from Reef, so that it starts fast.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from typing import IO

#: How long a group may take to stop, the same time that ``reef serve`` gives it.
GRACE_SECONDS = 30.0
#: The time between two looks at a group that stops.
CHECK_SECONDS = 0.05


class GroupGuard:
    """The owner's side of the guard: ``spawn`` a process as the leader of a group, and ``remove`` the group once it is
    gone, or ``stop`` what is left of it.

    The guard starts with the first group. On a system without process groups, it does nothing. ``close`` ends the
    guard; it then stops the groups that are left, as after a death of the owner. ``lock`` keeps the lines and the life
    of the pipe whole for several threads.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        #: The write end of the guard's pipe, which only this process holds; None before the guard starts.
        self.commands: IO[bytes] | None = None

    def spawn(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        stdout: IO[str] | int | None = None,
        stderr: int | None = None,
        pass_fds: tuple[int, ...] = (),
    ) -> subprocess.Popen[bytes]:
        """Start ``command`` with these options of ``Popen`` in a session of its own; its group stops when this process
        ends before it removes the group."""
        if os.name != "posix":
            return subprocess.Popen(command, env=env, cwd=cwd, stdout=stdout, stderr=stderr)
        with self.lock:
            # The guard starts first: when it cannot start, there is no process yet that nothing would stop.
            if self.commands is None:
                # -S and -E: the guard needs the standard library only, whatever the environment of the owner adds.
                self.process = subprocess.Popen(
                    [sys.executable, "-E", "-S", __file__], stdin=subprocess.PIPE, start_new_session=True
                )
                self.commands = self.process.stdin
            process = subprocess.Popen(
                command,
                env=env,
                cwd=cwd,
                stdout=stdout,
                stderr=stderr,
                pass_fds=pass_fds,
                start_new_session=True,
            )
            self.tell(f"+{process.pid}\n")
        return process

    def remove(self, group: int) -> None:
        """Forget ``group``, which is gone: the system can give its number to another one."""
        with self.lock:
            self.tell(f"-{group}\n")

    def stop(self, group: int, grace_seconds: float) -> None:
        """Stop what is left of ``group``, with SIGKILL after ``grace_seconds``, and forget it. The caller has reaped
        the leader."""
        if os.name == "posix":
            try:
                os.getpgid(group)
            except ProcessLookupError:
                stop_groups({group}, grace_seconds)
            # Else a new process has the number of the leader. The system gives it only after the last one of the
            # group has ended, so nothing is left.
        self.remove(group)

    def tell(self, line: str) -> None:
        """Write ``line`` to the guard, if one runs. The caller holds ``lock``."""
        if self.commands is None:
            return
        # A guard that someone killed protects nothing, and its loss stops no service.
        with contextlib.suppress(BrokenPipeError):
            self.commands.write(line.encode("ascii"))
            self.commands.flush()

    def close(self) -> None:
        """End the guard; safe to call repeatedly."""
        with self.lock:
            process, self.process, commands, self.commands = self.process, None, self.commands, None
        if process is None or commands is None:
            return
        with contextlib.suppress(BrokenPipeError):
            commands.close()
        process.wait()


def is_running(group: int) -> bool:
    """Whether a process of ``group`` is left."""
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # A process of another user is in it: it runs, and no signal reaches it.
        return True
    return True


def stop_groups(groups: set[int], grace_seconds: float) -> None:
    """Send SIGTERM to each group, wait until all are gone, and after ``grace_seconds`` send SIGKILL to the rest."""
    for group in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while (groups := {group for group in groups if is_running(group)}) and time.monotonic() < deadline:
        time.sleep(CHECK_SECONDS)
    for group in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)


def guard(commands: IO[bytes], grace_seconds: float = GRACE_SECONDS) -> None:
    """Keep the groups that ``commands`` names, one ``+GROUP`` or ``-GROUP`` a line, and stop them at its end."""
    groups: set[int] = set()
    for line in commands:
        # The owner can die within a write: a part of a number names no group.
        if not line.endswith(b"\n"):
            break
        group = int(line[1:])
        if line[:1] == b"+":
            groups.add(group)
        else:
            groups.discard(group)
    stop_groups(groups, grace_seconds)


__all__ = ["GRACE_SECONDS", "GroupGuard", "guard"]


if __name__ == "__main__":
    # The owner's terminal and supervisor stop the owner, and its end reaches the guard through the pipe.
    for ignored in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(ignored, signal.SIG_IGN)
    guard(sys.stdin.buffer)

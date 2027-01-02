"""Process ownership shared by executors and background jobs.

It uses the standard library, ``lifecycle`` and the base error ``InternalError`` only.

Scopes own direct children and signal their POSIX process groups. They cannot
reclaim detached descendants, containers, or remote sandboxes owned by a program.
"""

from __future__ import annotations

import contextlib
import errno
import math
import os
import select
import selectors
import signal
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, RLock
from types import MappingProxyType
from typing import IO, Literal

from reef.core.errors import InternalError
from reef.execution.lifecycle import Execution, validate_wait_timeout

#: The wait between two checks of a child whose end gives no event (``ExitWatcher.descriptors``).
POLL_INTERVAL_SECONDS = 0.05
#: The longest wait for an event; epoll refuses a wait of weeks.
MAX_WAIT_SECONDS = 3600.0
STDIN_CHUNK_BYTES = 32_768
READ_CHUNK_BYTES = 65_536
EXIT_DRAIN_SECONDS = 0.05
EXIT_DRAIN_MAX_BYTES = 1_048_576
EXIT_DRAIN_SNAPSHOT_MAX_BYTES = 16 * EXIT_DRAIN_MAX_BYTES


def close_pipe(selector: selectors.BaseSelector, pipe: IO[bytes] | None) -> None:
    if pipe is None:
        return
    with contextlib.suppress(KeyError, ValueError):
        selector.unregister(pipe)
    with contextlib.suppress(OSError):
        pipe.close()


def read_pipe(
    selector: selectors.BaseSelector,
    pipe: IO[bytes],
    chunks: list[bytes],
    max_bytes: int = READ_CHUNK_BYTES,
) -> tuple[bool, int]:
    """Read available bytes from a non-blocking pipe; return ``(closed, byte_count)``."""
    read_size = min(READ_CHUNK_BYTES, max_bytes)
    if read_size <= 0:
        return False, 0
    try:
        data = os.read(pipe.fileno(), read_size)
    except BlockingIOError:
        return False, 0
    except OSError:
        close_pipe(selector, pipe)
        return True, 0
    if not data:
        close_pipe(selector, pipe)
        return True, 0
    chunks.append(data)
    return False, len(data)


def queued_pipe_bytes(*pipes: IO[bytes] | None) -> int:
    """Return bytes currently queued across open output pipes, or 0 if unavailable."""
    try:
        import array
        import fcntl
        import termios

        fionread = termios.FIONREAD
    except (ImportError, AttributeError):
        return 0
    total = 0
    for pipe in pipes:
        if pipe is None:
            continue
        buf = array.array("i", [0])
        with contextlib.suppress(OSError, ValueError):
            fcntl.ioctl(pipe.fileno(), fionread, buf, True)
            if buf[0] > 0:
                total += buf[0]
    return total


def drain_pipes(
    selector: selectors.BaseSelector,
    stdout_pipe: IO[bytes] | None,
    stderr_pipe: IO[bytes] | None,
    stdout_chunks: list[bytes],
    stderr_chunks: list[bytes],
    *,
    timeout: float,
    byte_budget: int,
) -> tuple[IO[bytes] | None, IO[bytes] | None, int]:
    """Drain readable output until EOF, ``timeout`` elapses, or ``byte_budget`` is consumed."""
    read_total = 0
    deadline = time.monotonic() + timeout
    while (stdout_pipe is not None or stderr_pipe is not None) and read_total < byte_budget:
        remaining = 0.0 if timeout == 0 else deadline - time.monotonic()
        if timeout > 0 and remaining <= 0:
            break
        events = selector.select(timeout=remaining)
        if not events:
            break
        for key, _ in events:
            remaining_budget = byte_budget - read_total
            if remaining_budget <= 0:
                break
            if key.data == "stdout" and stdout_pipe is not None:
                closed, count = read_pipe(selector, stdout_pipe, stdout_chunks, max_bytes=remaining_budget)
                read_total += count
                if closed:
                    stdout_pipe = None
            elif key.data == "stderr" and stderr_pipe is not None:
                closed, count = read_pipe(selector, stderr_pipe, stderr_chunks, max_bytes=remaining_budget)
                read_total += count
                if closed:
                    stderr_pipe = None
    return stdout_pipe, stderr_pipe, read_total


class ChildPipes:
    """The standard streams of one child, which ``ProcessScope.run`` serves without blocking.

    Values: ``stdin``, ``stdout`` and ``stderr`` are the parent's ends of the child's pipes, and None once closed or
    when the child has none. ``stdin_left`` is the input that is not written yet. ``stdout_chunks`` and
    ``stderr_chunks`` are the output read so far, in order. ``selector`` watches the open pipes from
    ``open_selector`` on.

    Purpose: ``ProcessScope.run`` makes one for each child, serves it until the child exits, drains it and closes it.
    """

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.stdin: IO[bytes] | None = process.stdin
        self.stdout: IO[bytes] | None = process.stdout
        self.stderr: IO[bytes] | None = process.stderr
        self.stdin_left = memoryview(b"")
        self.stdout_chunks: list[bytes] = []
        self.stderr_chunks: list[bytes] = []
        self.selector: selectors.BaseSelector | None = None

    def open_selector(self) -> None:
        self.selector = selectors.DefaultSelector()

    def opened_selector(self) -> selectors.BaseSelector:
        if self.selector is None:
            raise RuntimeError("the pipes of a child are served only after open_selector")
        return self.selector

    def register(self, stdin_bytes: bytes | None) -> None:
        """Watch the pipes, and write ``stdin_bytes`` to the child's input as it takes them."""
        selector = self.opened_selector()
        if self.stdin is not None:
            if stdin_bytes:
                os.set_blocking(self.stdin.fileno(), False)
                selector.register(self.stdin, selectors.EVENT_WRITE, "stdin")
                self.stdin_left = memoryview(stdin_bytes)
            else:
                self.close_stdin()
        for pipe, name in ((self.stdout, "stdout"), (self.stderr, "stderr")):
            if pipe is not None:
                os.set_blocking(pipe.fileno(), False)
                selector.register(pipe, selectors.EVENT_READ, name)

    def watch(self, descriptors: tuple[int, ...]) -> tuple[int, ...]:
        """End a wait of ``serve`` also when one of ``descriptors`` is readable, until ``unwatch``. Return the
        descriptors, or none when the system has no room to watch them (``ENOSPC``: epoll's limit for each user)."""
        for number, descriptor in enumerate(descriptors):
            try:
                self.opened_selector().register(descriptor, selectors.EVENT_READ, "watched")
            except OSError:
                self.unwatch(descriptors[:number])
                return ()
        return descriptors

    def unwatch(self, descriptors: tuple[int, ...]) -> None:
        for descriptor in descriptors:
            self.opened_selector().unregister(descriptor)

    def serve(self, seconds: float) -> None:
        """Write input and read output for one wait of at most ``seconds``."""
        selector = self.opened_selector()
        if not selector.get_map():
            time.sleep(seconds)
            return
        for key, _ in selector.select(timeout=seconds):
            if key.data == "stdin":
                self.write_stdin()
            elif key.data == "stdout" and self.stdout is not None:
                closed, _ = read_pipe(selector, self.stdout, self.stdout_chunks)
                if closed:
                    self.stdout = None
            elif key.data == "stderr" and self.stderr is not None:
                closed, _ = read_pipe(selector, self.stderr, self.stderr_chunks)
                if closed:
                    self.stderr = None

    def write_stdin(self) -> None:
        """Write one chunk of the input, and close the pipe after the last one or when the child closed its end."""
        if self.stdin is None:
            return
        try:
            written = os.write(self.stdin.fileno(), self.stdin_left[:STDIN_CHUNK_BYTES])
        except BlockingIOError:
            return
        except OSError:
            written = 0
        self.stdin_left = self.stdin_left[written:]
        if written == 0 or not self.stdin_left:
            self.close_stdin()

    def close_stdin(self) -> None:
        close_pipe(self.opened_selector(), self.stdin)
        self.stdin = None

    def output_open(self) -> bool:
        return self.stdout is not None or self.stderr is not None

    def drain(self, *, timeout: float, byte_budget: int) -> int:
        """Read the output that is left within both limits (``drain_pipes``). Return the number of bytes read."""
        self.stdout, self.stderr, count = drain_pipes(
            self.opened_selector(),
            self.stdout,
            self.stderr,
            self.stdout_chunks,
            self.stderr_chunks,
            timeout=timeout,
            byte_budget=byte_budget,
        )
        return count

    def close(self) -> None:
        """Close the pipes that are still open, and the selector."""
        pipes = (self.stdin, self.stdout, self.stderr)
        if self.selector is not None:
            for pipe in pipes:
                close_pipe(self.selector, pipe)
            self.selector.close()
            return
        for pipe in pipes:
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()


def decode_output(chunks: list[bytes]) -> str:
    if not chunks:
        return ""
    return b"".join(chunks).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def child_exited(process: subprocess.Popen[bytes]) -> tuple[bool, bool]:
    """Return ``(exited, still_zombie)`` without blocking or prematurely freeing the PID."""
    if process.returncode is not None:
        return True, False
    if sys.platform == "linux":
        try:
            if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                return True, True
            return False, False
        except (AttributeError, ChildProcessError):
            return process.poll() is not None, False
    return process.poll() is not None, False


class ExitWatcher(ABC):
    """Non-blocking observer of one child's exit state owned by ProcessScope.run.

    check returns ``(exited, still_zombie)`` without blocking. Subclasses that
    keep an OS handle release it in close; close is idempotent. descriptors are
    readable when check can give another result or wake was called; with none,
    the caller checks again every POLL_INTERVAL_SECONDS. wake ends the caller's
    wait for them, from any thread, and check takes the wake back.
    """

    @abstractmethod
    def check(self) -> tuple[bool, bool]: ...

    @abstractmethod
    def close(self) -> None: ...

    def descriptors(self) -> tuple[int, ...]:
        return ()

    def wake(self) -> None:
        return None


class PollExitWatcher(ExitWatcher):
    """ExitWatcher backed by ``child_exited`` or ``process.poll()``.

    process is the watched child. use_waitid selects ``child_exited``; when
    False, check falls back directly to ``process.poll()``.
    """

    def __init__(self, process: subprocess.Popen[bytes], *, use_waitid: bool) -> None:
        self.process = process
        self.use_waitid = use_waitid

    def check(self) -> tuple[bool, bool]:
        if self.use_waitid:
            return child_exited(self.process)
        return self.process.poll() is not None, False

    def close(self) -> None:
        return None


class EventExitWatcher(ExitWatcher):
    """ExitWatcher of Linux, whose descriptors give an event for the child's exit and for a wake.

    process is the watched child, not reaped yet. pidfd is readable once it has
    exited. woken is an eventfd. Both are closed when closed is True. The
    scope's condition serializes the calls.
    """

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        """Raise OSError when the kernel or the limit of open files refuses a descriptor, and AttributeError when this
        Python has none."""
        self.process = process
        self.closed = False
        self.pidfd = os.pidfd_open(process.pid)
        try:
            self.woken = os.eventfd(0, os.EFD_CLOEXEC | os.EFD_NONBLOCK)
        except (AttributeError, OSError):
            os.close(self.pidfd)
            raise

    def check(self) -> tuple[bool, bool]:
        with contextlib.suppress(BlockingIOError):
            os.eventfd_read(self.woken)
        return child_exited(self.process)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            os.close(self.pidfd)
            os.close(self.woken)

    def descriptors(self) -> tuple[int, ...]:
        return self.pidfd, self.woken

    def wake(self) -> None:
        os.eventfd_write(self.woken, 1)


def open_exit_watcher(process: subprocess.Popen[bytes]) -> ExitWatcher:
    """Observe child exit without reaping when supported."""
    if sys.platform == "linux":
        try:
            return EventExitWatcher(process)
        except (AttributeError, OSError):
            return PollExitWatcher(process, use_waitid=True)
    if sys.platform == "darwin":
        try:
            kq = select.kqueue()
        except (AttributeError, OSError):
            return PollExitWatcher(process, use_waitid=False)
        try:
            event = select.kevent(
                process.pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            events = kq.control([event], 1, 0)
        except (AttributeError, OSError):
            kq.close()
            return PollExitWatcher(process, use_waitid=False)

        def event_exited(ev: select.kevent) -> bool:
            if ev.flags & select.KQ_EV_ERROR:
                return ev.data == errno.ESRCH
            return bool(ev.fflags & select.KQ_NOTE_EXIT)

        already_exited = False
        if events:
            if event_exited(events[0]):
                already_exited = True
                kq.close()
            else:
                kq.close()
                return PollExitWatcher(process, use_waitid=False)

        class KqueueExitWatcher(ExitWatcher):
            """ExitWatcher backed by Darwin kqueue NOTE_EXIT without reaping."""

            def __init__(self) -> None:
                self.exited = already_exited
                self.closed = already_exited

            def check(self) -> tuple[bool, bool]:
                if process.returncode is not None:
                    return True, False
                if self.exited:
                    return True, True
                if self.closed:
                    return process.poll() is not None, False
                try:
                    ready = kq.control(None, 1, 0)
                except OSError:
                    self.close()
                    return process.poll() is not None, False
                if not ready:
                    return False, False
                if event_exited(ready[0]):
                    self.exited = True
                    self.close()
                    return True, True
                self.close()
                return process.poll() is not None, False

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    kq.close()

        return KqueueExitWatcher()
    return PollExitWatcher(process, use_waitid=True)


class ProcessSetup(ABC):
    """A child-side setup operation with no input or result, used only by local process adapters.

    Implementations apply inherited resource limits before exec, or raise to
    fail the spawn. Instances are passed to Popen only at this boundary.
    """

    @abstractmethod
    def apply(self) -> None: ...


@dataclass(frozen=True)
class ProcessRequest:
    """One local launch, made by an executor or command adapter and read by ProcessScope.run.

    argv is a nonempty tuple of NUL-free strings with a nonempty executable.
    cwd is an absolute Path. env is a copied, read-only string mapping whose
    nonempty keys contain neither '=' nor NUL, and whose values contain no NUL.
    timeout_seconds is None (no deadline) or finite and positive; grace_seconds
    is finite and nonnegative. stdin_text is UTF-8-encoded text or None for closed stdin; a surrogate escape in it, as
    ``os.environ`` has for a byte that is not UTF-8, is sent as that byte.
    capture_stdout selects capture versus discard; stderr is always captured.
    new_session selects process-group versus direct-child signals. pass_fds is
    a tuple of distinct nonnegative integer file descriptors borrowed until spawn.
    setup is None or a ProcessSetup applied in the child before exec.
    Paths, executable availability and open descriptors are checked by the OS at spawn.
    """

    argv: tuple[str, ...]
    cwd: Path
    env: Mapping[str, str]
    timeout_seconds: float | None
    grace_seconds: float = 0.0
    stdin_text: str | None = None
    capture_stdout: bool = True
    new_session: bool = True
    pass_fds: tuple[int, ...] = ()
    setup: ProcessSetup | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.argv, tuple)
            or not self.argv
            or not all(isinstance(arg, str) and "\0" not in arg for arg in self.argv)
            or not self.argv[0]
        ):
            raise ValueError("argv must contain a nonempty executable and NUL-free arguments")
        if not isinstance(self.cwd, Path) or not self.cwd.is_absolute():
            raise ValueError("cwd must be an absolute Path")
        if not isinstance(self.env, Mapping) or any(
            not isinstance(key, str)
            or not key
            or "=" in key
            or "\0" in key
            or not isinstance(value, str)
            or "\0" in value
            for key, value in self.env.items()
        ):
            raise ValueError("env must contain valid environment names and string values")
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))
        for name, value in (("timeout_seconds", self.timeout_seconds), ("grace_seconds", self.grace_seconds)):
            if name == "timeout_seconds" and value is None:
                continue
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
                or (name == "timeout_seconds" and value == 0)
            ):
                raise ValueError(
                    f"{name} must be finite and {'positive' if name == 'timeout_seconds' else 'nonnegative'}"
                )
        if self.stdin_text is not None and not isinstance(self.stdin_text, str):
            raise ValueError("stdin_text must be text or None")
        if not isinstance(self.capture_stdout, bool) or not isinstance(self.new_session, bool):
            raise ValueError("output and session flags must be booleans")
        if (
            not isinstance(self.pass_fds, tuple)
            or any(type(fd) is not int or fd < 0 for fd in self.pass_fds)
            or len(set(self.pass_fds)) != len(self.pass_fds)
        ):
            raise ValueError("pass_fds must contain distinct nonnegative integers")
        if self.setup is not None and not isinstance(self.setup, ProcessSetup):
            raise ValueError("setup must implement ProcessSetup")


@dataclass(frozen=True)
class ProcessResult:
    """A reaped child's exit status, captured output and first accepted termination cause.

    reason is exited, timed_out, or stopped. exit_code is an integer (negative
    for a POSIX signal); stdout and stderr are UTF-8 decoded text with invalid
    byte sequences replaced by U+FFFD and newlines normalized to LF, empty when
    discarded. A stop or timeout remains the reason even if the child
    subsequently exits 0. ProcessScope.run makes these values; command adapters
    interpret them.
    """

    reason: Literal["exited", "timed_out", "stopped"]
    exit_code: int
    stdout: str
    stderr: str

    def __post_init__(self) -> None:
        if self.reason not in ("exited", "timed_out", "stopped") or type(self.exit_code) is not int:
            raise ValueError("invalid process result")
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise ValueError("process output must be text")


class ProcessScopeClosedError(InternalError, RuntimeError):
    """A launch was refused because its scope has received a stop request."""


class RunningProcess:
    """One child owned by a scope, with its immutable request and mutable stop state.

    process is a Popen returned for request. reason starts as exited; the first
    termination request sets it to stopped or timed_out and sets kill_at to a
    monotonic deadline. Later requests do not change either. The scope's
    condition protects these fields. kill_sent records whether KILL was already
    sent, so a reaped group is never signalled twice. exit_watcher observes
    direct child exit without reaping while ProcessScope.run owns the watcher.
    signal_error records an unsuppressed PermissionError so cleanup does not
    retry a failed kill or block waiting on an unstoppable child. Only
    ProcessScope creates and reads this state.
    """

    def __init__(self, process: subprocess.Popen[bytes], request: ProcessRequest) -> None:
        if not isinstance(process, subprocess.Popen) or not isinstance(request, ProcessRequest):
            raise ValueError("a running process needs a child and its request")
        self.process = process
        self.request = request
        self.reason: Literal["exited", "timed_out", "stopped"] = "exited"
        self.kill_at: float | None = None
        self.kill_sent = False
        self.exit_watcher: ExitWatcher | None = None
        self.signal_error: PermissionError | None = None

    def confirm_exit_without_reaping(self) -> bool:
        if self.process.returncode is not None:
            return True
        if self.exit_watcher is None:
            return False
        exited, _ = self.exit_watcher.check()
        return exited

    def signal(self, signum: int) -> None:
        """Signal the group or child; an already removed target needs no signal."""
        if signum == signal.SIGKILL and self.kill_sent:
            return
        try:
            if self.request.new_session:
                os.killpg(self.process.pid, signum)
            else:
                self.process.send_signal(signum)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            # Darwin reports EPERM when signalling a process group that holds only zombies.
            # Confirm the direct child exited without reaping before suppressing it.
            if not (sys.platform == "darwin" and self.request.new_session and self.confirm_exit_without_reaping()):
                self.signal_error = exc
                raise
        if signum == signal.SIGKILL:
            self.kill_sent = True

    def request_stop(self, reason: Literal["timed_out", "stopped"], grace_seconds: float) -> None:
        """Accept only the first stop cause and send TERM, or KILL for zero grace."""
        if self.kill_at is None:
            self.reason = reason
            self.kill_at = time.monotonic() + grace_seconds
            try:
                self.signal(signal.SIGTERM if grace_seconds else signal.SIGKILL)
            finally:
                # The thread that waits for the exit has new times to keep, or an error to raise.
                if self.exit_watcher is not None:
                    self.exit_watcher.wake()


SCOPE_TOPOLOGY_LOCK = RLock()


class ProcessScope(Execution):
    """A thread-safe owner of local executions; initially open and empty.

    live maps each unique child PID to its RunningProcess until run has reaped
    it and finished handling its output. closed means new launches are refused,
    not that existing children have finished. cleanup_error records the first
    PermissionError from a failed live-child signal when run skips reaping, so
    wait_closed raises it instead of returning True. run and request_stop
    serialize spawn/registration against closure. wait_closed returns True only
    after a stop request, an empty live set, and no cleanup_error. Repeated
    stop requests are idempotent. children contains scopes attached for this
    job's local executions; attachment transfers shutdown responsibility to
    this scope. Only unattached scopes may be attached, and a scope cannot
    attach itself or an ancestor. It never owns a remote resource. Attached
    scopes remain owned until this scope is discarded.
    """

    def __init__(self) -> None:
        self.condition = Condition()
        self.live: dict[int, RunningProcess] = {}
        self.closed = False
        self.cleanup_error: PermissionError | None = None
        self.children: set[ProcessScope] = set()
        self.parent: ProcessScope | None = None

    def attach(self, child: ProcessScope) -> None:
        """Own an unattached child scope; repeated attachment to this parent is idempotent.

        Refuse cycles and other parents. A closing parent stops the child and
        rejects attachment, so no new execution escapes a concurrent shutdown.
        """
        with SCOPE_TOPOLOGY_LOCK, self.condition:
            ancestor: ProcessScope | None = self
            while ancestor is not None:
                if ancestor is child:
                    raise ValueError("process scopes cannot form a cycle")
                ancestor = ancestor.parent
            if child.parent is not None and child.parent is not self:
                raise ValueError("a process scope already has an owner")
            if self.closed:
                child.request_stop()
                raise ProcessScopeClosedError("the job process scope is stopping")
            child.parent = self
            self.children.add(child)

    def pids(self) -> tuple[int, ...]:
        """Return the current direct-child PIDs in launch order."""
        with self.condition:
            return tuple(self.live)

    def request_stop(self, *, grace_seconds: float | None = None) -> None:
        """Refuse launches and stop current children using their grace, or a nonnegative override."""
        if grace_seconds is not None and (
            isinstance(grace_seconds, bool)
            or not isinstance(grace_seconds, int | float)
            or not math.isfinite(grace_seconds)
            or grace_seconds < 0
        ):
            raise ValueError("grace_seconds must be finite and nonnegative")
        with self.condition:
            self.closed = True
            for child in self.live.values():
                grace = child.request.grace_seconds if grace_seconds is None else grace_seconds
                child.request_stop("stopped", grace)
            for child_scope in self.children:
                child_scope.request_stop(grace_seconds=grace_seconds)
            self.condition.notify_all()

    def wait_closed(self, timeout_seconds: float | None = None) -> bool:
        """Wait for closure and reaping; raise cleanup_error if set, else return False on timeout."""
        validate_wait_timeout(timeout_seconds)
        with self.condition:
            deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
            if not self.condition.wait_for(lambda: self.closed and not self.live, timeout=timeout_seconds):
                return False
            if self.cleanup_error is not None:
                raise self.cleanup_error
            children = tuple(self.children)
        for child in children:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not child.wait_closed(remaining):
                return False
        return True

    def wait_for_exit(
        self, child: RunningProcess, exit_watcher: ExitWatcher, pipes: ChildPipes, deadline: float | None
    ) -> bool:
        """Serve the pipes of ``child`` until it exits, and signal it when its time or its grace ends. Return whether
        it is still a zombie, whose PID no other process can have."""
        descriptors = pipes.watch(exit_watcher.descriptors())
        longest = MAX_WAIT_SECONDS if descriptors else POLL_INTERVAL_SECONDS
        while True:
            with self.condition:
                exited, still_zombie = exit_watcher.check()
                if exited:
                    pipes.unwatch(descriptors)
                    return still_zombie
                if child.signal_error is not None:
                    raise child.signal_error
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    child.request_stop("timed_out", child.request.grace_seconds)
                if child.kill_at is not None and now >= child.kill_at:
                    child.signal(signal.SIGKILL)
                next_deadline = child.kill_at if child.kill_at is not None else deadline
                interval = (
                    longest
                    if next_deadline is None or child.kill_sent
                    else max(0.001, min(longest, next_deadline - now))
                )
            pipes.serve(interval)

    def reap(self, child: RunningProcess, pipes: ChildPipes, *, still_zombie: bool) -> int:
        """Reap the exited ``child``, stop the rest of its session and read the output that is left. Return its exit
        code."""
        pipes.close_stdin()
        queued_bytes = queued_pipe_bytes(pipes.stdout, pipes.stderr)
        # Preserve output already queued at direct-child exit (e.g. enlarged Linux pipes)
        # under a finite snapshot cap, while bounding additional descendant output.
        drain_budget = max(EXIT_DRAIN_MAX_BYTES, min(queued_bytes, EXIT_DRAIN_SNAPSHOT_MAX_BYTES))
        drain_bytes = 0
        if still_zombie and child.request.new_session:
            with self.condition:
                child.signal(signal.SIGKILL)
        exit_code = child.process.wait()
        if not still_zombie and child.request.new_session and pipes.output_open():
            # If exit observation fell back to process.poll(), the direct child is already reaped.
            # Drain immediately readable output first and signal only if a pipe stays open.
            drain_bytes = pipes.drain(timeout=0.0, byte_budget=drain_budget)
            if pipes.output_open():
                with self.condition:
                    child.signal(signal.SIGKILL)
        pipes.drain(timeout=EXIT_DRAIN_SECONDS, byte_budget=drain_budget - drain_bytes)
        return exit_code

    def run(self, request: ProcessRequest) -> ProcessResult:
        """Launch and reap one request. OS launch errors propagate; stopped scopes reject before spawning.

        Standard streams use non-blocking binary pipes so stdin larger than a pipe
        buffer is delivered in full across poll intervals, child exit does not
        block on descendants holding inherited output pipes open, and captured
        output is decoded as UTF-8 with ``errors="replace"`` and newlines
        normalized to LF. Timeout and stop return distinct results after reaping.
        An exception in the calling thread forces child cleanup before it
        propagates.
        """
        with self.condition:
            if self.closed:
                raise ProcessScopeClosedError("the process scope is stopping; no new process")
            stdin_bytes = None if request.stdin_text is None else request.stdin_text.encode("utf-8", "surrogateescape")
            process = subprocess.Popen(
                request.argv,
                cwd=request.cwd,
                env=dict(request.env),
                stdin=subprocess.DEVNULL if stdin_bytes is None else subprocess.PIPE,
                stdout=subprocess.PIPE if request.capture_stdout else subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=request.new_session,
                pass_fds=request.pass_fds,
                preexec_fn=None if request.setup is None else request.setup.apply,  # noqa: PLW1509
            )
            child = RunningProcess(process, request)
            self.live[process.pid] = child
        deadline = None if request.timeout_seconds is None else time.monotonic() + request.timeout_seconds
        pipes = ChildPipes(process)
        exit_watcher: ExitWatcher | None = None
        wait_on_exit = True
        try:
            pipes.open_selector()
            exit_watcher = open_exit_watcher(process)
            with self.condition:
                child.exit_watcher = exit_watcher
            pipes.register(stdin_bytes)
            still_zombie = self.wait_for_exit(child, exit_watcher, pipes, deadline)
            exit_code = self.reap(child, pipes, still_zombie=still_zombie)
            with self.condition:
                return ProcessResult(
                    child.reason, exit_code, decode_output(pipes.stdout_chunks), decode_output(pipes.stderr_chunks)
                )
        except BaseException:
            with self.condition:
                if child.signal_error is not None:
                    wait_on_exit = False
                    if self.cleanup_error is None:
                        self.cleanup_error = child.signal_error
                else:
                    try:
                        child.signal(signal.SIGKILL)
                    except PermissionError as exc:
                        wait_on_exit = False
                        if self.cleanup_error is None:
                            self.cleanup_error = exc
                        raise
            if wait_on_exit:
                process.wait()
            raise
        finally:
            if exit_watcher is not None:
                with self.condition:
                    child.exit_watcher = None
                    exit_watcher.close()
            pipes.close()
            # Popen's context manager closes any remaining pipes and waits after exit or a killable exception.
            if wait_on_exit:
                with process:
                    pass
            with self.condition:
                self.live.pop(process.pid)
                self.condition.notify_all()


CURRENT_PROCESS_SCOPE: ContextVar[ProcessScope | None] = ContextVar("job_process_scope", default=None)


def http_readiness_command(python: str, endpoint: str) -> list[str]:
    """Check HTTP readiness without a shell or an optional HTTP client."""
    return [
        python,
        "-c",
        (
            "import sys, urllib.request; "
            "urllib.request.build_opener(urllib.request.ProxyHandler({})).open(sys.argv[1], timeout=5).close()"
        ),
        endpoint,
    ]

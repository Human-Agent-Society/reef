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

POLL_INTERVAL_SECONDS = 0.05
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
    keep an OS handle release it in close; close is idempotent.
    """

    @abstractmethod
    def check(self) -> tuple[bool, bool]: ...

    @abstractmethod
    def close(self) -> None: ...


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


def open_exit_watcher(process: subprocess.Popen[bytes]) -> ExitWatcher:
    """Observe child exit without reaping when supported."""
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
    is finite and nonnegative. stdin_text is UTF-8-encoded text or None for closed stdin.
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
            self.signal(signal.SIGTERM if grace_seconds else signal.SIGKILL)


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
            stdin_bytes = None if request.stdin_text is None else request.stdin_text.encode("utf-8")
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
        selector: selectors.BaseSelector | None = None
        exit_watcher: ExitWatcher | None = None
        stdin_pipe: IO[bytes] | None = process.stdin
        stdout_pipe: IO[bytes] | None = process.stdout
        stderr_pipe: IO[bytes] | None = process.stderr
        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        stdin_view = memoryview(b"")
        stdin_offset = 0
        wait_on_exit = True
        try:
            selector = selectors.DefaultSelector()
            exit_watcher = open_exit_watcher(process)
            with self.condition:
                child.exit_watcher = exit_watcher
            if stdin_bytes is not None and stdin_pipe is not None:
                if not stdin_bytes:
                    close_pipe(selector, stdin_pipe)
                    stdin_pipe = None
                else:
                    os.set_blocking(stdin_pipe.fileno(), False)
                    selector.register(stdin_pipe, selectors.EVENT_WRITE, "stdin")
                    stdin_view = memoryview(stdin_bytes)
            if stdout_pipe is not None:
                os.set_blocking(stdout_pipe.fileno(), False)
                selector.register(stdout_pipe, selectors.EVENT_READ, "stdout")
            if stderr_pipe is not None:
                os.set_blocking(stderr_pipe.fileno(), False)
                selector.register(stderr_pipe, selectors.EVENT_READ, "stderr")
            while True:
                with self.condition:
                    exited, still_zombie = exit_watcher.check()
                    if exited:
                        break
                    if child.signal_error is not None:
                        raise child.signal_error
                    now = time.monotonic()
                    if deadline is not None and now >= deadline:
                        child.request_stop("timed_out", request.grace_seconds)
                    if child.kill_at is not None and now >= child.kill_at:
                        child.signal(signal.SIGKILL)
                    next_deadline = child.kill_at if child.kill_at is not None else deadline
                    interval = (
                        POLL_INTERVAL_SECONDS
                        if next_deadline is None
                        else max(0.001, min(POLL_INTERVAL_SECONDS, next_deadline - now))
                    )
                if not selector.get_map():
                    time.sleep(interval)
                    continue
                for key, _ in selector.select(timeout=interval):
                    if key.data == "stdin" and stdin_pipe is not None and stdin_bytes is not None:
                        chunk = stdin_view[stdin_offset : stdin_offset + STDIN_CHUNK_BYTES]
                        try:
                            written = os.write(stdin_pipe.fileno(), chunk)
                        except BlockingIOError:
                            continue
                        except OSError:
                            close_pipe(selector, stdin_pipe)
                            stdin_pipe = None
                            continue
                        if written == 0:
                            close_pipe(selector, stdin_pipe)
                            stdin_pipe = None
                            continue
                        stdin_offset += written
                        if stdin_offset >= len(stdin_bytes):
                            close_pipe(selector, stdin_pipe)
                            stdin_pipe = None
                    elif key.data == "stdout" and stdout_pipe is not None:
                        closed, _ = read_pipe(selector, stdout_pipe, stdout_chunks)
                        if closed:
                            stdout_pipe = None
                    elif key.data == "stderr" and stderr_pipe is not None:
                        closed, _ = read_pipe(selector, stderr_pipe, stderr_chunks)
                        if closed:
                            stderr_pipe = None
            close_pipe(selector, stdin_pipe)
            stdin_pipe = None
            queued_bytes = queued_pipe_bytes(stdout_pipe, stderr_pipe)
            # Preserve output already queued at direct-child exit (e.g. enlarged Linux pipes)
            # under a finite snapshot cap, while bounding additional descendant output.
            drain_budget = max(EXIT_DRAIN_MAX_BYTES, min(queued_bytes, EXIT_DRAIN_SNAPSHOT_MAX_BYTES))
            if still_zombie:
                if request.new_session:
                    with self.condition:
                        child.signal(signal.SIGKILL)
                exit_code = process.wait()
                drain_bytes = 0
            else:
                exit_code = process.wait()
                drain_bytes = 0
                if request.new_session and (stdout_pipe is not None or stderr_pipe is not None):
                    # If exit observation fell back to process.poll(), the direct child is already reaped.
                    # Drain immediately readable output first and signal only if a pipe stays open.
                    stdout_pipe, stderr_pipe, drain_bytes = drain_pipes(
                        selector,
                        stdout_pipe,
                        stderr_pipe,
                        stdout_chunks,
                        stderr_chunks,
                        timeout=0.0,
                        byte_budget=drain_budget,
                    )
                    if stdout_pipe is not None or stderr_pipe is not None:
                        with self.condition:
                            child.signal(signal.SIGKILL)
            stdout_pipe, stderr_pipe, _ = drain_pipes(
                selector,
                stdout_pipe,
                stderr_pipe,
                stdout_chunks,
                stderr_chunks,
                timeout=EXIT_DRAIN_SECONDS,
                byte_budget=drain_budget - drain_bytes,
            )
            with self.condition:
                return ProcessResult(
                    child.reason, exit_code, decode_output(stdout_chunks), decode_output(stderr_chunks)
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
            if selector is not None:
                close_pipe(selector, stdin_pipe)
                close_pipe(selector, stdout_pipe)
                close_pipe(selector, stderr_pipe)
                selector.close()
            else:
                for pipe in (stdin_pipe, stdout_pipe, stderr_pipe):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()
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

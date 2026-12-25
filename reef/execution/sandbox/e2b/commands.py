"""Wait for a command of an E2B sandbox, also over drops of its output stream.

The stream of a command can end while the command still runs. :func:`wait_process` then opens a new stream to the same
process, as another start could repeat the command's side effects. A stream gives only the output from its start on, so
:class:`RecordedCommand`, which runs for hours, keeps the command's output and exit status in files of the sandbox: a
drop loses neither.

This module needs the E2B SDK; :mod:`reef.execution.sandbox.e2b.executor` loads it when a command starts.
"""

from __future__ import annotations

import logging
import math
import secrets
import shlex
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, wait
from contextvars import copy_context
from dataclasses import dataclass

from connectrpc.code import Code
from connectrpc.errors import ConnectError
from e2b import (
    CommandExitException,
    CommandHandle,
    CommandResult,
    NotFoundException,
    Sandbox,
    SandboxNotRunningException,
    TimeoutException,
)

from reef.execution.sandbox.e2b.executor import E2BSession
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from reef.execution.sandbox.remote import MAX_OUTPUT_BYTES

logger = logging.getLogger(__package__)

#: How long a new stream must last, in seconds, for Reef to forget the drops before it.
STEADY_STREAM_S = 10.0
#: How often a recorded command looks whether to stop, in seconds.
STOP_POLL_S = 0.5


@dataclass(frozen=True)
class StreamRetries:
    """When Reef opens a new stream to a command whose stream failed.

    Values: ``drops`` holds the error classes of a failed stream, and ``codes`` the codes that count when the error is a
    ``ConnectError``. ``ends`` holds the subclasses of ``drops`` that no new stream can help, such as the exit of the
    command. Reef opens at most ``count`` (0 or more) new streams, for at most ``outage_s`` seconds; a stream that
    lasts ``STEADY_STREAM_S`` starts both again. ``pause_s`` is the wait before each new stream but the first.
    Purpose: ``E2BSession.launch`` and :class:`RecordedCommand` give theirs to :func:`wait_process`.
    """

    drops: tuple[type[Exception], ...]
    codes: frozenset[Code]
    ends: tuple[type[Exception], ...] = ()
    count: float = math.inf
    outage_s: float = math.inf
    pause_s: float = 0.0


#: A process in the jail: ``E2BSession.launch``.
LAUNCH_RETRIES = StreamRetries(
    drops=(ConnectError,), codes=frozenset({Code.INTERNAL, Code.UNKNOWN, Code.UNAVAILABLE}), count=2
)
#: A command that runs for hours: only its end, the loss of the sandbox or a long outage ends the wait.
RECORDED_RETRIES = StreamRetries(
    drops=(Exception,),
    codes=frozenset(Code),
    ends=(CommandExitException, NotFoundException, SandboxNotRunningException),
    outage_s=120.0,
    pause_s=2.0,
)


def wait_process(
    sandbox: Sandbox, process: CommandHandle, deadline: float, retries: StreamRetries, given_up: threading.Event
) -> CommandResult:
    """Wait for the command of ``process``, also over a drop of its stream, until the monotonic ``deadline``.

    Raise the last error of a stream when ``retries`` allows no new one or ``given_up`` is set, and ``TimeoutException``
    after the deadline.
    """
    process_id = process.pid
    stream: CommandHandle | None = process
    remaining = 0.0
    connected_at: float | None = None
    failing_since: float | None = None
    reconnects = 0
    while True:
        try:
            if stream is None:
                stream = sandbox.commands.connect(process_id, timeout=remaining)
                connected_at = time.monotonic()
            return stream.wait()
        except retries.ends:
            raise
        except retries.drops as exc:
            failure = exc
        now = time.monotonic()
        if failing_since is None or (connected_at is not None and now - connected_at >= STEADY_STREAM_S):
            failing_since, reconnects = now, 0
        if (
            (isinstance(failure, ConnectError) and failure.code not in retries.codes)
            or reconnects >= retries.count
            or now - failing_since > retries.outage_s
            or (reconnects > 0 and given_up.wait(retries.pause_s))
            or given_up.is_set()
        ):
            raise failure
        if stream is not None:
            stream.disconnect()
        remaining = deadline - now
        if remaining <= 0:
            raise TimeoutException("the command deadline expired while reconnecting")
        logger.warning("the E2B command connection dropped; reconnecting to process %s: %s", process_id, failure)
        stream, connected_at = None, None
        reconnects += 1


def recorded_command(command: str, record: str) -> str:
    """The shell command that runs ``command`` in a session of its own and records it in files that start with
    ``record``.

    ``.pid`` holds the session's process group while the command runs. At its end, ``.out`` and ``.err`` hold the last
    ``MAX_OUTPUT_BYTES`` of its output streams, and then ``.status`` its exit status, which is also the shell's.
    """
    session = shlex.quote(f"echo $$ >{record}.pid; exec /bin/sh -c {shlex.quote(command)}")
    return (
        f"setsid /bin/sh -c {session} >{record}.log.out 2>{record}.log.err </dev/null; status=$?; "
        f"for stream in out err; do tail -c {MAX_OUTPUT_BYTES} {record}.log.$stream >{record}.$stream; done; "
        f"rm -f {record}.log.out {record}.log.err {record}.pid; echo $status >{record}.status; exit $status"
    )


class RecordedCommand:
    """One command that runs to its end as root in the sandbox of ``session``, also for hours.

    Values: ``record`` is the sandbox path with which the command's files start (:func:`recorded_command`).
    ``deadline`` is the monotonic time after which the command is killed. ``status`` gets the exit status, or the
    ``ProgramLaunchError`` or ``ProgramTimeoutError`` that hides it. ``given_up`` is set when nothing waits for it.
    Purpose: ``E2BSession.execute`` makes one for each command.
    """

    def __init__(self, session: E2BSession, command: str, timeout: float) -> None:
        self.session = session
        self.command = command
        self.timeout = timeout
        self.record = f"/root/reef-command-{secrets.token_hex(8)}"
        self.deadline = time.monotonic() + timeout
        self.status: Future[int] = Future()
        self.given_up = threading.Event()

    def run(self, env: Mapping[str, str], stopped: threading.Event) -> ProcessOutcome:
        if stopped.is_set():
            raise ProgramLaunchError("the command was stopped before its start")
        process: CommandHandle | None = None
        try:
            process = self.session.sandbox.commands.run(
                recorded_command(self.command, self.record),
                envs=dict(env),
                user="root",
                timeout=self.timeout,
                background=True,
            )
            # The stream blocks until its next event, so another thread waits on it: this one sees the stop in time.
            threading.Thread(
                target=copy_context().run, args=(self.follow, process), name="reef-e2b-command", daemon=True
            ).start()
            exit_code = self.wait(stopped)
        except BaseException as exc:
            self.given_up.set()
            self.session.kill_command(None if process is None else process.pid, self.record)
            if isinstance(exc, Exception) and not isinstance(exc, (ProgramLaunchError, ProgramTimeoutError)):
                raise ProgramLaunchError(f"the E2B sandbox could not run the command: {exc}") from exc
            raise
        try:
            stdout, stderr = (
                self.session.read_start(f"{self.record}.{stream}", MAX_OUTPUT_BYTES).decode("utf-8", "replace")
                for stream in ("out", "err")
            )
        except Exception as exc:
            raise ProgramLaunchError(f"could not read the command's output in the E2B sandbox: {exc}") from exc
        return ProcessOutcome(exit_code, stdout, stderr)

    def wait(self, stopped: threading.Event) -> int:
        """The exit status, unless ``stopped`` is set or the deadline passes first."""
        while True:
            wait([self.status], timeout=min(STOP_POLL_S, max(self.deadline - time.monotonic(), 0.0)))
            if self.status.done():
                return self.status.result()
            if stopped.is_set():
                raise ProgramLaunchError("the command was stopped")
            if time.monotonic() >= self.deadline:
                raise ProgramTimeoutError(f"the command ran past its {self.timeout:g} s limit in the E2B sandbox")

    def follow(self, process: CommandHandle) -> None:
        """Give ``status`` its value once the command of ``process`` ends or is lost."""
        try:
            self.status.set_result(self.exit_status(process))
        except (ProgramLaunchError, ProgramTimeoutError) as exc:
            self.status.set_exception(exc)

    def exit_status(self, process: CommandHandle) -> int:
        try:
            try:
                result = wait_process(self.session.sandbox, process, self.deadline, RECORDED_RETRIES, self.given_up)
                return int(result.exit_code)
            except CommandExitException as exc:
                return int(exc.exit_code)
            except NotFoundException:
                # The command ended while no stream was open. It wrote its status last.
                return int(self.session.read_start(f"{self.record}.status", 16))
        except Exception as exc:
            if time.monotonic() >= self.deadline:
                raise ProgramTimeoutError(
                    f"the command ran past its {self.timeout:g} s limit in the E2B sandbox"
                ) from exc
            raise ProgramLaunchError(f"the E2B sandbox lost the command: {exc}") from exc

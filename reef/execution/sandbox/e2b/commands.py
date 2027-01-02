"""Wait for a command of an E2B sandbox, also over drops of its output stream.

The stream of a command can end while the command still runs. :func:`wait_process` then opens a new stream to the same
process, as another start could repeat the command's side effects. A stream gives only the output from its start on, so
:func:`run_recorded` keeps the command's output and exit status in files of the sandbox: a drop loses neither.

This module needs the E2B SDK; :mod:`reef.execution.sandbox.e2b.executor` loads it when a command starts.
"""

from __future__ import annotations

import logging
import math
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass

from e2b import (
    CommandExitException,
    CommandHandle,
    CommandResult,
    NotFoundException,
    Sandbox,
    SandboxNotRunningException,
    TimeoutException,
)

from reef.execution.sandbox.e2b.command_io import RecordedCommandIO
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError

logger = logging.getLogger(__package__)

#: How long a new stream must last, in seconds, for Reef to forget the drops before it.
STEADY_STREAM_S = 10.0


@dataclass(frozen=True)
class StreamRetries:
    """When Reef opens a new stream to a command whose stream failed.

    Values: ``drops`` holds the error classes of a failed stream. ``ends`` holds the subclasses of ``drops`` that no new
    stream can help, such as the exit of the command. Reef opens new streams for at most ``outage_s`` seconds; a stream
    that lasts ``STEADY_STREAM_S`` starts them again. ``pause_s`` is the wait before each new stream but the first.
    Purpose: :func:`run_recorded` gives :data:`RECORDED_RETRIES` to :func:`wait_process`.
    """

    drops: tuple[type[Exception], ...]
    ends: tuple[type[Exception], ...] = ()
    outage_s: float = math.inf
    pause_s: float = 0.0


#: Only the end of the command, the loss of the sandbox or a long outage ends the wait.
RECORDED_RETRIES = StreamRetries(
    drops=(Exception,),
    ends=(CommandExitException, NotFoundException, SandboxNotRunningException),
    outage_s=120.0,
    pause_s=2.0,
)


def wait_process(sandbox: Sandbox, process: CommandHandle, deadline: float, retries: StreamRetries) -> CommandResult:
    """Wait for the command of ``process``, also over a drop of its stream, until the monotonic ``deadline``.

    Raise the last error of a stream when ``retries`` allows no new one, and ``TimeoutException`` after the deadline.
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
        if now - failing_since > retries.outage_s:
            raise failure
        if reconnects > 0:
            time.sleep(retries.pause_s)
            now = time.monotonic()
        if stream is not None:
            stream.disconnect()
        remaining = deadline - now
        if remaining <= 0:
            raise TimeoutException("the command deadline expired while reconnecting")
        logger.warning("the E2B command connection dropped; reconnecting to process %s: %s", process_id, failure)
        stream, connected_at = None, None
        reconnects += 1


def recorded_command(record: str, max_output: int) -> str:
    """The shell command that runs the script ``.sh`` in a session of its own and records it. The names of its files
    start with ``record``.

    ``.pid`` holds the session's process group while the command runs. At its end, ``.out`` and ``.err`` hold the last
    ``max_output`` bytes of its output streams, or a full disk leaves the file out, and then ``.status`` its exit status, which is also the shell's.
    """
    return (
        f"setsid /bin/sh -c 'echo $$ >{record}.pid; exec /bin/sh {record}.sh' >{record}.log.out 2>{record}.log.err </dev/null; status=$?; "
        f"for stream in out err; do tail -c {max_output} {record}.log.$stream >{record}.$stream"
        f" || rm -f {record}.$stream; done; "
        f"rm -f {record}.sh {record}.log.out {record}.log.err {record}.pid; echo $status >{record}.status; exit $status"
    )


def with_piped_output(command: str, record: str) -> str:
    """The script of ``record`` that runs ``command`` and gives it pipes for its output streams, as a terminal does.

    A program that opens ``/dev/stderr`` again would empty a file that stands there. The copies end once no process
    holds the pipes any more, so each process that ``command`` starts must end with it, as in a PID namespace.
    A copy that fails removes its log, so that the record lacks this stream and nobody takes it for a short one.
    """
    pipes = {stream: f"{record}.pipe.{stream}" for stream in ("out", "err")}
    copies = (
        f"{{ cat {pipe} || rm -f {record}.log.{stream}; }}{' >&2' if stream == 'err' else ''} & "
        for stream, pipe in pipes.items()
    )
    return (
        f"mkfifo {pipes['out']} {pipes['err']} || {{ rm -f {record}.log.*; exit 125; }}; "
        f"{''.join(copies)}( {command}\n) >{pipes['out']} 2>{pipes['err']}; status=$?; wait; exit $status"
    )


def read_record(records: RecordedCommandIO, path: str, max_bytes: int) -> bytes:
    """The start of a file of a record, also over a drop of the connection for at most ``RECORDED_RETRIES.outage_s``.

    Raise the last error after that, and the error of a file or a sandbox that is not there at once.
    """
    retries = RECORDED_RETRIES
    failing_since: float | None = None
    while True:
        try:
            return records.read_start(path, max_bytes)
        except retries.ends:
            raise
        except retries.drops as exc:
            now = time.monotonic()
            failing_since = now if failing_since is None else failing_since
            if now - failing_since > retries.outage_s:
                raise
            logger.warning("could not read %s in the E2B sandbox; trying again: %s", path, exc)
        time.sleep(retries.pause_s)


def run_recorded(
    sandbox: Sandbox,
    records: RecordedCommandIO,
    command: str,
    env: Mapping[str, str],
    timeout: float,
    *,
    user: str | None = "root",
    cwd: str | None = None,
    directory: str = "/root",
    max_output: int,
    piped: bool = False,
) -> ProcessOutcome:
    """Run ``command`` to its end in the sandbox, also for hours (``E2BSession.execute`` and ``launch``).

    ``user`` runs it, or the sandbox's own user for None, and can write the absolute ``directory`` of the record. The
    outcome holds the last ``max_output`` bytes of each output stream. ``piped`` gives it :func:`with_piped_output`.

    The stream and the record give the exit status; the output comes from the record. A status that comes only after
    ``timeout`` seconds does not count: nothing says that the command ended in time.
    """
    record = f"{directory}/reef-command-{secrets.token_hex(8)}"
    process: CommandHandle | None = None
    deadline = math.inf
    script = with_piped_output(command, record) if piped else command
    try:
        # Linux takes at most 128 KiB in one argument, and each shell that reads a command makes its quotes longer.
        records.write_file(f"{record}.sh", script.encode("utf-8", "surrogateescape"), as_root=user == "root")
        deadline = time.monotonic() + timeout
        process = sandbox.commands.run(
            recorded_command(record, max_output),
            envs=dict(env),
            user=user,
            cwd=cwd,
            timeout=timeout,
            background=True,
        )
        try:
            exit_code = int(wait_process(sandbox, process, deadline, RECORDED_RETRIES).exit_code)
        except CommandExitException as exc:
            exit_code = int(exc.exit_code)
        except NotFoundException:
            # The command ended while no stream was open. It wrote its status last.
            exit_code = int(read_record(records, f"{record}.status", 16))
        if time.monotonic() >= deadline:
            raise TimeoutException("the exit status came after the deadline")
    except Exception as exc:
        late = time.monotonic() >= deadline
        records.kill_command(None if process is None else process.pid, record)
        # A start that took the whole time says nothing about the command.
        if late and process is not None:
            raise ProgramTimeoutError(f"the command ran past its {timeout:g} s limit in the E2B sandbox") from exc
        failure = "could not run the command" if process is None else "lost the command"
        raise ProgramLaunchError(f"the E2B sandbox {failure}: {exc}") from exc
    except BaseException:
        records.kill_command(None if process is None else process.pid, record)
        raise
    try:
        stdout, stderr = (
            read_record(records, f"{record}.{stream}", max_output).decode("utf-8", "replace")
            for stream in ("out", "err")
        )
    except Exception as exc:
        raise ProgramLaunchError(f"could not read the command's output in the E2B sandbox: {exc}") from exc
    finally:
        records.remove_record(record)
    return ProcessOutcome(exit_code, stdout, stderr)

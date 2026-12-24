"""The log of the attempt of a work item that a worker runs (RFC #1267).

While a worker runs an attempt in ``capture_log``, the context variable ``CURRENT_LOG`` names the attempt's log, and a
handler on the root logger keeps each record logged in that context as a ``WorkLogLine``. The context goes with the
work that the attempt starts: ``asyncio.to_thread`` copies it, and ``BackgroundJobWorker`` runs each job in a copy of
the context of its submit call. So the lines of a stage's background jobs go to the attempt that submitted them, also
after the attempt ended.

One flusher thread writes the kept lines of every log to its queue (``WorkLogs.append``) every
``FLUSH_SECONDS``, and an attempt writes its own lines once more when it ends. So a reader sees the lines of a
running attempt, and no write runs inside a transaction of the thread that logged. One attempt keeps at most
``MAX_LOG_LINES`` lines; the line after the last one says that the log was cut.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from reef.core.work.queue import MAX_LOG_LINES, MAX_LOG_MESSAGE, WorkItem, WorkLogLine
from reef.storage.coordination.work_queue import WorkConflictError, WorkQueue

logger = logging.getLogger(__name__)

#: The seconds between two writes of the kept lines.
FLUSH_SECONDS = 2.0
#: The maximum number of retries after a transient failure to write a batch of log lines.
MAX_FLUSH_RETRIES = 5
#: The initial backoff delay in seconds after the first transient failure.
FLUSH_RETRY_BASE_SECONDS = 2.0
#: The maximum backoff delay in seconds between transient retry attempts.
FLUSH_RETRY_MAX_SECONDS = 60.0


def cut_marker_line(created: float) -> WorkLogLine:
    """Return the truncation warning line stored at slot ``MAX_LOG_LINES``."""
    message = f"the log was cut after {MAX_LOG_LINES} lines"
    return WorkLogLine(MAX_LOG_LINES, created, "WARNING", __name__, message[:MAX_LOG_MESSAGE])


def rebase_log_lines(lines: list[WorkLogLine], start: int) -> tuple[list[WorkLogLine], int]:
    """Renumber ``lines`` contiguously from ``start``, reserving slot ``MAX_LOG_LINES`` for the cut marker.

    Any trailing cut marker is stripped before renumbering. When the remaining lines do not all fit below
    ``MAX_LOG_LINES``, the final slot receives a cut marker and the returned next line number is
    ``MAX_LOG_LINES + 1``.
    """
    ordinary = lines[:-1] if lines and lines[-1].number == MAX_LOG_LINES else lines
    if start > MAX_LOG_LINES:
        return [], MAX_LOG_LINES + 1
    if not ordinary:
        return [], start
    room = MAX_LOG_LINES - start
    rebased = [replace(line, number=start + index) for index, line in enumerate(ordinary[:room])]
    if len(ordinary) > room:
        rebased.append(cut_marker_line(ordinary[room].at))
        return rebased, MAX_LOG_LINES + 1
    return rebased, start + len(rebased)


class AttemptLog:
    """The log lines of one attempt of one work item, until the queue keeps or drops them.

    Values: ``queue`` keeps the lines of attempt ``item.attempt_count`` of ``item``; ``pending`` holds the lines that
    it does not keep yet, in number order; ``count`` is the next line number to assign, at most ``MAX_LOG_LINES + 1``
    (where ``MAX_LOG_LINES`` is the cut line); ``retry_count`` is the number of consecutive transient flush failures
    for the current batch (0 to ``MAX_FLUSH_RETRIES``); ``next_flush_at`` is the monotonic time in seconds before
    which non-forced ``flush`` waits, or ``None`` when ready; ``needs_resync`` is True after a batch drop so the next
    flush reconciles ``stored_next_number`` before reusing line numbers; ``flush_lock`` serializes uploads and
    retry-state updates per attempt (lock order: ``flush_lock`` -> ``lock`` -> ``FLUSHER.lock``).

    Purpose: ``capture_log`` makes one for each attempt; ``WorkLogHandler`` adds lines, and the flusher and the end
    of the attempt write them while preserving contiguous line numbering on recovery.
    """

    def __init__(self, queue: WorkQueue, item: WorkItem) -> None:
        self.queue = queue
        self.item = item
        self.pending: list[WorkLogLine] = []
        self.count = 0
        self.retry_count = 0
        self.next_flush_at: float | None = None
        self.needs_resync = False
        self.lock = threading.Lock()
        self.flush_lock = threading.Lock()

    def stored_next_number(self) -> int:
        """Return the next contiguous line number after the last stored line of this attempt (0 when empty)."""
        after = -1
        while True:
            page = self.queue.logs.read(
                self.item.queue, self.item.id, self.item.attempt_count, after=after, limit=1000
            )
            if not page:
                return after + 1
            after = page[-1].number

    def rebase_pending_locked(self, start: int) -> None:
        """Renumber ``self.pending`` contiguously from ``start``, reserving slot ``MAX_LOG_LINES`` for the cut
        marker, while holding ``lock``."""
        self.pending, self.count = rebase_log_lines(self.pending, start)

    def add(self, record: logging.LogRecord) -> None:
        """Keep ``record`` as the next line, or as the line that says that the log was cut, and hand the log to the
        flusher."""
        with self.lock:
            if self.count > MAX_LOG_LINES:
                return
            if self.count == MAX_LOG_LINES:
                line = cut_marker_line(record.created)
            else:
                line = WorkLogLine(
                    self.count,
                    record.created,
                    record.levelname,
                    record.name,
                    record_text(record)[:MAX_LOG_MESSAGE],
                )
            self.pending.append(line)
            self.count += 1
        FLUSHER.hold(self)

    def flush(self, *, force: bool = False) -> None:
        """Write the pending lines to the queue.

        Uploads are serialized per attempt by ``flush_lock``. When ``force`` is True (such as at attempt end), backoff
        delay is bypassed. After a dropped batch (``needs_resync``), reconciles ``stored_next_number`` before sending
        so direct SQL storage never silently discards new lines behind an already-committed row. On
        ``WorkConflictError``, resyncs the next stored line number once and rebases the batch if it drifted; unresolved
        conflicts and errors in ``queue.unavailable_errors`` retry with exponential backoff up to ``MAX_FLUSH_RETRIES``
        times before dropping and rewinding line numbers for continuity. Other errors drop the batch after logging once
        and rewind line numbers for continuity.
        """
        with self.flush_lock:
            with self.lock:
                if not force and self.next_flush_at is not None and time.monotonic() < self.next_flush_at:
                    if self.pending:
                        FLUSHER.hold(self)
                    return
                lines, self.pending = self.pending, []
                if not lines:
                    self.retry_count = 0
                    self.next_flush_at = None
                    FLUSHER.discard(self)
                    return
                needs_resync = self.needs_resync
            transient_error: Exception | None = None
            permanent_error: Exception | None = None
            if needs_resync:
                try:
                    actual_next = self.stored_next_number()
                except self.queue.unavailable_errors as read_error:
                    transient_error = read_error
                except Exception as read_error:
                    permanent_error = read_error
                else:
                    if actual_next > MAX_LOG_LINES:
                        with self.lock:
                            self.needs_resync = False
                            self.pending = []
                            self.count = MAX_LOG_LINES + 1
                            self.retry_count = 0
                            self.next_flush_at = None
                            FLUSHER.discard(self)
                        logger.warning(
                            "dropped %d log lines of %s because the stored log is already full",
                            len(lines),
                            self.item.id,
                        )
                        return
                    with self.lock:
                        self.needs_resync = False
                        if actual_next != lines[0].number:
                            rebased, next_number = rebase_log_lines(lines, actual_next)
                            self.rebase_pending_locked(next_number)
                            lines = rebased
                            if not lines:
                                self.retry_count = 0
                                self.next_flush_at = None
                                if not self.pending:
                                    FLUSHER.discard(self)
                                return
            if transient_error is None and permanent_error is None:
                try:
                    self.queue.logs.append(
                        self.item.queue,
                        self.item.id,
                        self.item.attempt_count,
                        lines,
                        created_sequence=self.item.created_sequence,
                    )
                except WorkConflictError as conflict:
                    try:
                        actual_next = self.stored_next_number()
                    except self.queue.unavailable_errors as read_error:
                        transient_error = read_error
                    except Exception as read_error:
                        permanent_error = read_error
                    else:
                        if actual_next > MAX_LOG_LINES:
                            with self.lock:
                                self.needs_resync = False
                                self.pending = []
                                self.count = MAX_LOG_LINES + 1
                                self.retry_count = 0
                                self.next_flush_at = None
                                FLUSHER.discard(self)
                            logger.warning(
                                "dropped %d log lines of %s because the stored log is already full",
                                len(lines),
                                self.item.id,
                            )
                            return
                        if actual_next == lines[0].number:
                            transient_error = conflict
                        else:
                            rebased, next_number = rebase_log_lines(lines, actual_next)
                            with self.lock:
                                self.rebase_pending_locked(next_number)
                                if not rebased:
                                    self.retry_count = 0
                                    self.next_flush_at = None
                                    if not self.pending:
                                        FLUSHER.discard(self)
                            if not rebased:
                                return
                            lines = rebased
                            try:
                                self.queue.logs.append(
                                    self.item.queue,
                                    self.item.id,
                                    self.item.attempt_count,
                                    lines,
                                    created_sequence=self.item.created_sequence,
                                )
                            except WorkConflictError as retry_error:
                                transient_error = retry_error
                            except self.queue.unavailable_errors as retry_error:
                                transient_error = retry_error
                            except Exception as retry_error:
                                permanent_error = retry_error
                except self.queue.unavailable_errors as error:
                    transient_error = error
                except Exception as error:
                    permanent_error = error

            if transient_error is not None:
                with self.lock:
                    if self.retry_count >= MAX_FLUSH_RETRIES:
                        retries = self.retry_count
                        self.retry_count = 0
                        self.next_flush_at = None
                        self.needs_resync = True
                        retry_delay_seconds: float | None = None
                        self.rebase_pending_locked(lines[0].number)
                        if self.pending:
                            FLUSHER.hold(self)
                        else:
                            FLUSHER.discard(self)
                    else:
                        self.retry_count += 1
                        retries = self.retry_count
                        retry_delay_seconds = min(
                            FLUSH_RETRY_MAX_SECONDS,
                            FLUSH_RETRY_BASE_SECONDS * (2 ** (retries - 1)),
                        )
                        self.next_flush_at = time.monotonic() + retry_delay_seconds
                        self.pending = lines + self.pending
                        FLUSHER.hold(self)
                if retry_delay_seconds is None:
                    logger.error(
                        "dropped %d log lines of %s after %d retries (%s): %s",
                        len(lines),
                        self.item.id,
                        retries,
                        type(transient_error).__name__,
                        transient_error,
                    )
                else:
                    logger.warning(
                        "could not keep %d log lines of %s; retrying in %.1fs (%d/%d) (%s): %s",
                        len(lines),
                        self.item.id,
                        retry_delay_seconds,
                        retries,
                        MAX_FLUSH_RETRIES,
                        type(transient_error).__name__,
                        transient_error,
                    )
            elif permanent_error is not None:
                with self.lock:
                    self.retry_count = 0
                    self.next_flush_at = None
                    self.needs_resync = True
                    self.rebase_pending_locked(lines[0].number)
                    if self.pending:
                        FLUSHER.hold(self)
                    else:
                        FLUSHER.discard(self)
                logger.warning(
                    "dropped %d log lines of %s after permanent error (%s): %s",
                    len(lines),
                    self.item.id,
                    type(permanent_error).__name__,
                    permanent_error,
                )
            else:
                with self.lock:
                    self.retry_count = 0
                    self.next_flush_at = None
                    if self.pending:
                        FLUSHER.hold(self)
                    else:
                        FLUSHER.discard(self)


class Flusher:
    """Writes the pending lines of the logs that it holds every ``FLUSH_SECONDS``, on one daemon thread.

    Values: ``held`` is the set of logs with lines that a flush has not written; a log leaves it at its next flush.

    Purpose: ``AttemptLog.add`` hands it each log that gets a line. It holds the log until then, so a line of a
    background job that ends after its attempt is written too.
    """

    def __init__(self) -> None:
        self.held: set[AttemptLog] = set()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def hold(self, log: AttemptLog) -> None:
        with self.lock:
            self.held.add(log)
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, name="reef-work-logs", daemon=True)
                self.thread.start()

    def discard(self, log: AttemptLog) -> None:
        """Remove ``log`` from ``held`` if present."""
        with self.lock:
            self.held.discard(log)

    def flush(self) -> None:
        """Write the pending lines of every held log."""
        with self.lock:
            logs, self.held = self.held, set()
        for log in logs:
            log.flush()

    def run(self) -> None:
        while True:
            time.sleep(FLUSH_SECONDS)
            self.flush()


FLUSHER = Flusher()


def record_text(record: logging.LogRecord) -> str:
    """The message of ``record``, with its traceback when it has one."""
    text = record.getMessage()
    if record.exc_info:
        text = f"{text}\n{logging.Formatter().formatException(record.exc_info)}"
    return text


#: The log of the attempt whose work runs in this context, or None.
CURRENT_LOG: ContextVar[AttemptLog | None] = ContextVar("reef_work_log", default=None)


class WorkLogHandler(logging.Handler):
    """Gives each record to the log of the attempt whose work logged it (``CURRENT_LOG``)."""

    def emit(self, record: logging.LogRecord) -> None:
        log = CURRENT_LOG.get()
        if log is not None:
            log.add(record)


HANDLER = WorkLogHandler()
INSTALL_LOCK = threading.Lock()


def install_handler() -> None:
    """Add ``HANDLER`` to the root logger once."""
    with INSTALL_LOCK:
        root = logging.getLogger()
        if HANDLER not in root.handlers:
            root.addHandler(HANDLER)


@contextmanager
def capture_log(queue: WorkQueue, item: WorkItem) -> Iterator[None]:
    """Keep the lines that the block's work logs as the log of the attempt of ``item`` that runs now."""
    install_handler()
    log = AttemptLog(queue, item)
    token = CURRENT_LOG.set(log)
    try:
        yield
    finally:
        CURRENT_LOG.reset(token)
        log.flush(force=True)


__all__ = [
    "CURRENT_LOG",
    "FLUSHER",
    "FLUSH_RETRY_BASE_SECONDS",
    "FLUSH_RETRY_MAX_SECONDS",
    "FLUSH_SECONDS",
    "MAX_FLUSH_RETRIES",
    "AttemptLog",
    "Flusher",
    "WorkLogHandler",
    "capture_log",
    "install_handler",
]

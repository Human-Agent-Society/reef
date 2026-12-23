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

from reef.core.work.queue import MAX_LOG_LINES, MAX_LOG_MESSAGE, WorkItem, WorkLogLine
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)

#: The seconds between two writes of the kept lines.
FLUSH_SECONDS = 2.0
#: The maximum number of retries after a transient failure to write a batch of log lines.
MAX_FLUSH_RETRIES = 5
#: The initial backoff delay in seconds after the first transient failure.
FLUSH_RETRY_BASE_SECONDS = 2.0
#: The maximum backoff delay in seconds between transient retry attempts.
FLUSH_RETRY_MAX_SECONDS = 60.0


class AttemptLog:
    """The log lines of one attempt of one work item, until the queue keeps or drops them.

    Values: ``queue`` keeps the lines of attempt ``item.attempt_count`` of ``item``; ``pending`` holds the lines that
    it does not keep yet, in number order; ``count`` is the number of lines so far, at most ``MAX_LOG_LINES``, plus
    one for the line that says that the log was cut; ``retry_count`` is the number of consecutive transient flush
    failures for the current batch (0 to ``MAX_FLUSH_RETRIES``); ``next_flush_at`` is the monotonic time in seconds
    before which ``flush`` waits, or ``None`` when ready.

    Purpose: ``capture_log`` makes one for each attempt; ``WorkLogHandler`` adds lines, and the flusher and the end
    of the attempt write them.
    """

    def __init__(self, queue: WorkQueue, item: WorkItem) -> None:
        self.queue = queue
        self.item = item
        self.pending: list[WorkLogLine] = []
        self.count = 0
        self.retry_count = 0
        self.next_flush_at: float | None = None
        self.lock = threading.Lock()

    def add(self, record: logging.LogRecord) -> None:
        """Keep ``record`` as the next line, or as the line that says that the log was cut, and hand the log to the
        flusher."""
        with self.lock:
            if self.count > MAX_LOG_LINES:
                return
            if self.count == MAX_LOG_LINES:
                level, name, message = "WARNING", __name__, f"the log was cut after {MAX_LOG_LINES} lines"
            else:
                level, name, message = record.levelname, record.name, record_text(record)
            self.pending.append(WorkLogLine(self.count, record.created, level, name, message[:MAX_LOG_MESSAGE]))
            self.count += 1
        FLUSHER.hold(self)

    def flush(self) -> None:
        """Write the pending lines to the queue.

        Permanent failures drop the batch after logging once. Transient errors in ``queue.unavailable_errors`` retry
        with exponential backoff up to ``MAX_FLUSH_RETRIES`` times, then drop the batch and log an error.
        """
        with self.lock:
            if self.next_flush_at is not None and time.monotonic() < self.next_flush_at:
                if self.pending:
                    FLUSHER.hold(self)
                return
            lines, self.pending = self.pending, []
            if not lines:
                self.retry_count = 0
                self.next_flush_at = None
                FLUSHER.discard(self)
                return
        try:
            self.queue.logs.append(
                self.item.queue,
                self.item.id,
                self.item.attempt_count,
                lines,
                created_sequence=self.item.created_sequence,
            )
        except self.queue.unavailable_errors as error:
            with self.lock:
                if self.retry_count >= MAX_FLUSH_RETRIES:
                    retries = self.retry_count
                    self.retry_count = 0
                    self.next_flush_at = None
                    retry_delay_seconds: float | None = None
                    if not self.pending:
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
                    type(error).__name__,
                    error,
                )
            else:
                logger.warning(
                    "could not keep %d log lines of %s; retrying in %.1fs (%d/%d) (%s): %s",
                    len(lines),
                    self.item.id,
                    retry_delay_seconds,
                    retries,
                    MAX_FLUSH_RETRIES,
                    type(error).__name__,
                    error,
                )
        except Exception as error:
            with self.lock:
                self.retry_count = 0
                self.next_flush_at = None
                if not self.pending:
                    FLUSHER.discard(self)
            logger.warning(
                "dropped %d log lines of %s after permanent error (%s): %s",
                len(lines),
                self.item.id,
                type(error).__name__,
                error,
            )
        else:
            with self.lock:
                self.retry_count = 0
                self.next_flush_at = None
                if not self.pending:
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
        log.flush()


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

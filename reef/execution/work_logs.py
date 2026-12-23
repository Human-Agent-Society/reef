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
#: Maximum consecutive transient failures before dropping a batch of attempt log lines.
MAX_FLUSH_RETRIES = 5
#: Initial backoff in seconds after the first transient flush failure.
INITIAL_RETRY_BACKOFF_SECONDS = 2.0
#: Maximum backoff in seconds between transient flush retries.
MAX_RETRY_BACKOFF_SECONDS = 32.0


class AttemptLog:
    """The log lines of one attempt of one work item, until the queue keeps them.

    Values: ``queue`` keeps the lines of attempt ``item.attempt_count`` of ``item``; ``pending`` holds the lines that
    it does not keep yet, in number order; ``count`` is the number of lines so far, at most ``MAX_LOG_LINES``, plus
    one for the line that says that the log was cut. ``failed_attempts`` counts consecutive transient failures and
    ``next_retry_at`` is the monotonic timestamp before which background flushes wait to retry.

    Purpose: ``capture_log`` makes one for each attempt; ``WorkLogHandler`` adds lines, and the flusher and the end
    of the attempt write them.
    """

    def __init__(self, queue: WorkQueue, item: WorkItem) -> None:
        self.queue = queue
        self.item = item
        self.pending: list[WorkLogLine] = []
        self.count = 0
        self.failed_attempts = 0
        self.next_retry_at = 0.0
        self.lock = threading.Lock()

    def ready_at(self, now: float) -> bool:
        """Whether this log may be flushed at monotonic time ``now``."""
        with self.lock:
            return now >= self.next_retry_at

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

    def flush(self, *, force: bool = False, now: float | None = None) -> None:
        """Write pending lines; retry transient errors with bounded backoff and drop permanent failures."""
        moment = time.monotonic() if now is None else now
        with self.lock:
            if not self.pending:
                return
            if not force and moment < self.next_retry_at:
                deferred = True
                lines: list[WorkLogLine] = []
            else:
                deferred = False
                lines, self.pending = self.pending, []
        if deferred:
            FLUSHER.hold(self)
            return
        try:
            self.queue.logs.append(
                self.item.queue,
                self.item.id,
                self.item.attempt_count,
                lines,
                created_sequence=self.item.created_sequence,
            )
        except self.queue.unavailable_errors as exc:
            with self.lock:
                self.failed_attempts += 1
                attempts = self.failed_attempts
                if attempts <= MAX_FLUSH_RETRIES:
                    delay = min(INITIAL_RETRY_BACKOFF_SECONDS * (2.0 ** (attempts - 1)), MAX_RETRY_BACKOFF_SECONDS)
                    self.next_retry_at = moment + delay
                    self.pending = lines + self.pending
                    retrying = True
                else:
                    self.failed_attempts = 0
                    self.next_retry_at = 0.0
                    retrying = False
            if retrying:
                logger.warning(
                    "could not keep %d log lines of %s (attempt %d/%d); retrying in %.1fs: %s",
                    len(lines),
                    self.item.id,
                    attempts,
                    MAX_FLUSH_RETRIES,
                    delay,
                    exc,
                )
                FLUSHER.hold(self)
            else:
                logger.error(
                    "dropping %d pending log lines for %s after %d transient flush failures: %s",
                    len(lines),
                    self.item.id,
                    MAX_FLUSH_RETRIES,
                    exc,
                )
        except Exception as exc:
            with self.lock:
                self.failed_attempts = 0
                self.next_retry_at = 0.0
            logger.warning(
                "dropping %d log lines for %s after permanent flush failure: %s", len(lines), self.item.id, exc
            )
        else:
            with self.lock:
                self.failed_attempts = 0
                self.next_retry_at = 0.0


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

    def flush(self, *, now: float | None = None) -> None:
        """Write the pending lines of every held log that is ready for a flush or retry."""
        moment = time.monotonic() if now is None else now
        with self.lock:
            held = self.held
            due: list[AttemptLog] = []
            deferred: set[AttemptLog] = set()
            for log in held:
                if log.ready_at(moment):
                    due.append(log)
                else:
                    deferred.add(log)
            self.held = deferred
        for log in due:
            log.flush(now=moment)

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
    "FLUSH_SECONDS",
    "AttemptLog",
    "Flusher",
    "WorkLogHandler",
    "capture_log",
    "install_handler",
]

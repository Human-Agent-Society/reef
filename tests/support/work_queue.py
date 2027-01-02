"""Shared items and helpers for the ``test_work_queue*`` test modules."""

import logging
from dataclasses import dataclass

from hypothesis import strategies as st

from reef.core.work.queue import (
    NewWork,
)
from reef.execution.workers import (
    ItemDeferredError,
    QueueWorker,
)
from reef.storage.coordination.control_lease import ControlLease
from reef.storage.coordination.work_queue import (
    WorkQueue,
)
from reef.storage.sql.coordination.served_models import SQLServedModels


@dataclass
class Coordination:
    queue: WorkQueue
    served: SQLServedModels
    lease: ControlLease


def job(
    item_id: str, *, scenario: str = "s", kind: str = "training_job:tinker", serial_key: str | None = "s"
) -> NewWork:
    return NewWork("jobs", item_id, scenario, kind, {"backend": item_id}, serial_key=serial_key)


class FailingWorker(QueueWorker):
    """A worker whose every item ends with ``error``."""

    def __init__(self, queue: WorkQueue, error: Exception, worker_id: str = "w") -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id=worker_id)
        self.error = error

    def run_item(self, item, lease_lost):
        raise self.error


class CapacityWorker(QueueWorker):
    """A worker whose items with an ID in ``refused`` find no capacity, and whose other items finish."""

    def __init__(self, queue: WorkQueue, refused: frozenset[str], *, worker_id="w", poll_seconds=0.2) -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id=worker_id, poll_seconds=poll_seconds)
        self.refused = refused

    def run_item(self, item, lease_lost):
        if item.id in self.refused:
            raise ItemDeferredError("waiting for sandbox capacity")
        return {}


def warnings_of(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


# Include malformed UTF-8 decoded with surrogateescape, as well as ordinary Unicode and embedded NUL.
FAILURE_MESSAGES = st.text(
    st.one_of(st.characters(), st.sampled_from("\x00 \r\n\t"), st.integers(0xD800, 0xDFFF).map(chr)), max_size=64
)


def stored_message(message: str, default: str = "no message") -> str:
    """An independent character-by-character oracle for the error column."""

    def escaped(char: str) -> str:
        if char == "\x00":
            return r"\x00"
        if "\ud800" <= char <= "\udfff":
            return f"\\u{ord(char):04x}"
        return char

    return "".join(escaped(char) for char in message.strip()) or default

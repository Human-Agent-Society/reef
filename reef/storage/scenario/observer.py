"""Report storage events, accepted records and commits, to observers.

Both events happen at the storage boundary: a record row is inserted for the first time
(``ItemRecordStore``), or a commit row lands (``CommitHistoryScenarioStore``). The storage that opens a session gives
it the deployment's observers (``ItemScenarioStorage``), and a session takes more with ``ScenarioStore.observe``. So
an observer sees the events without any coordination code knowing that it exists. Each notification isolates the
observer's failures, so an exporter never becomes part of record acceptance or of the commit transaction.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from reef.core.closing import CloseErrors
from reef.protocol.records import AgentRecord
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.records import AppendResult

logger = logging.getLogger(__name__)


class CommitObserver:
    """Observe each landed commit and release any resources when storage closes.

    A storage session notifies observers in registration order after the write succeeds.
    Each observer handles its own work outside the transaction.
    """

    def record_committed(self, commit: CommitRecord) -> None:
        """A training step, activation or new training start committed."""

    def reconcile_commits(self, scenario: str) -> None:
        """Check durable work after recovery or an uncertain commit. No particular commit is implied."""

    def close(self) -> None:
        """Release resources associated with this observer."""


class RecordObserver(CommitObserver):
    """Observe first-time record inserts as well as landed commits."""

    def record_accepted(self, item: AgentRecord) -> None:
        """One record the store inserted for the first time."""


def notify_committed(observers: Sequence[CommitObserver], commit: CommitRecord) -> None:
    """Give ``commit``, which landed, to each of ``observers`` in order; log an observer's error and go on."""
    for observer in observers:
        try:
            observer.record_committed(commit)
        except Exception:
            logger.exception("record observer failed on commit %s of %s", commit.commit_number, commit.scenario)


def notify_recovery(observers: Sequence[CommitObserver], scenario: str) -> None:
    """Ask observers with durable work to reconcile one scenario, without reporting any commit twice."""
    for observer in observers:
        try:
            observer.reconcile_commits(scenario)
        except Exception:
            logger.exception("commit observer failed to reconcile %s", scenario)


def notify_accepted(observers: Sequence[RecordObserver], results: Sequence[AppendResult]) -> None:
    """Give each record of ``results`` that was inserted for the first time to each of ``observers``, observer by
    observer and in batch order; log an observer's error and go on. Another ``BaseException`` of an observer, such
    as ``KeyboardInterrupt``, does not keep a record from the observers either: the first one is raised after the
    last record, because the records of one write can be those of several callers."""
    interrupts: list[BaseException] = []
    for observer in observers:
        for appended in results:
            if not appended.inserted:
                continue
            attempt = CloseErrors()
            attempt.attempt(observer.record_accepted, appended.item)
            for error in attempt.errors:
                if isinstance(error, Exception):
                    logger.error(
                        "record observer failed on accepted record %s", appended.item.agent_record_id, exc_info=error
                    )
                else:
                    interrupts.append(error)
    if interrupts:
        raise interrupts[0]


def close_observers(observers: Sequence[CommitObserver]) -> None:
    """Close each of ``observers`` once, in order, even when an earlier close fails. Log each ``Exception`` of a close.
    After the last close, raise the first other ``BaseException`` of a close, such as ``KeyboardInterrupt``."""
    errors = CloseErrors()
    for observer in observers:
        errors.attempt(observer.close)
    interrupts = [error for error in errors.errors if not isinstance(error, Exception)]
    for error in errors.errors:
        if isinstance(error, Exception):
            logger.error("record observer failed to close", exc_info=error)
    if interrupts:
        raise interrupts[0]


__all__ = [
    "CommitObserver",
    "RecordObserver",
    "close_observers",
    "notify_accepted",
    "notify_committed",
    "notify_recovery",
]

"""Report storage events, accepted records and commits, to an observer.

Both events happen at the storage boundary: a record row is inserted for the
first time, or a commit row lands. Wrapping the storage with
:class:`ObservedScenarioStorage` reports them without any coordination code
knowing an observer exists. The wrappers delegate every other call
unchanged and isolate observer failures, so an exporter can never become
part of record acceptance or the commit transaction.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from reef.core.records_types import RecordLoss
from reef.core.trajectory.index import RecordLink
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.commits import CommitRecord, CommitSnapshots
from reef.storage.scenario.evaluations import EvaluationStore
from reef.storage.scenario.records import AppendResult, RecordStore, StoredRecord
from reef.storage.scenario.samples import SampleStore, TrainingState
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore

logger = logging.getLogger(__name__)


class CommitObserver:
    """Observe each landed commit and release any resources when storage closes.

    A storage session notifies observers in registration order after the write succeeds.
    Each observer handles its own work outside the transaction.
    """

    def record_committed(self, commit: CommitRecord) -> None:
        """A training step, activation or new training start committed."""

    def close(self) -> None:
        """Release resources associated with this observer."""


class RecordObserver(CommitObserver):
    """Observe first-time record inserts as well as landed commits."""

    def record_accepted(self, item: AgentRecord) -> None:
        """One record the store inserted for the first time."""


class ObservedRecordStore(RecordStore):
    """Report first-time inserts into the record store ``inner``.

    ``observers`` is an ordered tuple of zero or more record observers. For each entry, report
    newly inserted records in batch order. Repeated entries receive repeated notifications.
    If ``inner`` also observes records, its notifications run first. Observer errors are logged
    and do not prevent later notifications. Reads and close go directly to ``inner``.
    """

    def __init__(self, inner: RecordStore, *observers: RecordObserver) -> None:
        self.inner = inner
        self.observers = observers

    def append(self, item: AgentRecord) -> AgentRecord:
        return self.append_result(item).item

    def append_result(self, item: AgentRecord) -> AppendResult:
        appended = self.inner.append_result(item)
        self.notify_accepted((appended,))
        return appended

    def append_many(self, items: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        appended = self.inner.append_many(items)
        self.notify_accepted(appended)
        return appended

    def notify_accepted(self, results: Sequence[AppendResult]) -> None:
        for observer in self.observers:
            for appended in results:
                if not appended.inserted:
                    continue
                try:
                    observer.record_accepted(appended.item)
                except Exception:
                    logger.exception("record observer failed on accepted record %s", appended.item.agent_record_id)

    def existing_receipt(self, item: AgentRecord) -> AgentRecord | None:
        return self.inner.existing_receipt(item)

    def read(self, scenario: str, agent_record_id: str) -> AgentRecord | None:
        return self.inner.read(scenario, agent_record_id)

    def read_many(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        return self.inner.read_many(scenario, agent_record_ids)

    def replay(self, scenario: str, *, offset: int = 0, limit: int | None = None) -> tuple[AgentRecord, ...]:
        return self.inner.replay(scenario, offset=offset, limit=limit)

    def replay_page(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 256
    ) -> tuple[tuple[int, AgentRecord], ...]:
        return self.inner.replay_page(scenario, after_sequence=after_sequence, limit=limit)

    def count(self, scenario: str, *, request_type: RequestType | None = None, after_sequence: int = 0) -> int:
        return self.inner.count(scenario, request_type=request_type, after_sequence=after_sequence)

    def has_records(self, scenario: str, *, request_type: RequestType | None = None, after_sequence: int = 0) -> bool:
        return self.inner.has_records(scenario, request_type=request_type, after_sequence=after_sequence)

    def last_sequence(self, scenario: str) -> int:
        return self.inner.last_sequence(scenario)

    def read_for_audit(self, scenario: str, agent_record_id: str) -> StoredRecord | None:
        return self.inner.read_for_audit(scenario, agent_record_id)

    def audit_page(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 256, request_type: RequestType | None = None
    ) -> tuple[StoredRecord, ...]:
        return self.inner.audit_page(scenario, after_sequence=after_sequence, limit=limit, request_type=request_type)

    def trajectory(self, scenario: str, agent_record_id: str) -> tuple[str, ...]:
        return self.inner.trajectory(scenario, agent_record_id)

    def links(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, RecordLink]:
        return self.inner.links(scenario, agent_record_ids)

    def loss(self, scenario: str) -> RecordLoss:
        return self.inner.loss(scenario)

    def close(self) -> None:
        self.inner.close()


class ObservedScenarioStore(ScenarioStore):
    """Report successful commits and first-time record inserts for one scenario session.

    ``inner`` is the underlying session. Wrapping another observed session keeps its underlying
    session and prepends its observers to the supplied ones. The resulting ``observers`` tuple
    contains zero or more commit observers in notification order, including repeated entries.
    Each receives the stored commit after append succeeds. An observer failure is logged and
    the remaining entries still run. Only record observers receive insert notifications.
    Closing the session closes ``inner``. The storage owns the observers.
    """

    def __init__(self, inner: ScenarioStore, *observers: CommitObserver) -> None:
        # A session can add experiment reporting to the deployment's observers.
        if isinstance(inner, ObservedScenarioStore):
            observers = inner.observers + observers
            inner = inner.inner
        self.inner: ScenarioStore = inner
        self.observers: tuple[CommitObserver, ...] = observers
        traces = tuple(observer for observer in observers if isinstance(observer, RecordObserver))
        self.record_store = ObservedRecordStore(inner.records, *traces) if traces else inner.records

    @property
    def records(self) -> RecordStore:
        return self.record_store

    @property
    def durable(self) -> bool:
        return self.inner.durable

    @property
    def tasks(self) -> TaskStorage:
        return self.inner.tasks

    @property
    def training_state(self) -> TrainingState:
        return self.inner.training_state

    @property
    def evaluations(self) -> EvaluationStore:
        return self.inner.evaluations

    def use_snapshots(self, snapshots: CommitSnapshots) -> None:
        self.inner.use_snapshots(snapshots)

    def history(self) -> tuple[CommitRecord, ...]:
        return self.inner.history()

    def training_run_position(self) -> tuple[int, int]:
        return self.inner.training_run_position()

    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        recorded = self.inner.append_commit(expected_commit_number=expected_commit_number, commit=commit)
        for observer in self.observers:
            try:
                observer.record_committed(recorded)
            except Exception:
                logger.exception(
                    "record observer failed on commit %s of %s", recorded.commit_number, recorded.scenario
                )
        return recorded

    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        return self.inner.recover(checkpoint=checkpoint)

    def close(self) -> None:
        self.inner.close()


class ObservedScenarioStorage(ScenarioStorage):
    """Open sessions on ``inner``, the scenario storage this wrapper owns.

    ``observers`` is an ordered tuple of zero or more commit observers shared by all sessions.
    Each entry receives notifications in order. Closing the storage closes the inner storage first,
    then calls close once per entry, even if an earlier close failed. Repeated or shared observers
    must tolerate repeated notifications and close calls.
    """

    def __init__(self, inner: ScenarioStorage, *observers: CommitObserver) -> None:
        self.inner = inner
        self.observers = observers

    @property
    def durable(self) -> bool:
        return self.inner.durable

    def read_settings(self, scenario: str) -> ScenarioSettings:
        return self.inner.read_settings(scenario)

    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        self.inner.write_settings(scenario, settings)

    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        return self.inner.advance_owner_change(scenario, expected)

    def open(self, scenario: str) -> ScenarioStore:
        return ObservedScenarioStore(self.inner.open(scenario), *self.observers)

    def sample_store(self, scenario: str, session: ScenarioStore) -> SampleStore | None:
        return self.inner.sample_store(scenario, session)

    def archive(self, scenario: str) -> tuple[str, ...]:
        return self.inner.archive(scenario)

    def close(self) -> None:
        try:
            self.inner.close()
        finally:
            for observer in self.observers:
                try:
                    observer.close()
                except Exception:
                    logger.exception("record observer failed to close")


__all__ = [
    "CommitObserver",
    "ObservedRecordStore",
    "ObservedScenarioStorage",
    "ObservedScenarioStore",
    "RecordObserver",
]

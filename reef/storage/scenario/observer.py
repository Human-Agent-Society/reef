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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from reef.core.plugins import PluginConfigError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.trajectory.index import RecordLink
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskFileStore, TaskStorage
from reef.storage.scenario.commits import CommitRecord, CommitSnapshots
from reef.storage.scenario.evaluations import EvaluationStore
from reef.storage.scenario.records import AppendResult, RecordLoss, RecordStore, StoredRecord
from reef.storage.scenario.samples import SampleStore, TrainingState
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore

logger = logging.getLogger(__name__)


class RecordObserver:
    """Process-level observer of first-time record inserts and commits.

    Observation is a side effect. The wrappers below already isolate
    failures; implementations should still keep their own work off the
    caller's thread where it can block, such as network export.
    """

    def record_accepted(self, item: AgentRecord) -> None:
        """One record the store inserted for the first time (retries are not reported)."""

    def record_committed(self, commit: CommitRecord) -> None:
        """One commit (training, activation or new training start), with the record ids its job data consumed."""

    def close(self) -> None:
        pass


class ObservedRecordStore(RecordStore):
    """A record store that reports first-time inserts."""

    def __init__(self, inner: RecordStore, observer: RecordObserver) -> None:
        self._inner = inner
        self._observer = observer

    def append(self, item: AgentRecord) -> AgentRecord:
        return self.append_result(item).item

    def append_result(self, item: AgentRecord) -> AppendResult:
        appended = self._inner.append_result(item)
        self.notify_accepted((appended,))
        return appended

    def append_many(self, items: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        appended = self._inner.append_many(items)
        self.notify_accepted(appended)
        return appended

    def notify_accepted(self, results: Sequence[AppendResult]) -> None:
        for appended in results:
            if appended.inserted:
                try:
                    self._observer.record_accepted(appended.item)
                except Exception:
                    logger.exception("record observer failed on accepted record %s", appended.item.agent_record_id)

    def existing_receipt(self, item: AgentRecord) -> AgentRecord | None:
        return self._inner.existing_receipt(item)

    def read(self, scenario: str, agent_record_id: str) -> AgentRecord | None:
        return self._inner.read(scenario, agent_record_id)

    def read_many(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        return self._inner.read_many(scenario, agent_record_ids)

    def replay(self, scenario: str, *, offset: int = 0, limit: int | None = None) -> tuple[AgentRecord, ...]:
        return self._inner.replay(scenario, offset=offset, limit=limit)

    def replay_page(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 256
    ) -> tuple[tuple[int, AgentRecord], ...]:
        return self._inner.replay_page(scenario, after_sequence=after_sequence, limit=limit)

    def count(self, scenario: str, *, request_type: RequestType | None = None, after_sequence: int = 0) -> int:
        return self._inner.count(scenario, request_type=request_type, after_sequence=after_sequence)

    def last_sequence(self, scenario: str) -> int:
        return self._inner.last_sequence(scenario)

    def read_for_audit(self, scenario: str, agent_record_id: str) -> StoredRecord | None:
        return self._inner.read_for_audit(scenario, agent_record_id)

    def audit_page(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 256, request_type: RequestType | None = None
    ) -> tuple[StoredRecord, ...]:
        return self._inner.audit_page(scenario, after_sequence=after_sequence, limit=limit, request_type=request_type)

    def links(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, RecordLink]:
        return self._inner.links(scenario, agent_record_ids)

    def loss(self, scenario: str) -> RecordLoss:
        return self._inner.loss(scenario)

    def close(self) -> None:
        self._inner.close()


class ObservedScenarioStore(ScenarioStore):
    """A scenario session whose record inserts and landed commits are reported."""

    def __init__(self, inner: ScenarioStore, observer: RecordObserver) -> None:
        self._inner = inner
        self._observer = observer
        self._records = ObservedRecordStore(inner.records, observer)

    @property
    def records(self) -> RecordStore:
        return self._records

    @property
    def durable(self) -> bool:
        return self._inner.durable

    @property
    def tasks(self) -> TaskStorage:
        return self._inner.tasks

    @property
    def training_state(self) -> TrainingState:
        return self._inner.training_state

    @property
    def evaluations(self) -> EvaluationStore:
        return self._inner.evaluations

    def use_snapshots(self, snapshots: CommitSnapshots) -> None:
        self._inner.use_snapshots(snapshots)

    def history(self) -> tuple[CommitRecord, ...]:
        return self._inner.history()

    def training_run_position(self) -> tuple[int, int]:
        return self._inner.training_run_position()

    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        recorded = self._inner.append_commit(expected_commit_number=expected_commit_number, commit=commit)
        try:
            self._observer.record_committed(recorded)
        except Exception:
            logger.exception("record observer failed on commit %s of %s", recorded.commit_number, recorded.scenario)
        return recorded

    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        return self._inner.recover(checkpoint=checkpoint)

    def close(self) -> None:
        self._inner.close()


class ObservedScenarioStorage(ScenarioStorage):
    """Storage whose sessions report to one observer; closing the storage closes the observer."""

    def __init__(self, inner: ScenarioStorage, observer: RecordObserver) -> None:
        self._inner = inner
        self._observer = observer

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, directory: Path, task_files: TaskFileStore, data: DataStore | None = None
    ) -> Self:
        raise PluginConfigError(f"{cls.__name__} wraps another storage; deployment assembly applies it")

    @property
    def durable(self) -> bool:
        return self._inner.durable

    def read_settings(self, scenario: str) -> ScenarioSettings:
        return self._inner.read_settings(scenario)

    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        self._inner.write_settings(scenario, settings)

    def open(self, scenario: str) -> ScenarioStore:
        return ObservedScenarioStore(self._inner.open(scenario), self._observer)

    def sample_store(self, scenario: str, session: ScenarioStore) -> SampleStore | None:
        return self._inner.sample_store(scenario, session)

    def archive(self, scenario: str) -> tuple[str, ...]:
        return self._inner.archive(scenario)

    def close(self) -> None:
        try:
            self._inner.close()
        finally:
            try:
                self._observer.close()
            except Exception:
                logger.exception("record observer failed to close")


__all__ = ["ObservedRecordStore", "ObservedScenarioStorage", "ObservedScenarioStore", "RecordObserver"]

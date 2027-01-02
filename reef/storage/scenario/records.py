"""Record storage interface, results, errors, and retention limits.

Record stores append and replay interaction records. They do not know
about scenario lifecycle, commits, artifact publication, or training. Concrete
backends in this package implement this interface; importing it loads no database adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from reef.core.errors import ResourceConflictError
from reef.core.records_types import RecordLoss
from reef.core.trajectory.index import RecordLink
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType


class RecordConflictError(ResourceConflictError):
    """A record id already identifies different content.

    Its code is ``record_conflict``.
    """

    code = "record_conflict"


class RecordAccess(ABC):
    """Persistence and audit access for Control's accepted interaction records.

    Implementations operate on existing scenarios, validate report references, and serialize conflicting writes.
    Record IDs identify immutable content, excluding ``created_at`` from retry comparison. An identical retry
    returns the original receipt; different content raises ``RecordConflictError``. Unknown or deleted scenarios
    raise ``ScenarioNotFoundError``, except that ``read`` may return None. Scenario creation and consumer wakeup
    belong to the caller. This interface does not expose training consumption or select a storage backend.
    """

    @abstractmethod
    def append(self, item: AgentRecord) -> tuple[AgentRecord, bool]:
        """Return the stored receipt and whether it was inserted after validating and persisting ``item``."""

    @abstractmethod
    def append_many(self, items: Sequence[AgentRecord]) -> tuple[tuple[AgentRecord, ...], bool]:
        """Atomically persist 1 to 1000 records of one scenario, preserving input order.

        Return their receipts and whether any record was inserted. Validation errors or conflicts write nothing.
        A report can refer to an earlier inference in the same batch or an already stored inference.
        """

    @abstractmethod
    def read(self, scenario: str, record_id: str) -> dict[str, JsonValue] | None:
        """Return retained audit detail or None when absent, scoped to ``scenario``.

        Detail contains sequence, agent_record_id, request_type, created_at, references, artifact_id, score and
        payload. Sequence is the positive append sequence; the other fields are the stored record's values,
        with score copied from its payload or null. Consumed records remain visible until retention removes them.
        """

    @abstractmethod
    def read_many(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 50, request_type: RequestType | None = None
    ) -> dict[str, JsonValue]:
        """Return ``scenario``, ``records`` metadata and ``next_after_sequence`` for a retained audit page.

        After a nonnegative sequence, return at most ``limit`` (1 to 100) records in append order, optionally
        filtered by request type. Metadata has the fields of ``read`` except payload. The next sequence is the
        last returned sequence when more matching records remain, otherwise null.
        """


@dataclass(frozen=True)
class AppendResult:
    """The accepted record and whether this append added it to training reads."""

    item: AgentRecord
    inserted: bool


@dataclass(frozen=True)
class StoredRecord:
    """A retained record and its append sequence, independent of consumption."""

    sequence: int
    item: AgentRecord


@dataclass(frozen=True)
class RecordRetention:
    """Deployment-wide budget for all record bodies, regardless of consumption.

    Retry metadata, indexes and database overhead are outside the body budget.
    Capacity alone triggers automatic eviction; records do not expire by age.
    A sweep applies the budget (``RecordRetentionStore.prune``), so the bodies can exceed it between two sweeps.
    """

    max_bytes: int = 20 * 1024**3

    def __post_init__(self) -> None:
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int) or self.max_bytes <= 0:
            raise ValueError("agent_record_retention_max_bytes must be a positive integer")


class RecordStore(ABC):
    """Persist records independently of their readers.

    Reads are scoped to the supplied scenario. Record ids are
    unique across the store: retries with identical content are idempotent,
    while different content raises ``RecordConflictError``. Retry comparison ignores
    ``created_at``.

    Append sequences increase and must never be reused, including after
    retention deletes a record. Reads include all retained bodies regardless of consumption.
    Implementations serialize conflicting writes so callers
    can append while training and eviction run in other threads.
    The records outlive the scenario's storage session: reads stay valid after ``close``, so a
    caller can take the store under the scenario's lock and read without the lock.
    """

    @abstractmethod
    def append(self, item: AgentRecord) -> AgentRecord:
        """Accept a record or return its existing receipt on an identical retry."""

    @abstractmethod
    def append_result(self, item: AgentRecord) -> AppendResult:
        """Append with insertion status: ``inserted`` is False for a retry of a stored record."""

    def append_many(self, items: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        """Atomically append a bounded batch from one scenario, in input order.

        Any conflict rolls back the entire batch. Identical retries retain
        the same semantics as append_result.
        Adapters without atomic batch support must reject before writing.
        The default raises ``NotImplementedError``. The route ``POST /reef/records/batch`` needs this method.
        """
        raise NotImplementedError("this record store does not support atomic batch append")

    @abstractmethod
    def existing_receipt(self, item: AgentRecord) -> AgentRecord | None:
        """Validate retry content without appending or changing its receipt."""

    @abstractmethod
    def read(self, scenario: str, agent_record_id: str) -> AgentRecord | None:
        """Read one training-visible record in the supplied scenario."""

    def read_many(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        """The records that ``read`` gives for ``agent_record_ids``, by ID, without the IDs that it gives None for. A
        store reads them together; the default reads each one."""
        found = {record_id: self.read(scenario, record_id) for record_id in dict.fromkeys(agent_record_ids)}
        return {record_id: record for record_id, record in found.items() if record is not None}

    def artifact_ids(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, str | None]:
        """The ``artifact_id`` of each record that ``read_many`` gives for ``agent_record_ids``, by ID. A store that
        keeps it apart from the payloads reads no payload; the default reads the records."""
        return {
            record_id: record.artifact_id for record_id, record in self.read_many(scenario, agent_record_ids).items()
        }

    @abstractmethod
    def replay(
        self,
        scenario: str,
        *,
        offset: int = 0,
        limit: int | None = None,
    ) -> tuple[AgentRecord, ...]:
        """Read training-visible records in append order with nonnegative bounds."""

    @abstractmethod
    def replay_page(
        self,
        scenario: str,
        *,
        after_sequence: int = 0,
        limit: int = 256,
    ) -> tuple[tuple[int, AgentRecord], ...]:
        """Read at most a positive ``limit`` after a nonnegative append sequence."""

    @abstractmethod
    def count(self, scenario: str, *, request_type: RequestType | None = None, after_sequence: int = 0) -> int:
        """Count training-visible records by optional type and append sequence."""

    @abstractmethod
    def last_sequence(self, scenario: str) -> int:
        """The append sequence of the newest training-visible record of ``scenario``; 0 when it has none."""

    @abstractmethod
    def read_for_audit(self, scenario: str, agent_record_id: str) -> StoredRecord | None:
        """Read a retained record with its append sequence. ``None`` means that ``scenario`` retains no such record:
        retention deleted it, or the store never held it."""

    @abstractmethod
    def audit_page(
        self,
        scenario: str,
        *,
        after_sequence: int = 0,
        limit: int = 256,
        request_type: RequestType | None = None,
    ) -> tuple[StoredRecord, ...]:
        """Read retained records with the same sequence bounds as ``replay_page``, optionally of one type. The
        entries are in append order. Give the last entry's ``sequence`` as the next ``after_sequence``."""

    def trajectories(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Map each stored record ID in ``agent_record_ids`` to its oldest-first trajectory call IDs.

        Missing record IDs are omitted. The default calls ``trajectory`` per unique ID.
        """
        resolved: dict[str, tuple[str, ...]] = {}
        for record_id in dict.fromkeys(agent_record_ids):
            calls = self.trajectory(scenario, record_id)
            if calls:
                resolved[record_id] = calls
        return resolved

    def trajectory(self, scenario: str, agent_record_id: str) -> tuple[str, ...]:
        """The record IDs of the trajectory that the record ends, oldest first (RFC #1054); ``()`` when the record is
        not stored. A store that keeps no trajectories treats each record as a trajectory of one call.

        The trajectory is the earlier calls with the same API format and tools whose messages the record's messages
        extend, and then the record (``reef.core.trajectory.index``). A retry with the same messages takes the place
        of the call that it retries. A call that retention deleted is left out. A record without a message list is a
        trajectory of one call.
        """
        return () if self.read_for_audit(scenario, agent_record_id) is None else (agent_record_id,)

    def links(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, RecordLink]:
        """The link that the store made for each record of ``agent_record_ids`` when it wrote it, by ID, with the
        parent as a record ID of the scenario (``DataStore.record_links``). A store that keeps no links gives none,
        and a reader then links the records by their content (``TrajectoryIndex.add``)."""
        return {}

    def loss(self, scenario: str) -> RecordLoss:
        """The records that retention deleted, including after a restart; a store without retention returns zero."""
        return RecordLoss()

    @abstractmethod
    def close(self) -> None:
        """Release resources; repeated closes are harmless."""


__all__ = ["AppendResult", "RecordAccess", "RecordConflictError", "RecordRetention", "RecordStore", "StoredRecord"]

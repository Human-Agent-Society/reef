"""Locate stored commits and select the active snapshot during recovery.

The original imports for commit records and scenario metadata remain available here.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from reef.protocol.commits import (
    RECORD_KIND,
    SCENARIO_METADATA_KEY,
    SCENARIO_METADATA_KIND,
    UNLOCATED_SNAPSHOT,
    CommitHistoryError,
    CommitOperation,
    CommitRecord,
    RecordProgress,
    encode_commit,
    parse_record_progress,
    parse_scenario_metadata,
    read_consumed_ids,
    scenario_metadata_for,
    served_snapshot,
    to_json_value,
)
from reef.protocol.snapshot import SnapshotRef

__all__ = [
    "RECORD_KIND",
    "SCENARIO_METADATA_KEY",
    "SCENARIO_METADATA_KIND",
    "UNLOCATED_SNAPSHOT",
    "CommitHistoryError",
    "CommitOperation",
    "CommitRecord",
    "CommitSnapshots",
    "RecordProgress",
    "active_record",
    "active_snapshot",
    "encode_commit",
    "parse_record_progress",
    "parse_scenario_metadata",
    "read_consumed_ids",
    "scenario_metadata_for",
    "served_snapshot",
    "to_json_value",
]


class CommitSnapshots(ABC):
    """Finds the storage snapshot of each record read from a commit history.

    Purpose: storage holds no storage location, so the scenario factory gives a store this interface.
    ``locate(records)`` takes a commit history in commit number order. It returns the same records in the same order, each
    with its ``snapshot``, and leaves a record that holds a snapshot as it is. It raises ``CommitHistoryError`` when
    a record's artifact IDs do not name a snapshot.
    """

    @abstractmethod
    def locate(self, records: Sequence[CommitRecord]) -> tuple[CommitRecord, ...]: ...


def active_record(records: Sequence[CommitRecord]) -> CommitRecord | None:
    """The newest record of ``records``, a commit history in commit number order, that activates a snapshot; ``None`` when
    no record does (the creation artifact is active)."""
    return next((record for record in reversed(records) if record.activates), None)


def active_snapshot(records: Sequence[CommitRecord], fallback: SnapshotRef) -> SnapshotRef:
    """The snapshot that is active after ``records``: the one :func:`active_record` names, else ``fallback``.

    ``fallback`` is the snapshot that is active when no record activates one:
    the creation artifact, or, for a store that keeps no history across a
    restart, the snapshot that the artifact head's metadata names
    (:func:`served_snapshot`).
    """
    record = active_record(records)
    return fallback if record is None else record.snapshot

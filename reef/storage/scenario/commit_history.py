"""Commit history contract and the scenario store that combines it with a record store.

CommitHistory is the contract for the ordered commits of one scenario
generation. ``reef.storage.sql.scenario.commits`` implements it as a table in the scenario's record
database. CommitHistoryScenarioStore combines a CommitHistory with an injected
RecordStore. The history append is the durable commit point; recovery restores
consumption progress. Artifact publication is not in this module.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from threading import RLock

from reef.protocol.base import ReefError
from reef.storage.scenario.commits import CommitRecord, CommitSnapshots
from reef.storage.scenario.evaluations import EvaluationStore
from reef.storage.scenario.observer import CommitObserver, notify_committed, notify_recovery
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import TrainingState
from reef.storage.scenario.state_documents import StateStorage
from reef.storage.scenario.store import (
    CommitWriterError,
    ControlWriter,
    ScenarioStore,
    ScenarioStoreConflictError,
)


def commit_at(records: tuple[CommitRecord, ...], number: int) -> CommitRecord | None:
    """Find a retry in increasing commit order, allowing gaps before a recovered checkpoint."""
    if not records or number > records[-1].commit_number:
        return None
    record = records[bisect_left(records, number, key=lambda row: row.commit_number)]
    return record if record.commit_number == number else None


def same_commit(left: CommitRecord, right: CommitRecord) -> bool:
    """Whether two commits are identical apart from ``recorded_at``, the identical-retry rule."""
    return left.same_fields(right, include_recorded_at=False)


class CommitHistory(ABC):
    """The ordered commits of one scenario generation.

    Values: ``records()`` is a tuple of ``CommitRecord`` whose commit numbers strictly
    increase, so each commit number occurs at most once. Commit numbers need not be consecutive;
    ``CommitHistoryScenarioStore.recover`` rejects a gap after a checkpoint.
    The history does not check which scenario a record names; the scenario
    store does. ``label`` names where the history is kept, and ``durable`` is
    true when the records survive a process restart.

    Purpose: a storage adapter makes it, and ``CommitHistoryScenarioStore``
    reads and appends through it. ``append`` is the commit point.

    Operations, for a history whose records are ``H`` before the call:

    - ``append(r)``: if ``e`` in ``H`` has ``e.commit_number == r.commit_number``, the call does
      nothing when ``same_commit(e, r)`` and raises ``CommitHistoryError``
      otherwise. If ``r.commit_number`` is below the last commit number of ``H``, it raises
      ``CommitHistoryError``. Otherwise ``records()`` is ``(*H, r)`` afterwards.
    - ``writer()`` is the last writer ID that ``replace_writer`` stored, or None. ``replace_writer(old, new)``
      stores ``new`` and returns True when ``writer()`` is ``old``; otherwise it changes nothing and returns False.
    - ``locked()``: no other session or process appends while the block runs.
    - ``training_run_position()`` is ``(s, n)``: ``s`` is the commit number of the last
      ``"train_from"`` record in ``H``, or 0 when there is none, and ``n`` is
      the number of training records in ``H`` with a commit number above ``s``. An
      activation does not start a new training run.
    """

    @property
    @abstractmethod
    def label(self) -> str:
        """Where the history is kept, for error messages."""

    @property
    @abstractmethod
    def durable(self) -> bool:
        """Whether the commits survive a process restart."""

    @abstractmethod
    def records(self) -> tuple[CommitRecord, ...]:
        """Every commit in increasing commit number order."""

    @abstractmethod
    def append(self, record: CommitRecord) -> None:
        """Persist one commit before returning."""

    @abstractmethod
    def writer(self) -> str | None:
        """The ID of the control instance that writes the commits, or None when none took them."""

    @abstractmethod
    def replace_writer(self, old: str | None, new: str) -> bool:
        """Store ``new`` as the writer when it is still ``old``, in one transaction; return whether it did."""

    @abstractmethod
    def locked(self) -> AbstractContextManager[None]:
        """Serialize a read-check-append sequence with other sessions and processes."""

    def training_run_position(self) -> tuple[int, int]:
        """Return the commit number of the latest new training start and the number of training commits after it."""
        run_segment = 0
        run_step = 0
        for record in self.records():
            if record.operation == "train_from":
                run_segment = record.commit_number
                run_step = 0
            elif record.operation == "training" and record.commit_number > run_segment:
                run_step += 1
        return run_segment, run_step


class Closeable(ABC):
    """A resource that a session closes with itself, such as the database of a scenario's state."""

    @abstractmethod
    def close(self) -> None:
        """Release the resource; repeated closes are harmless."""


class CommitHistoryScenarioStore(ScenarioStore):
    """One open session of a scenario: its records, state documents, training state, evaluations and commits.

    Values: ``scenario`` is a non-empty name. ``records``, ``tasks``,
    ``training_state``, ``evaluations`` and ``commit_history`` hold that
    scenario's state; the bundled storages keep the records as record items, and the rest in one database,
    ``database``, which the session closes with itself. Every record in the
    history names ``scenario``; a read that finds another name raises
    ``ReefError``. ``initial_commit_number`` is a non-negative commit number for an existing
    scenario constructed at a saved commit. The current commit number is the last one in
    the history, or ``initial_commit_number`` when the history is empty. ``durable`` is
    ``commit_history.durable``. After ``close``, every operation raises
    ``RuntimeError``.

    Purpose: a ``ScenarioStorage`` makes it in ``open``. The scenario and its
    trainers read and commit through it, under the ``ScenarioStore`` contract.
    """

    def __init__(
        self,
        scenario: str,
        records: RecordStore,
        commit_history: CommitHistory,
        *,
        states: StateStorage,
        training_state: TrainingState,
        evaluations: EvaluationStore,
        database: Closeable | None = None,
        initial_commit_number: int = 0,
        observers: tuple[CommitObserver, ...] = (),
    ) -> None:
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("scenario must be a non-empty string")
        if (
            not isinstance(initial_commit_number, int)
            or isinstance(initial_commit_number, bool)
            or initial_commit_number < 0
        ):
            raise ValueError("initial_commit_number must be a non-negative integer")
        self._scenario = scenario
        self._records = records
        self._database = database
        self._states = states
        self._training_state = training_state
        self._evaluations = evaluations
        self._commit_history = commit_history
        self._initial_commit_number = initial_commit_number
        self.observers = observers
        self._read_history: tuple[CommitRecord, ...] = ()
        self._cached_history: tuple[CommitRecord, ...] = ()
        self._snapshots: CommitSnapshots | None = None
        #: The writer that this session appends as, or None when it did not take the commits.
        self.writer: str | None = None
        self._lock = RLock()
        self._closed = False

    @property
    def records(self) -> RecordStore:
        with self._lock:
            self._ensure_open()
            return self._records

    @property
    def durable(self) -> bool:
        return self._commit_history.durable

    @property
    def states(self) -> StateStorage:
        with self._lock:
            self._ensure_open()
            return self._states

    @property
    def training_state(self) -> TrainingState:
        with self._lock:
            self._ensure_open()
            return self._training_state

    @property
    def evaluations(self) -> EvaluationStore:
        with self._lock:
            self._ensure_open()
            return self._evaluations

    @property
    def commit_history(self) -> CommitHistory:
        """The commit history, for callers of the concrete storage adapters. A direct ``append`` skips the checks of
        ``append_commit``: the scenario and the expected commit number."""
        with self._lock:
            self._ensure_open()
            return self._commit_history

    def use_snapshots(self, snapshots: CommitSnapshots) -> None:
        with self._lock:
            self._snapshots = snapshots
            self._read_history = ()
            self._cached_history = ()

    def history(self) -> tuple[CommitRecord, ...]:
        # Commits are append-only, so a read needs no lock against other writers.
        with self._lock:
            self._ensure_open()
            return self._history()

    def training_run_position(self) -> tuple[int, int]:
        with self._lock:
            self._ensure_open()
            return self._commit_history.training_run_position()

    def take_commits(self, control: ControlWriter) -> None:
        writer = control.writer_id
        if writer is None:
            return
        while True:
            with self._lock:
                self._ensure_open()
                stored = self._commit_history.writer()
                self.writer = writer
            if stored == writer:
                return
            # In this order: when this instance has the lease after ``stored`` was read, no later holder wrote
            # ``stored``, and one that takes the commits from now on makes the replacement fail.
            if not control.holds_lease():
                raise CommitWriterError(
                    f"control instance {writer} lost the control lease, so it does not load scenario {self._scenario!r}"
                )
            with self._lock:
                self._ensure_open()
                if self._commit_history.replace_writer(stored, writer):
                    return

    def check_writer(self) -> None:
        """Raise ``CommitWriterError`` when another writer took the commits from this session. Call it in the
        transaction that appends."""
        if self.writer is not None:
            stored = self._commit_history.writer()
            if stored != self.writer:
                raise CommitWriterError(
                    f"control instance {stored} writes the commits of scenario {self._scenario!r} now, "
                    f"not {self.writer}"
                )

    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        recorded = self.append_checked_commit(expected_commit_number, commit)
        # Outside the lock, as the commit landed: an identical retry is reported again, so observers tolerate repeats.
        notify_committed(self.observers, recorded)
        return recorded

    def append_checked_commit(self, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        """``append_commit`` without the notification: the commit that landed, or the identical one stored before."""
        with self._locked():
            if (
                not isinstance(expected_commit_number, int)
                or isinstance(expected_commit_number, bool)
                or expected_commit_number < 0
            ):
                raise ValueError("expected_commit_number must be a non-negative integer")
            if commit.scenario != self._scenario:
                raise ScenarioStoreConflictError(
                    f"commit belongs to scenario {commit.scenario!r}, not {self._scenario!r}"
                )
            if commit.commit_number != expected_commit_number + 1:
                raise ScenarioStoreConflictError(
                    f"commit number must be {expected_commit_number + 1}, got {commit.commit_number}"
                )
            history = self._history()
            existing = commit_at(history, commit.commit_number)
            if existing is not None:
                if not same_commit(existing, commit):
                    raise ScenarioStoreConflictError(
                        f"commit {commit.commit_number} conflicts with its existing record"
                    )
                return existing
            current_commit_number = history[-1].commit_number if history else self._initial_commit_number
            if expected_commit_number != current_commit_number:
                raise ScenarioStoreConflictError(
                    f"expected commit number {expected_commit_number}, current commit number is {current_commit_number}"
                )
            self.check_writer()
            self._commit_history.append(commit)
            return commit

    def observe(self, observer: CommitObserver) -> None:
        with self._lock:
            self._ensure_open()
            self.observers = (*self.observers, observer)

    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        with self._locked():
            if checkpoint is not None:
                if checkpoint.scenario != self._scenario:
                    raise ReefError(f"checkpoint belongs to scenario {checkpoint.scenario!r}, not {self._scenario!r}")
                if not checkpoint.checkpoint:
                    raise ReefError("recovery requires a checkpoint commit")
            checkpoint_commit_number = 0 if checkpoint is None else checkpoint.commit_number
            records = self._history()
            history_label = self._commit_history.label
            applicable = [record for record in records if record.commit_number > checkpoint_commit_number]
            for previous, current in itertools.pairwise(applicable):
                if current.commit_number != previous.commit_number + 1:
                    raise ReefError(
                        f"commit history {history_label} jumps from commit {previous.commit_number} to {current.commit_number}; "
                        "the history is corrupt"
                    )
            if applicable and applicable[0].commit_number != checkpoint_commit_number + 1:
                raise ReefError(
                    f"commit history {history_label} resumes at commit {applicable[0].commit_number}, "
                    f"expected {checkpoint_commit_number + 1} after the checkpointed commit "
                    f"{checkpoint_commit_number}; the history is corrupt"
                )
            last_commit_number = records[-1].commit_number if records else 0
            adopted = checkpoint if checkpoint_commit_number > last_commit_number else None
            if adopted is not None:
                head = adopted
                self.check_writer()
                self._commit_history.append(head)
            elif applicable:
                head = applicable[-1]
            elif records and last_commit_number == checkpoint_commit_number:
                head = records[-1]
            else:
                head = None
            previous_head = self._initial_commit_number
            self._initial_commit_number = checkpoint_commit_number if head is None else head.commit_number
        # A lazy load can adopt a published checkpoint after the startup journal scan.
        # Notify only after its commit and any automatic evaluation are durable.
        if adopted is not None and self.durable:
            notify_committed(self.observers, adopted)
        elif self.durable and last_commit_number > previous_head:
            # The history can contain a commit whose acknowledgement never reached its writer.
            notify_recovery(self.observers, self._scenario)
        return head

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._records.close()
            if self._database is not None:
                self._database.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("scenario store is closed")

    @contextmanager
    def _locked(self) -> Iterator[None]:
        committing = False
        try:
            with self._lock:
                self._ensure_open()
                with self._commit_history.locked():
                    yield
                    committing = True
        except Exception:
            # A failed COMMIT reply is ambiguous. Wake durable consumers outside the lock. Only a
            # committed journal entry can authorize work, so a rollback produces no evaluation.
            if committing and self.durable:
                notify_recovery(self.observers, self._scenario)
            raise

    def _history(self) -> tuple[CommitRecord, ...]:
        records = self._commit_history.records()
        if records is self._read_history and self._cached_history:
            return self._cached_history
        previous = self._read_history
        appended = len(previous) <= len(records) and (not previous or records[len(previous) - 1] is previous[-1])
        for record in records[len(previous) if appended else 0 :]:
            if record.scenario != self._scenario:
                raise ReefError(
                    f"commit history {self._commit_history.label} holds records for {record.scenario!r}, "
                    f"not {self._scenario!r}"
                )
        if self._snapshots is None:
            located = records
        elif appended and len(self._cached_history) == len(previous):
            # Preserve already-located prefix entries so appends only locate the new suffix.
            located = self._snapshots.locate((*self._cached_history, *records[len(previous) :]))
        else:
            located = self._snapshots.locate(records)
        self._read_history = records
        self._cached_history = located
        return located


__all__ = ["CommitHistory", "CommitHistoryScenarioStore", "commit_at", "same_commit"]

"""Storage boundary for a scenario's records, commits, settings, tasks, training state, evaluations, and recovery.

Artifact publication remains the responsibility of the committer. A
store settles record consumption and the committed scenario state together;
implementations may use a database transaction or a recoverable journal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass, field, replace
from typing import Literal

from reef.core.serving_config import ServingConfig
from reef.core.trainer_stores import TrainerStores
from reef.core.work.data import check_owner
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord
from reef.storage.data.store import DataStore
from reef.storage.scenario.commits import CommitRecord, CommitSnapshots
from reef.storage.scenario.evaluations import EvaluationKey, EvaluationPosition, EvaluationState, EvaluationStore
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.records import AppendResult, RecordStore
from reef.storage.scenario.samples import SampleStore, TrainingState
from reef.storage.scenario.state_documents import StateStorage, StateStorageReads


class ScenarioStoreConflictError(ReefError):
    """A commit's expected commit number or content conflicts with the stored history."""


class CommitWriterError(ScenarioStoreConflictError):
    """Another control instance writes the commits of the scenario now, so this one commits nothing more to it."""


class ControlWriter(ABC):
    """The control instance of this process, as the writer of the commits of the scenarios that it loads.

    Purpose: the publisher, which takes the control lease, implements it, and ``ScenarioStore.take_commits`` reads it.
    """

    @property
    @abstractmethod
    def writer_id(self) -> str | None:
        """The non-empty ID of the instance, which no other instance has, also after it lost the lease. None before it
        took the lease."""

    @abstractmethod
    def holds_lease(self) -> bool:
        """Read from the coordination store whether the lease is still this instance's: no other one took it."""


class StoredRecipeError(ReefError):
    """Scenarios of the database store a recipe that an earlier Reef ran for them, and this Reef runs none.

    ``names`` are the names of the scenarios, in order. No database of the deployment has changed, so the earlier Reef
    still opens them.
    """

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)
        super().__init__(
            f"these scenarios store a recipe, which this Reef does not run: {', '.join(map(repr, self.names))}. "
            "Their databases are unchanged. Start the earlier Reef, remove the recipe of each scenario "
            '(POST /reef/scenarios/{scenario}/update with {"recipe": null}), and start this Reef again. '
            "Then train with training requests, or with reef recipe run"
        )


@dataclass(frozen=True)
class ScenarioSettings:
    """The settings of one scenario, kept with its records and commits.

    owner_change_step is None unless a stored owner change is unfinished. With an owner,
    "reload" requires loading that owner's items and "copy" requires requesting the artifact copy.
    ``artifact_evaluation`` is the
    ``ArtifactEvaluationSettings`` as JSON that Reef evaluates each new
    artifact with (``None`` evaluates none). ``activation`` is the scenario's
    own activation rule as JSON: ``{"module": <built-in rule>, "config": {...}}``.
    ``None`` activates every new artifact (``always``). The scenario
    registry checks the rule before it stores it. ``owner`` is the data store
    owner whose items the scenario uses (RFC #1028), a name that passes
    ``check_owner``. It is ``None`` only for a scenario that the data sync has
    not opened yet; the first open sets it. ``serving_config`` is the serving fields that the scenario sets over
    the deployment's values (RFC #1097); the scenario registry checks it with the runtime before it stores it.
    ``serves`` is a boolean. When it is true, control asks inference to serve the scenario's active selection and
    the artifacts beside it. When it is false, the scenario serves nothing: control withdraws its routes, and no
    artifact answers its inference requests.
    Construction checks these types.

    Purpose: the scenario registry and the dispatcher write the settings
    through ``ScenarioStorage.write_settings`` and read them back when a
    scenario loads.
    """

    artifact_evaluation: Mapping[str, object] | None = None
    activation: Mapping[str, object] | None = None
    owner: str | None = None
    owner_change_step: Literal["reload", "copy"] | None = None
    serving_config: ServingConfig = field(default_factory=ServingConfig)
    serves: bool = True

    def after_owner_step(self, expected: ScenarioSettings) -> ScenarioSettings | None:
        """Advance a pending step once, or return None if the stored owner or pending step differs."""
        if self.owner_change_step is None or (self.owner, self.owner_change_step) != (
            expected.owner,
            expected.owner_change_step,
        ):
            return None
        return replace(self, owner_change_step="copy" if self.owner_change_step == "reload" else None)

    def __post_init__(self) -> None:
        if self.owner_change_step is not None and (
            self.owner is None or self.owner_change_step not in ("reload", "copy")
        ):
            raise ValueError("an unfinished owner change requires an owner and a reload or copy step")
        if self.artifact_evaluation is not None and not isinstance(self.artifact_evaluation, Mapping):
            raise ValueError("scenario settings artifact_evaluation must be an object or null")
        if self.activation is not None and not isinstance(self.activation, Mapping):
            raise ValueError("scenario settings activation must be an object or null")
        if self.owner is not None:
            check_owner(self.owner)
        if not isinstance(self.serving_config, ServingConfig):
            raise ValueError("scenario settings serving_config must be a ServingConfig")
        if not isinstance(self.serves, bool):
            raise ValueError("scenario settings serves must be a boolean")


class ScenarioStore(ABC):
    """One scenario's storage session, including its record connection.

    The caller closes the session when the scenario is unloaded. Closing is
    idempotent; subsequent reads and writes fail. Records from other scenarios
    must never be committed through this session.
    """

    @property
    @abstractmethod
    def records(self) -> RecordStore:
        """The records connection owned by this session."""

    @property
    @abstractmethod
    def durable(self) -> bool:
        """Whether committed state survives a process restart."""

    @property
    @abstractmethod
    def states(self) -> StateStorage:
        """Opens the stores of state documents of this scenario.

        The stores close with this session. They survive a restart if ``durable`` is true.
        """

    @property
    @abstractmethod
    def training_state(self) -> TrainingState:
        """The training state of this scenario: the train counts of its samples and the records that the
        trainers of an older Reef consumed. It closes with this session, and survives a restart if ``durable`` is true.
        """

    @property
    @abstractmethod
    def evaluations(self) -> EvaluationStore:
        """The artifact evaluations that clients asked this scenario for.

        The store closes with this session. Its evaluations survive a restart if ``durable`` is true.
        """

    def use_snapshots(self, snapshots: CommitSnapshots) -> None:
        """Locate the snapshot of each record that ``history`` reads. A store that keeps its records in memory holds
        their snapshots, so it does nothing."""
        return

    @abstractmethod
    def history(self) -> tuple[CommitRecord, ...]:
        """Read commits in increasing commit number order: training steps, activations and new training starts."""

    @abstractmethod
    def training_run_position(self) -> tuple[int, int]:
        """Return the commit number of the last new training start and the training count after it."""

    @abstractmethod
    def observe(self, observer: CommitObserver) -> None:
        """Give ``observer`` each commit that this session lands from now on (``append_commit``), after the observers
        that the session has. The session does not close it: its owner does."""

    def take_commits(self, control: ControlWriter) -> None:
        """Make ``control`` the one writer of the scenario's commits, before the session reads them.

        From then on, no session of another writer appends a commit, so the history that this session reads stays
        complete until it appends one itself. Raise ``CommitWriterError`` when another control instance has the
        lease. A session that never took the commits appends without this check, and so does a store that does not
        implement it, such as this default.
        """
        return

    @abstractmethod
    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        """Persist the commit numbered ``expected_commit_number + 1`` with its consumption progress.

        Conflicting writers are serialized across sessions. An identical retry
        (ignoring only ``recorded_at``) returns the original record, even after
        later commits. Different content or
        a stale expected commit number raises ``ScenarioStoreConflictError``.
        After ``take_commits``, a session whose writer is no longer the stored one raises ``CommitWriterError``. The
        caller still runs one training writer of a scenario at a time.

        An exception can occur after the commit becomes durable. Callers
        inspect history or retry the same commit before repeating training.
        """

    @abstractmethod
    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        """Reconcile a checkpoint commit with history.

        ``None`` denotes initial registration before any commit.
        A checkpoint ahead of history is adopted durably.
        Validate scenario identity and continuity after the checkpoint. Return
        the committed head, or ``None`` at creation, without publishing artifacts.
        """

    @abstractmethod
    def close(self) -> None:
        """Release this session's records and other resources exactly once. The caller closes the scenario's
        trainers first, also when the construction or the recovery of the scenario fails."""


class ScenarioStorage(ABC):
    """Open sessions and maintain their storage without exposing file paths.

    The owner serializes archive and retention with lifecycle changes and
    closes a scenario's sessions before archiving it. Closing storage releases
    shared resources only; sessions remain owned by their scenarios.

    Every piece of per-scenario state that Reef owns goes through this
    interface: records, commits, state documents, training state and evaluations through sessions, settings
    through ``read_settings``, ``write_settings`` and ``advance_owner_change``. ``state_reads`` and ``append_record``
    serve a caller that needs the state documents or the records alone, once. Archiving a scenario
    retires all of it. Reef keeps scenarios in SQLite or PostgreSQL (``storage.record_backend``).
    """

    @property
    @abstractmethod
    def durable(self) -> bool:
        """Whether newly opened sessions retain commits and settings across restarts."""

    @abstractmethod
    def read_settings(self, scenario: str) -> ScenarioSettings:
        """Read the scenario's stored settings; a scenario with none reads as defaults."""

    @abstractmethod
    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        """Replace the scenario's settings durably; the caller serializes writers of one scenario. Raise
        ``ScenarioDeletedError`` for a scenario that ``archive`` archived."""

    def read_trainer_stores(self, scenario: str) -> TrainerStores | None:
        """The ``TrainerStores`` that ``keep_trainer_stores`` stored for ``scenario``, or None. A storage that does
        not store them always answers None: control then decides them from the commit history at each load."""
        return None

    def keep_trainer_stores(self, scenario: str, stores: TrainerStores) -> TrainerStores:
        """Store ``stores`` for ``scenario`` when it has none, in one atomic write, and return the stored value: the
        first one of several processes. ``write_settings`` leaves it as it is."""
        return stores

    @abstractmethod
    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        """Atomically advance the matching owner and step, preserving all other settings.
        Return the updated settings on success or None when there is no matching pending step."""

    @abstractmethod
    def open(self, scenario: str) -> ScenarioStore:
        """Open an independently owned session for this scenario. Raise ``ScenarioDeletedError`` for a scenario
        that ``archive`` archived, so that no late writer makes a new store of a deleted scenario."""

    @contextmanager
    def state_reads(self, scenario: str) -> Iterator[StateStorageReads]:
        """The reads of the state documents of ``scenario``, valid until the block ends. Each block reads the stored
        state, and fails as ``open`` does. The default opens a session; a storage that reads the documents without one
        overrides it."""
        with closing(self.open(scenario)) as session:
            yield session.states

    @property
    def journals_automatic_evaluations(self) -> bool:
        """Whether publishing a training commit also writes its pending evaluation documents."""
        return False

    def append_record(self, record: AgentRecord) -> AppendResult:
        """Append ``record`` to the records of its scenario (``RecordStore.append_result``), and fail as ``open``
        does. The default opens a session; a storage that appends without one overrides it."""
        with closing(self.open(record.scenario)) as session:
            return session.records.append_result(record)

    def prepare_scenario(self, scenario: str) -> None:
        """Prepare the data of ``scenario`` before control loads it, such as its owner and its imported tasks. A
        storage without a data store has nothing to prepare."""
        return

    @property
    def data_store(self) -> DataStore | None:
        """The data store that keeps the scenarios' records and the items that they train on, or None. Training jobs
        use this store when the deployment supplies no separate data store."""
        return None

    def sample_store(self, scenario: str, session: ScenarioStore) -> SampleStore | None:
        """The data items that ``scenario`` trains on, with the training state of its open ``session`` (RFC #1140).
        A storage without a data store has none: its trainers keep their samples in memory."""
        return None

    @abstractmethod
    def archive(self, scenario: str) -> tuple[str, ...]:
        """Archive a closed scenario's records, commits, tasks and settings; return archive locations. Also remove
        the scenario from the uses of its owner's data items (``DataStore.delete_scenario``). A repeated call
        changes nothing more."""

    @abstractmethod
    def close(self) -> None:
        """Release shared storage resources; repeated closes are harmless."""


class OwnerReads(ABC):
    """Optional capability of a ``ScenarioStorage``: reads across its scenarios, for the listings of an owner.

    A storage that has it also extends this class; a caller checks with ``isinstance``. No read opens a session, creates
    the storage of a scenario, or loads one.
    """

    @abstractmethod
    def stored_owners(self, scenarios: Collection[str]) -> dict[str, str]:
        """The owner of each of ``scenarios`` that has stored state: the owner in its settings, or its own name when
        they give none. A scenario that is archived, or that has no stored state yet, is left out."""

    @abstractmethod
    def newest_evaluations(
        self,
        scenarios: Collection[str],
        *,
        limit: int,
        state: EvaluationState | None = None,
        before: EvaluationPosition | None = None,
    ) -> tuple[tuple[str, EvaluationKey], ...]:
        """The first ``limit`` keys of the merged ``EvaluationStore.newest_keys`` of ``scenarios``, each with its
        scenario. A scenario without stored state has none."""

    @abstractmethod
    def evaluation_reads(self, scenario: str) -> AbstractContextManager[EvaluationStore]:
        """The evaluation store of ``scenario`` for reads, valid until the block ends. ``ScenarioNotFoundError`` for a
        scenario without stored state, such as an archived one."""


def owner_reads(storage: ScenarioStorage) -> OwnerReads:
    """``storage`` as ``OwnerReads``; ``NotImplementedError`` without the capability."""
    if not isinstance(storage, OwnerReads):
        raise NotImplementedError("this scenario storage cannot list the scenarios of an owner")
    return storage


__all__ = [
    "OwnerReads",
    "ScenarioSettings",
    "ScenarioStorage",
    "ScenarioStore",
    "ScenarioStoreConflictError",
    "StoredRecipeError",
    "owner_reads",
]

"""Shared ordering and status of one scenario's durable commits."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from threading import RLock
from typing import Any, Literal

from reef.artifact.repository import Repository
from reef.control.scenario.snapshots import ScenarioSnapshots
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import RootSource
from reef.core.trainer_stores import TrainerStores
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.store import ScenarioStore


@dataclass(frozen=True)
class ArtifactHeadSync:
    """The result of synchronizing the backend head with committed scenario state.

    ``state`` is synchronized, pending, or conflict. ``error`` is None on
    success, otherwise failure text. The committer produces this status;
    the service exposes it without leaking a storage locator.
    """

    state: Literal["synchronized", "pending", "conflict"]
    error: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("synchronized", "pending", "conflict"):
            raise ValueError("unknown snapshot synchronization state")
        if self.state == "synchronized":
            if self.error is not None:
                raise ValueError("a synchronized snapshot has no error")
        elif not isinstance(self.error, str):
            raise ValueError("an unsynchronized snapshot requires error text")


class CommitSequence:
    """Serialize changes to one scenario's commit history and publish its status.

    The store, repository and root source belong to the named scenario. The nonnegative
    commit number identifies the last settled operation. A write holds lock before
    publication_lock. Readers of published snapshots need only publication_lock.
    The status tuple changes in one assignment so a status read never waits for a writer.
    """

    def __init__(
        self,
        name: str,
        repository: Repository,
        store: ScenarioStore,
        root_source: RootSource,
        root_artifacts: ArtifactSelection,
        commit_number: int,
        recovered_head_record: CommitRecord | None,
        stores: TrainerStores | None = None,
    ) -> None:
        if type(commit_number) is not int or commit_number < 0:
            raise ValueError("commit_number must be non-negative")
        self.name = name
        self.repository = repository
        self.store = store
        self.lock = RLock()
        # A durable artifact operation whose reply was lost needs recovery before
        # the next publication. Training has its own recorded-retry path.
        self.operation_unsettled = False
        # A lone trainer's preparation holds the operation lock across proposer
        # calls and evaluation rollouts, neither of which changes committed
        # snapshots. With several trainers a preparation runs outside it; the
        # dispatcher still runs one step of the scenario at a time.
        # Readers share only the publication lock with commit and activation.
        # Writers must acquire the operation lock first; readers never take it.
        self.publication_lock = RLock()
        #: Read-only snapshot queries. They share the publication lock with commit and activation.
        self.snapshot_queries = ScenarioSnapshots(
            name=name,
            repository=repository,
            store=store,
            publication_lock=self.publication_lock,
            root_source=root_source,
            root_artifacts=root_artifacts,
            stores=stores,
        )
        records = (
            (() if recovered_head_record is None else (recovered_head_record,))
            if not store.durable
            else store.history()
        )
        latest_training_record = next(
            (record for record in reversed(records) if record.operation == "training"),
            None,
        )
        self.status_snapshot = (commit_number, latest_training_record, ArtifactHeadSync("synchronized"))

    @property
    def commit_number(self) -> int:
        return self.status_snapshot[0]

    def append(self, record: CommitRecord) -> CommitRecord:
        """Append or reconcile a retry at the next number. The store checks the expected version."""
        # Only crossing the durable store boundary can leave an ambiguous outcome.
        # A refusal before this point must leave the loaded scenario usable.
        if self.store.durable and record.operation != "training":
            self.operation_unsettled = True
        return self.store.append_commit(expected_commit_number=self.commit_number, commit=record)

    @property
    def commit_status(self) -> Mapping[str, Any]:
        """Current commit number and latest training outcome read without blocking."""
        commit_number, record, head_sync = self.status_snapshot
        return {
            "commit_number": commit_number,
            "artifact_head_sync": asdict(head_sync),
            "last_training_commit": (
                None
                if record is None
                else {
                    "commit_number": record.commit_number,
                    "recorded_at": record.recorded_at,
                    "metrics": None if record.metrics is None else deepcopy(record.metrics),
                }
            ),
        }

    def advance_to(self, record: CommitRecord) -> None:
        """Publish the next number and its training outcome together for lock-free status readers."""
        number, training, sync = self.status_snapshot
        if record.commit_number != number + 1:
            raise ValueError(f"commit number must advance from {number} to {number + 1}")
        if record.operation == "training":
            training = record
        if not self.store.durable:
            sync = ArtifactHeadSync("synchronized")
        self.status_snapshot = (record.commit_number, training, sync)
        self.operation_unsettled = False

    def record_head_sync(self, sync: ArtifactHeadSync) -> None:
        """Update the backend result without changing the committed number or training outcome."""
        number, training, _ = self.status_snapshot
        self.status_snapshot = (number, training, sync)

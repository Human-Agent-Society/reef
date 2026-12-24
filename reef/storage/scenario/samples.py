"""The training samples of a scenario, and its training state (RFC #1028, RFC #1140).

Every training sample is an item of the deployment's data store: an uploaded trajectory, an imported Harbor task,
or a trajectory or task that a trainer of an older Reef made from records. A scenario trains on the items of its owner
that it uses (their ``scenarios`` metadata), in the order that the uses began (``ItemUses.page``). An item that a
trainer of the scenario made names that trainer in its ``origin``. Every other item is an upload or an imported task,
which every trainer of the scenario reads.

The scenario storage keeps only the training state (``TrainingState``): for each item and trainer, the number of
committed jobs that trained it, and for each trainer the records that an older Reef consumed for it. A commit lists the
samples that its job data consumed (``consumed_sample_id``), and the commit history counts them for the commit's
trainer in the commit's transaction. An ``eval`` task never trains: an evaluation runs it.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import batched
from typing import Any, cast

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import SAMPLE_KINDS, SampleKind, TaskSample, TrajectorySample
from reef.storage.data.items import ItemUse, StoredItem
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import SplitName

#: Marks the ID of a consumed sample in a commit, so that it cannot be a record ID.
CONSUMED_SAMPLE_PREFIX = "sample:"
#: The metadata key with which a trainer of an older Reef marked a sample that it made as stale.
STALE_KEY = "stale"


def consumed_sample_id(sample_id: str) -> str:
    """Return the ID that a commit lists for a consumed sample."""
    return f"{CONSUMED_SAMPLE_PREFIX}{sample_id}"


@dataclass(frozen=True)
class StoredSample:
    """One item that a scenario uses, as its trainers read it, with the train counts of each trainer.

    Values: ``sequence`` is the positive sequence of the scenario's use of the item (``ItemUses.page``),
    or the item's sequence when ``SampleStore.read`` read it. ``sample_id`` is the item's ID. ``split`` is the
    split of that use: ``train``, or ``eval`` for an imported task that an evaluation runs. ``held_set`` is the
    name of the held set that gives the use (RFC #1420), a benchmark for a task or a trajectory set for a
    trajectory, or None for the use of the item's own mark. A scenario can use one item more than once, so two
    values of one page can have one ``sample_id``. A value that ``SampleStore.read`` read stands for the item, not
    for one use: its ``split`` is ``train`` when a use of the item trains, and its ``held_set`` is None. ``sample`` is
    the ``TrajectorySample`` or ``TaskSample`` of the item. ``train_counts`` maps each trainer (its component, or
    ``""`` for the only trainer of a scenario) to the positive number of its committed jobs that listed
    ``consumed_sample_id(sample_id)``. ``component`` is the trainer that made the item, or None for an upload
    or an imported task. ``group`` is None or the name that the samples of one unit of records share, so that they train
    together. ``stale`` is True when ``component`` is not None and its trainer marked the item stale;
    else False.

    Purpose: ``SampleStore`` makes it. A trainer's job data reads it, and the listings and evaluations too.
    """

    sequence: int
    sample_id: str
    split: SplitName
    sample: TrajectorySample | TaskSample
    train_counts: Mapping[str, int] = field(default_factory=dict)
    component: str | None = None
    group: str | None = None
    held_set: str | None = None
    stale: bool = False

    @property
    def kind(self) -> SampleKind:
        return "trajectory" if isinstance(self.sample, TrajectorySample) else "task"


@dataclass(frozen=True)
class ListedSample:
    """What a listing shows of one sample: the values of ``StoredSample`` without its content.

    Values: ``sequence``, ``sample_id``, ``split``, ``train_counts``, ``component``, ``group``, ``held_set`` and ``stale``
    are those of ``StoredSample``. ``kind`` is the kind of its item, and ``digest`` is the digest of its item: of a task, the
    digest of its files.

    Purpose: ``SampleStore.listing`` and ``SampleStore.listed_imported_tasks`` make it, and the listing routes read
    it.
    """

    sequence: int
    sample_id: str
    kind: SampleKind
    digest: str
    split: SplitName
    train_counts: Mapping[str, int]
    component: str | None
    group: str | None
    held_set: str | None = None
    stale: bool = False

    def to_json(self) -> dict[str, Any]:
        """This listing as a JSON object, which ``from_json`` reads back."""
        return {
            "sample_id": self.sample_id,
            "sequence": self.sequence,
            "kind": self.kind,
            "digest": self.digest,
            "split": self.split,
            "component": self.component,
            "group": self.group,
            "held_set": self.held_set,
            "train_counts": dict(self.train_counts),
            "stale": self.stale,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> ListedSample:
        """The listing that ``to_json`` wrote. ``KeyError`` or ``TypeError`` for a malformed value."""
        return cls(
            value["sequence"],
            value["sample_id"],
            value["kind"],
            value["digest"],
            value["split"],
            dict(value["train_counts"]),
            value["component"],
            value["group"],
            value["held_set"],
            value["stale"],
        )


class TrainingState(ABC):
    """The training state of one scenario: what its trainers trained and consumed.

    Values: the train count of each sample ID and trainer, a positive int, and the IDs of the records that a trainer
    of an older Reef turned into samples; no trainer adds one now. The train count of a sample and a trainer is the
    number of that trainer's commits that list the sample (``consumed_sample_id``), so only a commit changes it. A
    train count stays when its item leaves the scenario, so an item that comes back keeps it.

    Purpose: the scenario storage keeps it with the scenario's commits. ``SampleStore`` reads it.
    """

    @abstractmethod
    def train_counts(self, sample_ids: Sequence[str]) -> dict[str, dict[str, int]]:
        """The train counts of each ID of ``sample_ids`` that has one, by trainer."""

    @abstractmethod
    def consumed_record_ids(self, trainer: str) -> frozenset[str]:
        """The records that a trainer of an older Reef with the key ``trainer`` turned into samples."""


class MemoryTrainingState(TrainingState):
    """A training state in process memory, for a trainer without a scenario session. It has no commit history, so no
    train count changes."""

    def train_counts(self, sample_ids: Sequence[str]) -> dict[str, dict[str, int]]:
        return {}

    def consumed_record_ids(self, trainer: str) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class SampleStore:
    """The sample store of one scenario: the data items that it trains on, read as samples, with its training state.

    Values: ``data`` is the deployment's data store, ``owner`` the scenario's owner there, ``scenario`` its name and
    ``state`` its training state.

    Purpose: ``ScenarioStorage.sample_store`` makes it for an open scenario. The listings and evaluations read it,
    and ``reef.control.trainers.builder.build_trainers`` gives each trainer its ``TrainerSamples`` (``for_trainer``).
    """

    data: DataStore
    owner: str
    scenario: str
    state: TrainingState

    def for_trainer(self, trainer: str) -> TrainerSamples:
        """The samples of the scenario as ``trainer``, a ``train_counts`` key, reads them."""
        return TrainerSamples(self, trainer)

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        """The samples whose use sequence is above ``after_sequence``, in use order, at most ``limit``, without their
        content: a scenario can hold more trajectories than a listing can read in time. Only ``kind``'s if given."""
        kinds = SAMPLE_KINDS if kind is None else (kind,)
        uses = self.data.uses.page(
            self.owner, self.scenario, kinds=kinds, after=after_sequence, limit=limit, content=False
        )
        counts = self.state.train_counts([use.item.item_id for use in uses])
        return tuple(self.listed_sample(use, counts.get(use.item.item_id, {})) for use in uses)

    def holds_unnamed(self) -> bool:
        """Whether a trainer with the key ``""`` turned records of the scenario into samples, or made samples that the scenario
        still uses. Without consumed records, it reads the listing of every sample of the scenario."""
        if self.state.consumed_record_ids(""):
            return True
        after_sequence = 0
        while listed := self.listing(after_sequence=after_sequence, limit=MAX_QUERY_LIMIT):
            if any(sample.component == "" for sample in listed):
                return True
            after_sequence = listed[-1].sequence
        return False

    def listed_sample(self, use: ItemUse, train_counts: Mapping[str, int]) -> ListedSample:
        item = use.item
        own = self.own_origin(item)
        return ListedSample(
            use.sequence,
            item.item_id,
            cast(SampleKind, item.kind),
            item.digest,
            cast(SplitName, use.split),
            train_counts,
            None if own is None else own["component"],
            None if own is None else item.metadata.get("group"),
            use.held_set,
            own is not None and item.metadata.get(STALE_KEY) is True,
        )

    def own_origin(self, item: StoredItem) -> Mapping[str, Any] | None:
        """The origin of ``item`` when a trainer of this scenario made it, else None."""
        origin = item.metadata.get("origin")
        return origin if isinstance(origin, Mapping) and origin.get("scenario") == self.scenario else None

    def read(self, sample_ids: Sequence[str]) -> tuple[StoredSample, ...]:
        """The samples of ``sample_ids`` that the scenario uses, one for each item, in the order of their items. The
        split of a sample is ``train`` when a use of its item trains, else ``eval``. The store reads them
        ``MAX_QUERY_LIMIT`` at a time: a request can name tens of thousands of samples, and one read for each would
        hold the trainer's lock for minutes."""
        uses: list[ItemUse] = []
        for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT):
            splits = self.data.uses.splits(self.owner, self.scenario, batch)
            for item in self.data.read_many(self.owner, list(splits)):
                split = "train" if "train" in splits[item.item_id] else "eval"
                uses.append(ItemUse(item.sequence, item, split))
        uses.sort(key=lambda use: use.sequence)
        return tuple(stored for batch in batched(uses, MAX_QUERY_LIMIT) for stored in self.stored(batch))

    def task_item(self, task_name: str) -> StoredItem | None:
        """The task item ``task_name`` without its content, when the scenario uses it; else None.

        Unlike ``read``, it gives no task directory. A task file store can wait before it gives a directory
        (``TaskFileStore.path``), so a caller that holds a lock reads the item here and the directory after the lock.
        """
        splits = self.data.uses.splits(self.owner, self.scenario, (task_name,))
        items = self.data.read_many(self.owner, list(splits), content=False)
        return next((item for item in items if item.kind == "task"), None)

    def listed(self, sample_ids: Sequence[str]) -> tuple[ListedSample, ...]:
        """The samples of ``sample_ids`` that the scenario uses, without their content, one for each item, in the
        order of their items, as ``read`` gives them. It reads ``MAX_QUERY_LIMIT`` at a time and no content, so a
        request of tens of thousands of trajectories costs a query for each batch and holds no sample."""
        uses: list[ItemUse] = []
        for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT):
            splits = self.data.uses.splits(self.owner, self.scenario, batch)
            uses.extend(
                ItemUse(item.sequence, item, "train" if "train" in splits[item.item_id] else "eval")
                for item in self.data.read_many(self.owner, list(splits), content=False)
                if item.kind in SAMPLE_KINDS
            )
        uses.sort(key=lambda use: use.sequence)
        listed: list[ListedSample] = []
        for chunk in batched(uses, MAX_QUERY_LIMIT):
            counts = self.state.train_counts([use.item.item_id for use in chunk])
            listed.extend(self.listed_sample(use, counts.get(use.item.item_id, {})) for use in chunk)
        return tuple(listed)

    def training_groups(self, sample_ids: Sequence[str]) -> dict[str, str]:
        """The comparison group in which each trajectory of ``sample_ids`` trains, by its ID, in the order of the
        items; a trajectory without a group has no entry. It is the ``group_id`` of the sample, else the ``group``
        that the store holds for it (``StoredSample``). The call reads no content."""
        items = [
            item
            for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT)
            for item in self.data.read_many(
                self.owner, list(self.data.uses.splits(self.owner, self.scenario, batch)), content=False
            )
            if item.kind == "trajectory"
        ]
        groups: dict[str, str] = {}
        for item in sorted(items, key=lambda item: item.sequence):
            group = item.metadata.get("group_id")
            if group is None and self.own_origin(item) is not None:
                group = item.metadata.get("group")
            if group is not None:
                groups[item.item_id] = group
        return groups

    def identity_digest(self, sample_ids: Sequence[str]) -> str:
        """A SHA-256 over the identity of each item of ``sample_ids`` that the scenario uses, in the order of
        ``read``: its ID, the digest of its content, the split of its use, and its metadata.

        The call reads no content, so it costs a query for each batch and holds no sample. ``read`` gives equal
        samples for two calls that give one digest, because it reads only these values and the content that the
        content digest stands for. A caller can then reuse what it built from an earlier ``read``
        (``reef.control.trainers.request_job_data``).
        """
        identities: list[tuple[int, str]] = []
        for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT):
            splits = self.data.uses.splits(self.owner, self.scenario, batch)
            for item in self.data.read_many(self.owner, list(splits), content=False):
                split = "train" if "train" in splits[item.item_id] else "eval"
                metadata = json.dumps(item.metadata, sort_keys=True, separators=(",", ":"), default=str)
                identities.append((item.sequence, f"{item.item_id}\0{item.digest}\0{split}\0{metadata}"))
        identities.sort()
        digest = hashlib.sha256()
        for _, identity in identities:
            digest.update(identity.encode())
            digest.update(b"\0\0")
        return digest.hexdigest()

    def stored(self, uses: Sequence[ItemUse]) -> tuple[StoredSample, ...]:
        """The samples of the uses ``uses`` that are trajectories or tasks, with their train counts."""
        samples = [use for use in uses if use.item.kind in SAMPLE_KINDS]
        counts = self.state.train_counts([use.item.item_id for use in samples])
        return tuple(self.stored_sample(use, counts.get(use.item.item_id, {})) for use in samples)

    def stored_sample(self, use: ItemUse, train_counts: Mapping[str, int]) -> StoredSample:
        """The sample of the use ``use``. An item that a trainer of this scenario made trains for that trainer,
        with its group, its sample's group and records, and, for a task, its sample's metadata."""
        item, split = use.item, cast(SplitName, use.split)
        own = self.own_origin(item)
        records = () if own is None else tuple(own["records"])
        sample: TrajectorySample | TaskSample
        if item.kind == "trajectory":
            if item.content is None:
                raise ValueError(f"trajectory item {item.item_id!r} has no content")
            sample = TrajectorySample(
                item.content, group_id=item.metadata.get("group_id"), source_agent_record_ids=records
            )
        else:
            name = {"name": item.item_id, "files_digest": item.digest, "split": split}
            metadata = {"task": name} if own is None else item.metadata["task_metadata"]
            sample = TaskSample(
                self.data.task_path(item),
                source_agent_record_ids=records,
                metadata=metadata,
                files=self.data.item_task_files(item),
            )
        component = None if own is None else own["component"]
        group = None if own is None else item.metadata.get("group")
        stale = own is not None and item.metadata.get(STALE_KEY) is True
        return StoredSample(
            use.sequence, item.item_id, split, sample, train_counts, component, group, use.held_set, stale
        )

    def listed_imported_tasks(self) -> tuple[ListedSample, ...]:
        """The tasks that the scenario uses and that no trainer of it made, in use order. It reads no task files, so a
        listing of many tasks does not wait for a remote task file store."""
        found: list[ListedSample] = []
        after_sequence = 0
        while page := self.listing(after_sequence=after_sequence, limit=MAX_QUERY_LIMIT, kind="task"):
            found.extend(listed for listed in page if listed.component is None)
            after_sequence = page[-1].sequence
        return tuple(found)


def memory_samples(scenario: str, store: DataStore) -> SampleStore:
    """The sample store of ``scenario`` for a trainer without a scenario session: the samples go to ``store``, a data
    store of this process (``reef.control.trainers.memory_store.memory_data_store``), with the scenario as their
    owner, and the training state stays in memory."""
    return SampleStore(store, scenario, scenario, MemoryTrainingState())


@dataclass(frozen=True)
class TrainerSamples:
    """The samples of a scenario as one trainer reads them.

    Values: ``store`` is the scenario's ``SampleStore``. ``trainer`` is the trainer's ``train_counts`` key: the
    component that its commits name, or ``""`` for the only trainer of a scenario.

    Purpose: ``SampleStore.for_trainer`` makes it, and the trainer's ``RequestJobData`` reads the samples that a
    training request names.
    """

    store: SampleStore
    trainer: str

    def read(self, sample_ids: Sequence[str]) -> tuple[StoredSample, ...]:
        return self.store.read(sample_ids)

    def listed(self, sample_ids: Sequence[str]) -> tuple[ListedSample, ...]:
        return self.store.listed(sample_ids)

    def training_groups(self, sample_ids: Sequence[str]) -> dict[str, str]:
        return self.store.training_groups(sample_ids)

    def identity_digest(self, sample_ids: Sequence[str]) -> str:
        return self.store.identity_digest(sample_ids)

    @property
    def data(self) -> DataStore:
        """The deployment's data store, which keeps the job data directory of each training job."""
        return self.store.data


__all__ = [
    "CONSUMED_SAMPLE_PREFIX",
    "STALE_KEY",
    "ListedSample",
    "MemoryTrainingState",
    "SampleStore",
    "StoredSample",
    "TrainerSamples",
    "TrainingState",
    "consumed_sample_id",
    "memory_samples",
]

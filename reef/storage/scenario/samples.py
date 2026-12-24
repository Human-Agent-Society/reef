"""The training samples of a scenario, and its training state (RFC #1028, RFC #1140).

Every training sample is an item of the deployment's data store: an uploaded trajectory, an imported Harbor task,
or a trajectory or task that a trainer's stage made. A scenario trains on the items of its owner that it uses (their
``scenarios`` metadata), in the order that the uses began (``ItemUses.page``). An item that a stage of the
scenario made names that stage's trainer in its ``origin``. Every other item is an upload or an imported task, which
every trainer of the scenario reads.

The scenario storage keeps only the training state (``TrainingState``): for each item and trainer, the number of
committed jobs that trained it, and for each trainer the records that its stages consumed. A commit lists the samples
that its job data consumed (``consumed_sample_id``), and the commit history counts them for the commit's trainer in
the commit's transaction. An ``eval`` task never trains: an evaluation runs it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from typing import Any, cast

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import SAMPLE_KINDS, Sample, SampleKind, TaskSample, TrajectorySample
from reef.storage.data.items import ItemConflictError, ItemUse, NewItem, StoredItem
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import SplitName

#: Marks the ID of a consumed sample in a commit, so that it cannot be a record ID.
CONSUMED_SAMPLE_PREFIX = "sample:"
#: The prefix of a record ID in a ``TrainingState`` that a stage ended and no commit named when it was stored.
ENDED_RECORD_PREFIX = "ended:"
#: The prefix of the ``TrainingState`` key under which a trainer stores the served states that it judged
#: a trainer's samples against (``TrainerSamples.write_judged``).
JUDGED_KEY_PREFIX = "judged:"
#: The metadata key with which a trainer marks a sample that a stage made as stale.
STALE_KEY = "stale"


def consumed_sample_id(sample_id: str) -> str:
    """Return the ID that a commit lists for a consumed sample."""
    return f"{CONSUMED_SAMPLE_PREFIX}{sample_id}"


def record_samples_key(scenario: str) -> str:
    """The source key (``StoredSet.source_key``) of the trajectory set of the trajectory samples that the stages of
    ``scenario`` made from its records. Before RFC #2047 it was the set's name."""
    return f"samples:{scenario}"


def record_samples_set(data: DataStore, owner: str, scenario: str) -> str:
    """The name of the trajectory set of the trajectory samples that the stages of ``scenario`` of ``owner`` made
    from its records: the stored set with the source key ``record_samples_key(scenario)``, which the call makes
    when the owner has none.

    A new set gets a UUID as its name, and ``source`` in its attributes: ``{kind: "record_samples", scenario}``. The
    set of a scenario from before RFC #2047 has the key as its name; the data store's upgrade gave it the key
    (``CurrentNames``).
    """
    key = record_samples_key(scenario)
    found = data.stored_sets.read(owner, "trajectory_set", source_key=key)
    if found:
        return found[0].name
    attributes = {"source": {"kind": "record_samples", "scenario": scenario}}
    return data.stored_sets.create(owner, "trajectory_set", source_key=key, attributes=attributes)[0].name


def stage_item_id(scenario: str, name: str) -> str:
    """The item ID of the sample that a stage of ``scenario`` made under ``name``. It holds no ``/``, so a task item
    can have a directory of that name."""
    return f"{scenario}.{name}".replace("/", ".")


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
    ``consumed_sample_id(sample_id)``. ``component`` is the trainer whose stage made the item, or None for an upload
    or an imported task. ``group`` is None or the name that the samples of one stage unit share, so that they train
    together. ``stale`` is True when ``component`` is not None and its trainer marked the item stale
    (``TrainerSamples.mark_stale``); else False.

    Purpose: ``SampleStore`` makes it. A trainer's pipeline reads it, and the listings and evaluations too.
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

    def train_count(self, trainer: str) -> int:
        """The number of committed jobs of ``trainer`` (a ``train_counts`` key) that held the sample."""
        return self.train_counts.get(trainer, 0)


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


class SampleListing(ABC):
    """The listing of a scenario's stored samples, without their content.

    Operations: ``listing`` returns the samples whose use sequence is above ``after_sequence``, in use order, at most
    ``limit``, only ``kind``'s if given; it changes nothing. Purpose: ``SampleStore`` is one; recipe code in control
    lists a scenario's samples through one that the data service answers (``GET /reef/scenarios/{scenario}/samples``,
    ``reef.storage.scenario.data_service.ServiceSampleListing``) instead of opening the store.
    """

    @abstractmethod
    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        """The listing of the samples after ``after_sequence``, at most ``limit``, only ``kind``'s if given."""


class TrainingState(ABC):
    """The training state of one scenario: what its trainers trained and consumed.

    Values: the train count of each sample ID and trainer, a positive int, and the IDs of the records that each
    trainer's stages consumed. Under the key ``judged:<trainer>`` (``JUDGED_KEY_PREFIX``) in place of a trainer, the
    consumed IDs are ``<commit number> <rule>``: the served histories at which control judged that
    trainer's samples, and the staleness rule of each judgment. The train count of a sample and a trainer is the number of that trainer's commits that
    list the sample (``consumed_sample_id``), so only a commit changes it. A train count stays when its item leaves
    the scenario, so an item that comes back keeps it.

    Purpose: the scenario storage keeps it with the scenario's commits. ``SampleStore`` reads it.
    """

    @abstractmethod
    def train_counts(self, sample_ids: Sequence[str]) -> dict[str, dict[str, int]]:
        """The train counts of each ID of ``sample_ids`` that has one, by trainer."""

    @abstractmethod
    def consumed_record_ids(self, trainer: str, *, prefix: str | None = None) -> frozenset[str]:
        """The records that the stages of ``trainer`` consumed; when ``prefix`` is given, only IDs starting with it."""

    def consumed_record_ids_after(self, trainer: str, *, after_sequence: int = 0) -> tuple[frozenset[str], int]:
        """Return ``(record_ids, next_sequence)`` for records consumed by ``trainer`` after ``after_sequence``."""
        return self.consumed_record_ids(trainer), after_sequence

    @abstractmethod
    def consume_records(self, trainer: str, record_ids: Sequence[str]) -> None:
        """Mark ``record_ids`` consumed by the stages of ``trainer``; a consumed ID stays consumed."""


class MemoryTrainingState(TrainingState):
    """A training state in process memory, for a trainer without a scenario session. It has no commit history, so no
    train count changes."""

    def __init__(self) -> None:
        self.consumed: dict[str, set[str]] = {}
        self._sequence = 0
        self._log: dict[str, list[tuple[int, str]]] = {}

    def train_counts(self, sample_ids: Sequence[str]) -> dict[str, dict[str, int]]:
        return {}

    def consumed_record_ids(self, trainer: str, *, prefix: str | None = None) -> frozenset[str]:
        values = self.consumed.get(trainer, ())
        if prefix is None:
            return frozenset(values)
        return frozenset(record_id for record_id in values if record_id.startswith(prefix))

    def consumed_record_ids_after(self, trainer: str, *, after_sequence: int = 0) -> tuple[frozenset[str], int]:
        if after_sequence <= 0:
            entries = self._log.get(trainer, ())
            latest = entries[-1][0] if entries else 0
            return self.consumed_record_ids(trainer), latest
        entries = self._log.get(trainer, ())
        latest = max(after_sequence, entries[-1][0]) if entries else after_sequence
        return frozenset(record_id for sequence, record_id in entries if sequence > after_sequence), latest

    def consume_records(self, trainer: str, record_ids: Sequence[str]) -> None:
        seen = self.consumed.setdefault(trainer, set())
        log = self._log.setdefault(trainer, [])
        for record_id in dict.fromkeys(record_ids):
            if record_id not in seen:
                seen.add(record_id)
                self._sequence += 1
                log.append((self._sequence, record_id))


@dataclass(frozen=True)
class SampleStore(SampleListing):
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
        """The samples of the scenario as ``trainer``, a ``train_counts`` key, reads and writes them."""
        return TrainerSamples(self, trainer)

    def page(
        self,
        *,
        after_sequence: int = 0,
        limit: int = 256,
        kind: SampleKind | None = None,
        trainer: str | None = None,
    ) -> tuple[StoredSample, ...]:
        """The samples whose use sequence is above ``after_sequence``, in use order, at most ``limit``; only
        ``kind``'s if given. With ``trainer``, only the samples that it reads: its own, and the uploads and imported
        tasks. A page is empty only after the last such sample."""
        # The store filters by kind: a scenario can use many record items before its first sample.
        kinds = SAMPLE_KINDS if kind is None else (kind,)
        defer_content = trainer is not None or kind == "task"
        while uses := self.data.uses.page(
            self.owner,
            self.scenario,
            kinds=kinds,
            after=after_sequence,
            limit=min(limit, MAX_QUERY_LIMIT),
            content=not defer_content,
        ):
            if trainer is None:
                matched = list(uses)
            else:
                matched = [
                    use
                    for use in uses
                    if (origin := self.own_origin(use.item)) is None or origin["component"] == trainer
                ]
            if matched:
                if defer_content:
                    trajectory_ids = [use.item.item_id for use in matched if use.item.kind == "trajectory"]
                    if trajectory_ids:
                        hydrated_by_id: dict[str, StoredItem] = {}
                        for batch in batched(dict.fromkeys(trajectory_ids), MAX_QUERY_LIMIT):
                            for item in self.data.read_many(self.owner, list(batch), content=True):
                                hydrated_by_id[item.item_id] = item
                        hydrated_matched: list[ItemUse] = []
                        for use in matched:
                            if use.item.kind != "trajectory":
                                hydrated_matched.append(use)
                            else:
                                hydrated = hydrated_by_id.get(use.item.item_id)
                                if (
                                    hydrated is not None
                                    and hydrated.sequence == use.item.sequence
                                    # A replaced trajectory keeps its sequence, and comes again under its new use.
                                    and hydrated.digest == use.item.digest
                                ):
                                    hydrated_matched.append(ItemUse(use.sequence, hydrated, use.split, use.held_set))
                        matched = hydrated_matched
                if matched:
                    return self.stored(matched)
            after_sequence = uses[-1].sequence
        return ()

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
        """Whether a trainer with the key ``""`` consumed records of the scenario, or made samples that the scenario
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
        """The origin of ``item`` when a stage of this scenario made it, else None."""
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

    def identity_digest(self, sample_ids: Sequence[str]) -> str:
        """A SHA-256 over the identity of each item of ``sample_ids`` that the scenario uses, in the order of
        ``read``: its ID, the digest of its content, the split of its use, and its metadata.

        The call reads no content, so it costs a query for each batch and holds no sample. ``read`` gives equal
        samples for two calls that give one digest, because it reads only these values and the content that the
        content digest stands for. A caller can then reuse what it built from an earlier ``read``
        (``reef.control.trainers.pipeline``).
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
        """The sample of the use ``use``. An item that a stage of this scenario made trains for that stage's trainer,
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

    def imported_tasks(self, split: SplitName | None = None) -> tuple[StoredSample, ...]:
        """Every task that the scenario uses and that no stage of it made, in use order; only ``split``'s if given."""
        found: list[StoredSample] = []
        after_sequence = 0
        while uses := self.data.uses.page(
            self.owner, self.scenario, kinds=("task",), after=after_sequence, limit=MAX_QUERY_LIMIT, content=False
        ):
            matched = [use for use in uses if self.own_origin(use.item) is None and split in (None, use.split)]
            if matched:
                found.extend(self.stored(matched))
            after_sequence = uses[-1].sequence
        return tuple(found)

    def listed_imported_tasks(self) -> tuple[ListedSample, ...]:
        """The listing of ``imported_tasks()``: the same tasks in the same order. It reads no task files, so a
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
    """The samples of a scenario as one trainer reads and writes them.

    Values: ``store`` is the scenario's ``SampleStore``. ``trainer`` is the trainer's ``train_counts`` key: the
    component that its commits name, or ``""`` for the only trainer of a scenario.

    Purpose: ``SampleStore.for_trainer`` makes it. The trainer's pipeline (``PipelineContext.samples``) and its stages
    read the samples that the trainer trains on, save the samples that its stages make, end the use of the ones that
    should no longer train, and read the records that they consumed.
    """

    store: SampleStore
    trainer: str

    def page(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[StoredSample, ...]:
        """The samples that the trainer reads: its own, and the uploads and imported tasks (``SampleStore.page``)."""
        return self.store.page(after_sequence=after_sequence, limit=limit, kind=kind, trainer=self.trainer)

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        """The listings of the samples that the trainer reads, without content: its own, and the uploads and imported
        tasks (``SampleStore.listing``)."""
        while listed := self.store.listing(
            after_sequence=after_sequence, limit=min(limit, MAX_QUERY_LIMIT), kind=kind
        ):
            found = tuple(entry for entry in listed if entry.component in (None, self.trainer))
            if found:
                return found
            after_sequence = listed[-1].sequence
        return ()

    def read(self, sample_ids: Sequence[str]) -> tuple[StoredSample, ...]:
        return self.store.read(sample_ids)

    def listed(self, sample_ids: Sequence[str]) -> tuple[ListedSample, ...]:
        return self.store.listed(sample_ids)

    def identity_digest(self, sample_ids: Sequence[str]) -> str:
        return self.store.identity_digest(sample_ids)

    @property
    def data(self) -> DataStore:
        """The deployment's data store, which keeps the job data directory of each training job."""
        return self.store.data

    def imported_tasks(self, split: SplitName | None = None) -> tuple[StoredSample, ...]:
        return self.store.imported_tasks(split)

    def write_record_samples(
        self,
        group: str | None,
        record_ids: Sequence[str],
        samples: Sequence[tuple[str, Sample]],
        *,
        lineage: Mapping[str, str] | None = None,
        stale: bool = False,
    ) -> int:
        """Save the samples that the stages of ``trainer`` made from ``record_ids`` as items that the scenario uses,
        then mark the records consumed; return the number of new items. ``lineage`` adds top-level metadata that
        names the sample processing tasks of the samples (``TrainingPipeline.lineage``), so a query by group finds
        them. With ``stale``, the samples are stored with the stale mark (``mark_stale``).

        The sample named ``name`` is the item ``stage_item_id(scenario, name)``. A trajectory sample is in the
        trajectory set ``record_samples_set`` of the scenario. An item that exists stays as it is,
        so a stage that makes a sample again, after a restart, changes nothing. ``record_ids`` is empty for samples
        that a stage made from no record set.

        The items get their sequences in the order of ``samples``. Reads and creates go in lists of at most
        ``MAX_QUERY_LIMIT`` items, and one ``create`` saves each run of trajectory samples between two task
        samples, so the number of store calls does not grow with the number of trajectory samples.
        """
        store, trainer = self.store, self.trainer
        named = [(stage_item_id(store.scenario, name), sample) for name, sample in samples]
        # Reads without content, in bounded lists, find the samples that exist.
        item_ids = [item_id for item_id, _ in named]
        existing = {
            item.item_id
            for batch in batched(item_ids, MAX_QUERY_LIMIT)
            for item in store.data.read_many(store.owner, list(batch), content=False)
        }

        def _created(items: list[NewItem]) -> int:
            """Create ``items`` in one call and return how many are new. When another process made one of them
            first, with other content, its item wins: the others are then created one by one."""
            try:
                store.data.create(store.owner, items)
                return len(items)
            except ItemConflictError:
                if len(items) == 1:
                    return 0
                return sum(_created([item]) for item in items)

        new = 0
        # The trajectory samples between two task samples go to the store in one call, so the items keep the order
        # of ``samples`` and a stage's samples cost one transaction, not one for each sample.
        trajectories: list[NewItem] = []
        samples_set: str | None = None
        for item_id, sample in named:
            if item_id in existing:
                continue
            # A name that ``samples`` gives twice is one item: the first one.
            existing.add(item_id)
            origin = {
                "scenario": store.scenario,
                "component": trainer,
                "records": list(sample.source_agent_record_ids),
            }
            metadata = {
                "scenarios": {store.scenario: "train"},
                "origin": origin,
                **({"group": group} if group is not None else {}),
                **({STALE_KEY: True} if stale else {}),
                **(lineage or {}),
            }
            if isinstance(sample, TrajectorySample):
                group_id = {} if sample.group_id is None else {"group_id": sample.group_id}
                if samples_set is None:
                    samples_set = record_samples_set(store.data, store.owner, store.scenario)
                in_set = {"trajectory_sets": [samples_set]}
                trajectories.append(
                    NewItem(item_id, dict(sample.trajectory), {"kind": "trajectory", **metadata, **group_id, **in_set})
                )
            else:
                if trajectories:
                    for chunk in batched(trajectories, MAX_QUERY_LIMIT):
                        new += _created(list(chunk))
                    trajectories = []
                with tempfile.TemporaryDirectory(prefix="reef-stage-task-") as directory:
                    task = shutil.copytree(sample.task_path, Path(directory) / item_id)
                    task_metadata = {"kind": "task", **metadata, "task_metadata": dict(sample.metadata)}
                    new += _created([NewItem(item_id, task, task_metadata)])
        if trajectories:
            for chunk in batched(trajectories, MAX_QUERY_LIMIT):
                new += _created(list(chunk))
        store.state.consume_records(trainer, record_ids)
        return new

    def delete_samples(self, sample_ids: Sequence[str]) -> None:
        """End the scenario's use of the samples ``sample_ids`` that the stages of ``trainer`` made, so that no later
        job takes them. The items stay in the data store with their train counts. An ID that the scenario does not
        use changes nothing. Raise ``ValueError``, and change nothing, for a sample that the stages of ``trainer`` did
        not make: an upload, an imported task, or another trainer's sample."""
        store = self.store
        items: list[StoredItem] = []
        for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT):
            items.extend(
                item
                for item in store.data.read_many(store.owner, list(batch), content=False)
                if store.scenario in item.scenarios
            )
        others = sorted(
            item.item_id
            for item in items
            if (origin := store.own_origin(item)) is None or origin["component"] != self.trainer
        )
        if others:
            raise ValueError(f"the stages of trainer {self.trainer!r} did not make the samples {others}")
        if items:
            # One update, so that no job takes a part of the samples when it fails.
            store.data.update(store.owner, [item.item_id for item in items], {"scenarios": {store.scenario: None}})

    def consumed_record_ids(self) -> frozenset[str]:
        """The records that the stages of ``trainer`` consumed."""
        return frozenset(
            record_id
            for record_id in self.store.state.consumed_record_ids(self.trainer)
            if not record_id.startswith(ENDED_RECORD_PREFIX)
        )

    def consumed_record_ids_after(self, *, after_sequence: int = 0) -> tuple[frozenset[str], int]:
        """Return ``(record_ids, next_sequence)`` for records consumed by ``trainer`` after ``after_sequence``."""
        record_ids, next_sequence = self.store.state.consumed_record_ids_after(
            self.trainer, after_sequence=after_sequence
        )
        return (
            frozenset(record_id for record_id in record_ids if not record_id.startswith(ENDED_RECORD_PREFIX)),
            next_sequence,
        )

    def end_records(self, record_ids: Iterable[str]) -> None:
        """Store that the stages of ``trainer`` ended ``record_ids``, for its next commit to name.

        An ended record is not consumed until a commit names it: a restart before that commit reads it again, so a
        stage rebuilds what it decided about the record.
        """
        self.store.state.consume_records(
            self.trainer, [f"{ENDED_RECORD_PREFIX}{record_id}" for record_id in sorted(record_ids)]
        )

    def mark_stale(self, sample_ids: Sequence[str]) -> None:
        """Mark ``sample_ids``, samples that the stages of ``trainer`` made, stale: the item's metadata ``stale`` is
        true. No automatic job takes such a sample; a training request can still name it. The mark stays, so a
        restart reads the same decision."""
        for batch in batched(dict.fromkeys(sample_ids), MAX_QUERY_LIMIT):
            self.store.data.update(self.store.owner, list(batch), {STALE_KEY: True})

    def judged_commit(self, rule: str) -> int:
        """The newest ``ServedArtifacts.commit_number`` at which control judged the samples of
        ``trainer`` under the staleness rule ``rule``, or -1 before the first such judgment. The training state keeps
        rows only, ``<commit number> <rule>``: one for each judgment, and the largest commit number of ``rule``
        counts, so a row written twice or out of order changes nothing."""
        judged = self.store.state.consumed_record_ids(f"{JUDGED_KEY_PREFIX}{self.trainer}")
        return max(
            (int(row.split(" ", 1)[0]) for row in judged if row.split(" ", 1)[1:] == [rule]),
            default=-1,
        )

    def write_judged(self, commit_number: int, rule: str) -> None:
        """Store that control judged the samples of ``trainer`` at the served history of
        ``commit_number`` under the staleness rule ``rule``, a string without spaces."""
        if " " in rule:
            raise ValueError("a staleness rule has no spaces")
        self.store.state.consume_records(f"{JUDGED_KEY_PREFIX}{self.trainer}", [f"{commit_number} {rule}"])

    def ended_record_ids(self) -> frozenset[str]:
        """The records that the stages of ``trainer`` ended (``end_records``), whether a commit names them or not."""
        return frozenset(
            record_id.removeprefix(ENDED_RECORD_PREFIX)
            for record_id in self.store.state.consumed_record_ids(self.trainer, prefix=ENDED_RECORD_PREFIX)
        )


__all__ = [
    "CONSUMED_SAMPLE_PREFIX",
    "JUDGED_KEY_PREFIX",
    "STALE_KEY",
    "ListedSample",
    "MemoryTrainingState",
    "SampleListing",
    "SampleStore",
    "StoredSample",
    "TrainerSamples",
    "TrainingState",
    "consumed_sample_id",
    "memory_samples",
    "stage_item_id",
]

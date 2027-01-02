"""The sets of the data store: a stored set of items (``StoredSet``, RFC #2047) and a scenario's hold of a set
(``ScenarioHold``, RFC #1420), with their checks.

A benchmark is a set of task items, and a trajectory set is a set of trajectory items (``HOLD_ITEM_KINDS``). An item
lists its sets in its metadata (``SET_KEYS``). A scenario can also hold a collection of benchmarks (``HOLD_KINDS``,
RFC #2658): it then holds each benchmark that the collection has, now and after a change to the collection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.errors import MissingResourceError, RequestStatusError, ResourceConflictError
from reef.core.work.data import INSTANCE_ID_PATTERN, ItemKind, check_set_instances
from reef.protocol.base import canonical_json
from reef.storage.data.tasks import SPLIT_NAMES


class SetNotFoundError(MissingResourceError):
    """A set name of a kind that the owner has no stored set for (``StoredSet``).

    Its code is ``set_not_found``.
    """

    code = "set_not_found"


class SetRevisionConflictError(RequestStatusError):
    """A stored set is absent or its validator does not match the caller's precondition (HTTP 412).

    Its code is ``precondition_failed``, its status is 412, and it is not retryable: the caller reads the set again
    before sending another change.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="precondition_failed", status=412, retryable=False)


class HoldPreconditionError(RequestStatusError):
    """A scenario hold is absent or its generation does not match the caller's precondition (HTTP 412).

    Its code is ``precondition_failed``, its status is 412, and it is not retryable: the caller reads the hold again
    before sending another release.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="precondition_failed", status=412, retryable=False)


class SetInUseError(ResourceConflictError):
    """A set cannot be deleted because items, restorable deleted items, holds, collections, or a Reef workflow
    still use it (HTTP 409).

    Its code is ``set_in_use``, and it is not retryable. Remove items, purge restorable deleted items, and remove
    holds and collection references before retrying the delete. Stored sets with a source key prefix in
    ``PROTECTED_SOURCE_KEY_PREFIXES`` cannot be deleted.
    """

    code = "set_in_use"


#: The kinds of sets that a scenario holds, each with the kind of its items: a benchmark is a set of tasks, and a
#: trajectory set is a set of trajectories.
HOLD_ITEM_KINDS: Mapping[str, ItemKind] = {"benchmark": "task", "trajectory_set": "trajectory"}


#: The kinds of holds of a scenario: a set of ``HOLD_ITEM_KINDS``, or a collection, which holds each benchmark that
#: it has (``collection_benchmarks``) for as long as it has the benchmark.
HOLD_KINDS: tuple[str, ...] = (*HOLD_ITEM_KINDS, "collection")


#: The metadata key of an item that lists the sets of each kind that the item is in (``check_set_names``): the
#: benchmarks of a task, and the trajectory sets of a trajectory. An item can be in many sets of its kind.
SET_KEYS: Mapping[str, str] = {"benchmark": "benchmarks", "trajectory_set": "trajectory_sets"}


#: The most bytes of the canonical JSON of the attributes of a stored set.
MAX_SET_ATTRIBUTES_BYTES = 16384


#: Source key prefix for stored sets that record a completed recipe round action.
RECIPE_ROUND_SOURCE_KEY_PREFIX = "recipe-round:"


#: Source key prefix for stored sets written by scored rollout processing runs (``ScoredRolloutProcessor``).
RECIPE_RUN_SOURCE_KEY_PREFIX = "recipe-run:"


#: Source key prefixes of Reef-managed stored sets that cannot be deleted: completed recipe round actions
#: (``recipe-round:``), scored rollout processing runs (``recipe-run:``), and the set of the samples that an older Reef
#: made from a scenario's records (``samples:<scenario>``).
PROTECTED_SOURCE_KEY_PREFIXES: tuple[str, ...] = (
    RECIPE_ROUND_SOURCE_KEY_PREFIX,
    RECIPE_RUN_SOURCE_KEY_PREFIX,
    "samples:",
)


def check_set_attributes(attributes: object) -> dict[str, Any]:
    """Return ``attributes`` as a dict if it is the attributes of a ``StoredSet``: a JSON object of at most
    ``MAX_SET_ATTRIBUTES_BYTES`` bytes as canonical JSON, whose ``title``, when present, is a non-empty string, and
    whose ``source``, when present, is an object with a non-empty string ``kind``. Raise ``ValueError`` otherwise."""
    if not isinstance(attributes, Mapping) or not all(isinstance(key, str) for key in attributes):
        raise ValueError("a set's attributes are a JSON object")
    checked = dict(attributes)
    try:
        size = len(canonical_json(checked).encode("utf-8"))
    except (TypeError, ValueError) as error:
        raise ValueError("a set's attributes are a JSON object") from error
    if size > MAX_SET_ATTRIBUTES_BYTES:
        raise ValueError(f"a set's attributes have at most {MAX_SET_ATTRIBUTES_BYTES} bytes as JSON")
    title = checked.get("title")
    if "title" in checked and (not isinstance(title, str) or not title):
        raise ValueError("attributes.title is a non-empty string")
    source = checked.get("source")
    if "source" in checked and (
        not isinstance(source, Mapping) or not isinstance(source.get("kind"), str) or not source["kind"]
    ):
        raise ValueError("attributes.source is an object with a non-empty string kind")
    return checked


def check_set_key(kind: object, name: object, source_key: object) -> None:
    """Raise ``ValueError`` unless ``kind`` is a key of ``HOLD_ITEM_KINDS``, and ``name`` and ``source_key`` are each
    None or a non-empty string."""
    if kind not in HOLD_ITEM_KINDS:
        raise ValueError(f"a set's kind is one of {', '.join(HOLD_ITEM_KINDS)}")
    for label, value in (("name", name), ("source_key", source_key)):
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"a set's {label} is a non-empty string")


def check_expected_version(expected_revision: object, expected_instance_id: object = None) -> None:
    """Raise ``ValueError`` unless ``expected_revision`` is None or a positive int and ``expected_instance_id`` is
    None or matches ``INSTANCE_ID_PATTERN`` while ``expected_revision`` is given."""
    if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
        raise ValueError("a set's expected_revision is a positive int or None")
    if expected_instance_id is not None:
        if expected_revision is None:
            raise ValueError("a set's expected_instance_id requires expected_revision")
        if not isinstance(expected_instance_id, str) or not INSTANCE_ID_PATTERN.fullmatch(expected_instance_id):
            raise ValueError("a set's expected_instance_id matches ^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class StoredSet:
    """A set of items as a stored object of the data store (RFC #2047): a benchmark or a trajectory set that exists
    apart from its items and from where they come.

    Values: ``kind`` is ``benchmark`` or ``trajectory_set`` (``HOLD_ITEM_KINDS``). ``name`` is a non-empty string, the
    set's ID: the string in ``benchmarks`` or ``trajectory_sets`` of the metadata of each of its items
    (``held_sets``). The store gives a new set a UUID as its name unless the caller gives one, so the name says
    nothing about the set's source. ``source_key`` is None or a non-empty string that names the one thing that the
    set is for; an owner has at most one set of a kind with a given ``source_key``. ``attributes`` is a JSON object
    (``check_set_attributes``): ``title`` is the set's shown name, ``source`` says where its items come from, and
    Reef reads no other key. ``created_at`` is the time of the create, in seconds since the epoch. ``revision`` is a
    positive int (``type(revision) is int and revision >= 1``): it starts at 1 on create and increases by 1 on each
    accepted update. ``instance_id`` is a string matching ``INSTANCE_ID_PATTERN`` that identifies one created row
    incarnation so a recreated set with the same name never matches a prior validator; it defaults to ``"1"`` for
    in-memory construction and existing callers. ``etag`` returns ``f'"{self.instance_id}:{self.revision}"'``.

    A set can have no item. A set of items that no create made has no ``StoredSet``: it is only the name in the
    metadata of its items, as before RFC #2047.

    Purpose: ``StoredSets.create``, ``StoredSets.read`` and ``StoredSets.update`` return it. A writer
    finds the set of a source with ``source_key`` and builds no name, and a reader gets the source from
    ``attributes`` and parses no name.
    """

    kind: str
    name: str
    source_key: str | None
    attributes: Mapping[str, Any]
    created_at: float
    revision: int = 1
    instance_id: str = "1"

    def __post_init__(self) -> None:
        check_set_key(self.kind, self.name, self.source_key)
        if self.name is None:
            raise ValueError("a set's name is a non-empty string")
        check_set_attributes(self.attributes)
        if isinstance(self.created_at, bool) or not isinstance(self.created_at, int | float):
            raise ValueError("a set's created_at is a number of seconds")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("a set's revision is a positive int")
        if not isinstance(self.instance_id, str) or not INSTANCE_ID_PATTERN.fullmatch(self.instance_id):
            raise ValueError("a set's instance_id matches ^[A-Za-z0-9_-]+$")

    @property
    def etag(self) -> str:
        """The strong quoted HTTP validator binding ``instance_id`` and ``revision``."""
        return f'"{self.instance_id}:{self.revision}"'

    def to_json(self) -> dict[str, Any]:
        """``{kind, name, source_key, attributes, created_at, revision, instance_id}``."""
        return {
            "kind": self.kind,
            "name": self.name,
            "source_key": self.source_key,
            "attributes": dict(self.attributes),
            "created_at": self.created_at,
            "revision": self.revision,
            "instance_id": self.instance_id,
        }


@dataclass(frozen=True)
class ListedSet:
    """One set of the set listing (``DataStore.sets``): a set that has an item, or a stored set, or both.

    Values: ``kind`` is a key of ``HOLD_ITEM_KINDS`` and ``name`` a non-empty string, the set's name. ``item_count`` is
    a non-negative int, the number of the set's items that the listing counts. When it is at least 1,
    ``first_sequence`` and ``last_sequence`` are the smallest and the largest sequence of these items, positive ints
    with ``first_sequence <= last_sequence``, and ``metadata`` is the metadata of the item at ``first_sequence``. When
    it is 0, the three are None, and ``stored`` is not None: only a stored set can have no item. ``stored`` is the
    set's ``StoredSet``, of the same kind and name, or None for a set that only the metadata of its items names.

    Purpose: ``DataStore.sets`` returns it, and the set listing route gives it to a client, so that a client sees
    each set of a kind in one listing, also a stored set without an item.
    """

    kind: str
    name: str
    item_count: int
    first_sequence: int | None
    last_sequence: int | None
    metadata: Mapping[str, Any] | None
    stored: StoredSet | None

    def __post_init__(self) -> None:
        check_set_key(self.kind, self.name, None)
        if not isinstance(self.name, str):
            raise ValueError("a set's name is a non-empty string")
        if isinstance(self.item_count, bool) or not isinstance(self.item_count, int) or self.item_count < 0:
            raise ValueError("a listed set's item_count is a non-negative int")
        if self.stored is not None and (self.stored.kind, self.stored.name) != (self.kind, self.name):
            raise ValueError("a listed set and its stored set have one kind and one name")
        if self.item_count == 0:
            if (self.first_sequence, self.last_sequence, self.metadata) != (None, None, None):
                raise ValueError("a listed set without an item has no sequences and no metadata")
            if self.stored is None:
                raise ValueError("a listed set without an item is a stored set")
            return
        first, last = self.first_sequence, self.last_sequence
        if any(isinstance(number, bool) or not isinstance(number, int) or number < 1 for number in (first, last)):
            raise ValueError("a listed set's first_sequence and last_sequence are positive ints")
        if not isinstance(first, int) or not isinstance(last, int) or first > last:
            raise ValueError("a listed set's first_sequence is at most its last_sequence")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("a listed set with items has the metadata of its first item")

    def to_json(self) -> dict[str, Any]:
        """``{kind, name, item_count, first_sequence, last_sequence, metadata, source_key, attributes, created_at,
        revision, instance_id}``. The last five are those of ``stored``, or null without it."""
        stored = self.stored
        return {
            "kind": self.kind,
            "name": self.name,
            "item_count": self.item_count,
            "first_sequence": self.first_sequence,
            "last_sequence": self.last_sequence,
            "metadata": None if self.metadata is None else dict(self.metadata),
            "source_key": None if stored is None else stored.source_key,
            "attributes": None if stored is None else dict(stored.attributes),
            "created_at": None if stored is None else stored.created_at,
            "revision": None if stored is None else stored.revision,
            "instance_id": None if stored is None else stored.instance_id,
        }


def existing_set(named: StoredSet | None, keyed: StoredSet | None) -> StoredSet | None:
    """The stored set that a create finds: ``named`` has the create's name and ``keyed`` its ``source_key``, each
    None when the owner has no such set. Raise ``ValueError`` when they are two different sets."""
    if named is not None and keyed is not None and named.name != keyed.name:
        raise ValueError(f"the set {named.name!r} and the set of this source_key, {keyed.name!r}, are two sets")
    return named or keyed


def check_expected_instances(
    expected_instance_ids: object, metadata: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, str]]:
    """Return ``expected_instance_ids`` as a dict if it can be the expected instances of a write of items with
    ``metadata`` (RFC #2953): a value that ``check_set_instances`` takes, in which each set of each kind is a set of
    at least one of the items (``held_sets``). Raise ``ValueError`` otherwise. Each item's metadata has a ``kind``,
    and its set keys pass ``check_set_names``."""
    checked = check_set_instances(expected_instance_ids)
    named = {(found[0], name) for value in metadata if (found := held_sets(value)) is not None for name in found[1]}
    for kind, names in sorted(checked.items()):
        for name in sorted(names):
            if (kind, name) not in named:
                raise ValueError(f"set_instances names the {kind} {name!r}, which no item of the write is in")
    return checked


def check_expected_instance_id(kind: str, expected_instance_id: object) -> None:
    """Raise ``ValueError`` unless ``kind`` is a key of ``HOLD_ITEM_KINDS`` and ``expected_instance_id`` is a string
    that matches ``INSTANCE_ID_PATTERN``: the expected instance of a held set (``ScenarioHolds.hold``). A collection
    is not a stored set, so it has no instance."""
    if kind not in HOLD_ITEM_KINDS:
        raise ValueError(f"only a hold of a {' or a '.join(HOLD_ITEM_KINDS)} has an expected set instance")
    if not isinstance(expected_instance_id, str) or not INSTANCE_ID_PATTERN.fullmatch(expected_instance_id):
        raise ValueError(f"a set_instance_id matches {INSTANCE_ID_PATTERN.pattern}")


def check_expected_generation(expected_generation: object) -> str:
    """Return ``expected_generation`` when it is a valid hold generation string matching ``INSTANCE_ID_PATTERN``;
    raise ``ValueError`` otherwise."""
    if not isinstance(expected_generation, str) or not INSTANCE_ID_PATTERN.fullmatch(expected_generation):
        raise ValueError(f"a hold generation matches {INSTANCE_ID_PATTERN.pattern}")
    return expected_generation


def held_sets(metadata: Mapping[str, Any]) -> tuple[str, tuple[str, ...]] | None:
    """The sets that an item with ``metadata`` is in, with their kind (a key of ``HOLD_ITEM_KINDS``): the names under
    the kind's key of ``SET_KEYS``, none when the key is missing. None for an item of a kind that no set has."""
    for set_kind, item_kind in HOLD_ITEM_KINDS.items():
        if metadata["kind"] == item_kind:
            return set_kind, tuple(metadata.get(SET_KEYS[set_kind], ()))
    return None


@dataclass(frozen=True)
class ScenarioHold:
    """A scenario's hold of one set of items (RFC #1420) or of one collection (RFC #2658).

    Values: ``scenario`` and ``name`` are non-empty strings. ``kind`` is one of ``HOLD_KINDS``. For ``benchmark``,
    ``name`` is a benchmark, the task items of the owner whose ``benchmarks`` metadata has it. For
    ``trajectory_set``, it is a trajectory set, the trajectory items whose ``trajectory_sets`` metadata has it. For
    ``collection``, it is a collection of the owner, and the hold holds each benchmark of the collection
    (``collection_benchmarks``) in ``split``. ``split`` is ``train`` or ``eval``, and ``train`` for a trajectory set: a
    trajectory always trains. A scenario can hold one benchmark or collection in both splits, as two holds.
    ``item_count`` is a non-negative int, the number of items of the set when the value was made; for a collection,
    the number of distinct task items of its benchmarks. The scenario uses each of those items in ``split`` through
    their benchmark or trajectory set (``ItemUse.held_set``). The membership is live: an item that joins the set
    later is used too, and so is a benchmark that joins the collection later.

    ``via`` is None or a non-empty string. It is None exactly when the value is a direct hold: a row of the scenario's
    holds. Otherwise ``kind`` is ``benchmark``, and ``via`` is a collection that the scenario holds in ``split`` and
    that has the benchmark ``name`` (``collection_benchmarks``): the hold that gives the scenario the benchmark.

    ``generation`` is the token of a direct hold, which a conditional release names (``ScenarioHolds.release``). It is
    None for a hold with ``via``, and for a direct hold that an older Reef made after the upgrade, until
    ``ScenarioHolds.hold`` holds the same set again and gives it one.

    Purpose: ``ScenarioHolds.hold``, ``ScenarioHolds.of_scenario`` and ``ScenarioHolds.holds_of_set`` return it, and
    the routes of a scenario's benchmarks, trajectory sets and collections and of the holds of a set give it to a
    client.
    """

    scenario: str
    kind: str
    name: str
    split: str
    item_count: int
    via: str | None = None
    generation: str | None = None

    def __post_init__(self) -> None:
        check_hold(self.scenario, self.kind, self.name, self.split)
        if isinstance(self.item_count, bool) or not isinstance(self.item_count, int) or self.item_count < 0:
            raise ValueError("a hold's item_count is a non-negative int")
        if self.via is not None and (not isinstance(self.via, str) or not self.via):
            raise ValueError("a hold's via is None or a non-empty string")
        if self.via is not None and self.kind != "benchmark":
            raise ValueError("only a benchmark hold has a via collection")
        if self.via is not None and self.generation is not None:
            raise ValueError("only a direct hold has a generation")
        if self.generation is not None:
            check_expected_generation(self.generation)

    @property
    def etag(self) -> str | None:
        """The strong quoted HTTP validator for a direct hold generation, or None when absent."""
        return None if self.generation is None else f'"{self.generation}"'

    def to_json(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "kind": self.kind,
            "name": self.name,
            "split": self.split,
            "item_count": self.item_count,
            "via": self.via,
            "generation": self.generation,
        }


def check_held(kind: object, name: object) -> None:
    """Raise ``ValueError`` unless ``kind`` is one of ``HOLD_KINDS`` and ``name`` is a non-empty string: the set or
    collection that a hold can name."""
    if kind not in HOLD_KINDS:
        raise ValueError(f"a hold's kind is one of {', '.join(HOLD_KINDS)}")
    if not isinstance(name, str) or not name:
        raise ValueError("a hold's name is a non-empty string")


def check_hold(scenario: object, kind: object, name: object, split: object = "train") -> None:
    """Raise ``ValueError`` unless the arguments name a hold by a scenario of the set or collection ``name`` of
    ``kind`` in ``split``: a benchmark or a collection in ``train`` or ``eval``, or a trajectory set in ``train``."""
    check_held(kind, name)
    if not isinstance(scenario, str) or not scenario:
        raise ValueError("a hold's scenario is a non-empty string")
    if split not in SPLIT_NAMES:
        raise ValueError(f"a hold's split is one of {', '.join(SPLIT_NAMES)}")
    if kind == "trajectory_set" and split != "train":
        raise ValueError("a hold of a trajectory set is in the train split")


class ScenarioHolds(ABC):
    """The holds of sets and collections by the scenarios of the owners of one data store (``DataStore.holds``).

    A hold writes no item. An invalid owner, scenario, kind, name or split is a ``ValueError`` (``check_hold``).

    The benchmarks that a scenario holds in a split are the union of its benchmark holds in the split and of the
    benchmarks of its collection holds in the split (``collection_benchmarks``). The scenario uses each task of each
    of these benchmarks once through the benchmark, so a benchmark that a scenario holds in two ways gives one use.
    A write of a collection changes the uses of the scenarios that hold it (``TaskCollectionStore.write``).
    """

    @abstractmethod
    def hold(
        self, owner: str, scenario: str, kind: str, name: str, split: str, *, expected_instance_id: str | None = None
    ) -> ScenarioHold:
        """Make ``scenario`` hold the set or collection ``name`` of ``kind`` in ``split``, and return the hold. A
        scenario can hold one benchmark or collection in both splits: the two holds are apart, and a hold that
        exists stays as it is, but gets a ``generation`` if it has none. ``CollectionNotFoundError`` for a collection
        that the owner does not store.

        ``expected_instance_id`` is None, or the ``instance_id`` of the stored set ``name`` that the caller read
        (RFC #2953), which ``check_expected_instance_id`` takes. With it, the store checks the stored set in the
        transaction of the hold, under the lock of the owner's holds: a set that is absent or has another
        ``instance_id`` is a ``SetRevisionConflictError``, and nothing changes. None checks nothing. Control passes
        the keyword only when the caller sent a value, so a store whose ``hold`` lacks it serves the other calls."""

    @abstractmethod
    def release(
        self, owner: str, scenario: str, kind: str, name: str, split: str, *, expected_generation: str | None = None
    ) -> bool:
        """End the hold in ``split`` and the uses that no other hold of the scenario gives, and return True; return
        False on an unconditional release when the scenario does not hold the set or collection in that split.

        ``expected_generation`` is None, or the ``generation`` of the direct hold that the caller read (RFC #3475),
        which ``check_expected_generation`` validates. With it, the store checks the hold row under the lock of the
        owner's holds and the scenario: an absent hold or a hold with another ``generation`` raises
        ``HoldPreconditionError`` and changes nothing. None checks nothing. Control passes the keyword only when the
        caller sent ``If-Match``, so a store whose ``release`` lacks it serves unconditional calls."""

    @abstractmethod
    def of_scenario(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]:
        """The holds of ``scenario``, in the order of their kinds and names."""

    @abstractmethod
    def holders(self, owner: str, kind: str, names: Sequence[str], *, split: str | None = None) -> tuple[str, ...]:
        """The scenarios that hold one of the sets or collections ``names`` of ``kind``, in name order, optionally
        filtered to ``split``. For ``benchmark``, a scenario also holds each benchmark of the collections that it
        holds. A write that changes the items of a set wakes them. Raise ``ValueError`` for an unknown split."""

    @abstractmethod
    def holds_of_set(self, owner: str, kind: str, name: str) -> tuple[ScenarioHold, ...]:
        """The holds of the set or collection ``name`` of ``kind`` by the scenarios of ``owner``, in the order of
        their scenarios, splits and ``via``, a direct hold first.

        Each direct hold of ``name`` gives one value with ``via`` None. For ``benchmark``, each hold of a collection
        that has the benchmark (``collection_benchmarks``) gives one more value, with the held collection as
        ``via``. A collection that has the benchmark through a collection under it counts too. A set or collection
        that no scenario holds, or that ``owner`` does not have, gives no value. ``item_count`` counts the items of
        ``name``. A ``ValueError`` for an invalid owner, kind or name (``check_held``)."""


class StoredSets(ABC):
    """The stored sets of the owners of one data store (``DataStore.stored_sets``, RFC #2047).

    A set needs no item, and no operation writes an item. An invalid owner, kind, name, source key or attributes is a
    ``ValueError`` (``check_set_key``, ``check_set_attributes``).
    """

    @abstractmethod
    def create(
        self,
        owner: str,
        kind: str,
        *,
        name: str | None = None,
        source_key: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredSet, bool]:
        """Make the stored set and return it with True. ``name`` None gives the set a new UUID as its name.

        When the owner has a set of ``kind`` with ``source_key`` already, or with ``name``, the store writes nothing
        and returns that set with False: a create is safe to send again, and the writers of one source get one set.
        A ``name`` and a ``source_key`` that two different sets have are a ``ValueError``.
        """

    @abstractmethod
    def read(
        self, owner: str, kind: str, *, names: Sequence[str] | None = None, source_key: str | None = None
    ) -> tuple[StoredSet, ...]:
        """The stored sets of ``kind`` of ``owner`` in name order: only those in ``names`` when it is given, and only
        the one with ``source_key`` when it is given."""

    @abstractmethod
    def update(
        self,
        owner: str,
        kind: str,
        name: str,
        attributes: Mapping[str, Any],
        *,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
    ) -> StoredSet | None:
        """Replace the attributes of the stored set, increment its ``revision`` by 1, and return it.

        Return None on an unconditional update when the owner has no such stored set. Every accepted update increments
        ``revision`` by 1 and keeps ``instance_id`` unchanged, including when ``attributes`` equal the current
        attributes. Validate ``expected_revision`` and ``expected_instance_id`` with ``check_expected_version``. Check
        that precondition first: raise ``SetRevisionConflictError`` when ``expected_revision`` is given and the
        stored set is absent, its ``revision`` differs from ``expected_revision``, or ``expected_instance_id`` is
        given and differs from ``instance_id``."""

    @abstractmethod
    def delete(
        self,
        owner: str,
        kind: str,
        name: str,
        *,
        expected_revision: int | None = None,
        expected_instance_id: str | None = None,
    ) -> bool:
        """Delete the stored set when it is empty and unreferenced, and return True; return False on an unconditional
        delete when the owner has no stored set, no item, no restorable deleted item, no hold, and no collection
        reference for it.

        Validate ``expected_revision`` and ``expected_instance_id`` with ``check_expected_version``. Check that
        precondition first: raise ``SetRevisionConflictError`` when ``expected_revision`` is given and the stored set
        is absent, its ``revision`` differs from ``expected_revision``, or ``expected_instance_id`` is given and
        differs from ``instance_id``. Raise ``SetInUseError`` when ``source_key`` starts with a prefix in
        ``PROTECTED_SOURCE_KEY_PREFIXES``, items remain in the set, any restorable deleted item still names the set,
        a scenario holds it directly or through a collection, or (for ``benchmark``) a collection names it."""


__all__ = [
    "HOLD_ITEM_KINDS",
    "HOLD_KINDS",
    "MAX_SET_ATTRIBUTES_BYTES",
    "PROTECTED_SOURCE_KEY_PREFIXES",
    "RECIPE_ROUND_SOURCE_KEY_PREFIX",
    "RECIPE_RUN_SOURCE_KEY_PREFIX",
    "SET_KEYS",
    "HoldPreconditionError",
    "ListedSet",
    "ScenarioHold",
    "ScenarioHolds",
    "SetInUseError",
    "SetNotFoundError",
    "SetRevisionConflictError",
    "StoredSet",
    "StoredSets",
    "check_expected_generation",
    "check_expected_instance_id",
    "check_expected_instances",
    "check_expected_version",
    "check_held",
    "check_hold",
    "check_set_attributes",
    "check_set_key",
    "existing_set",
    "held_sets",
]

"""The writes of trajectories and of their sets that a data store can offer as one operation (``TrajectoryWrites``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from reef.core.work.data import MAX_ITEMS_PER_CREATE, check_owner
from reef.storage.data.items import NewItem, StoredItem
from reef.storage.data.metadata import ListChange, changed_lists, check_item_id
from reef.storage.data.sets import SET_KEYS, StoredSet, check_expected_instances
from reef.storage.data.task_collections import check_names

#: The metadata key that lists the sets of a trajectory.
TRAJECTORY_SETS_KEY = SET_KEYS["trajectory_set"]

#: What ``TrajectoryWrites.replace_content`` did. Only ``replaced`` wrote.
ContentReplacement = Literal["replaced", "unchanged", "conflict", "protected"]


class TrajectoryWrites(ABC):
    """The writes of a data store that change trajectories and their sets in one transaction
    (``DataStore.trajectory_writes``, RFC #1519), or replace content under a condition (RFC #3386).

    Every operation names one owner, and reads and writes only the items of that owner. A store that lacks the
    interface has None there, so a caller checks for it before it changes anything, and never falls back to several
    separate writes without saying so.
    """

    @abstractmethod
    def publish(
        self,
        owner: str,
        sets: Sequence[str],
        items: Sequence[NewItem],
        add_ids: Sequence[str],
        retire_ids: Sequence[str],
        *,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[StoredItem, ...]:
        """Change which trajectories are in the trajectory sets ``sets``, all or none, and return the items of
        ``items`` in the order given, without content.

        - ``items`` are stored as ``DataStore.create`` stores them, and join ``sets``. An item whose ID the owner
          stores with the same digest keeps its other sets and its metadata, and joins ``sets`` too.
        - ``add_ids`` name stored trajectories, which join ``sets``.
        - ``retire_ids`` name trajectories that leave ``sets``. One that leaves its last set moves to the deleted
          items, also when a scenario uses it directly. Its deleted item keeps its sets, so a restore puts it back in
          them. An ID that names no item, or an item in none of ``sets``, changes nothing.

        A reader sees the sets before the call or after it. The call changes only the memberships in ``sets``, so a
        concurrent change of another trajectory or another set is kept, in either order. A scenario that holds one of
        ``sets`` uses each trajectory that joins it from then on, and no longer uses one that left through that set.
        After a lost reply, the caller can send the same call again: when no other write came between, it changes
        nothing.

        ``expected_instance_ids`` is None, or the ``instance_id`` that the caller read for some of ``sets``, as in
        ``DataStore.create``. A stored set that is absent or was deleted and created again refuses the write.

        Raises:
            ValueError: ``check_publication`` refuses the arguments, an item of ``items`` breaks the rules of
                ``DataStore.create``, or ``add_ids`` or ``retire_ids`` names an item that is not a trajectory.
            ItemConflictError: the owner stores an ID of ``items`` with another digest.
            ItemNotFoundError: the owner stores no item for an ID of ``add_ids``.
            SetRevisionConflictError: a set of ``expected_instance_ids`` does not have that instance.
        """

    @abstractmethod
    def create_set(
        self, owner: str, name: str, source_key: str, attributes: Mapping[str, Any], items: Sequence[NewItem]
    ) -> tuple[StoredSet, bool]:
        """Make the stored trajectory set ``name`` with ``items``, in one transaction, and return it with True.

        ``items`` are new trajectories of any number, also above ``MAX_ITEMS_PER_CREATE``, which the store stores as
        ``DataStore.create`` does. Each joins the set (``publish`` adds stored trajectories to a set). When the owner
        has a trajectory set with ``source_key`` or ``name`` already, the store writes nothing and returns that set
        with False, as ``StoredSets.create`` does. So of several writers of one source, also in several processes, one
        writes its whole set, and the others read which one.

        Raises:
            ValueError: an argument breaks the rules of ``StoredSets.create`` or ``DataStore.create``, or an item is
                not a trajectory.
            ItemConflictError: the owner stores an ID of ``items`` already, also with the same content, which may be in
                other sets. Nothing is stored.
        """

    @abstractmethod
    def replace_content(
        self,
        owner: str,
        item_id: str,
        content: Mapping[str, Any],
        *,
        expected_digest: str,
        unused_by: Sequence[str],
    ) -> ContentReplacement:
        """Give the trajectory ``item_id`` the content ``content``, as ``DataStore.replace_trajectory`` does, only while
        it has the content that the caller read and no scenario of ``unused_by`` uses it. Return the first that holds:

        - ``unchanged``: the item has the digest of ``content`` already, whatever ``expected_digest`` is. So a caller
          that lost the reply of a replacement can send it again.
        - ``conflict``: the item's digest is not ``expected_digest``. The digest alone identifies the source: an item
          that was deleted and created again with the same content is the same source.
        - ``protected``: a scenario of ``unused_by`` uses the item, directly or through a set that it holds. The
          result does not say which. ``unused_by`` can be empty.
        - ``replaced``: the store wrote the content, and each use of the item gets a new use sequence.

        The checks and the write are one step for every hold, direct use and change of sets. When a scenario of
        ``unused_by`` comes to use the item first, also by the first hold of a set, the result is ``protected``, and
        the item and its use sequences stay. When it comes later, it reads the new content.

        Raises:
            ItemNotFoundError: the owner stores no item ``item_id``.
            ValueError: the item is not a trajectory, ``content`` is not the content of one, ``expected_digest`` is
                not a non-empty string, or ``unused_by`` is not a list of distinct valid scenario names.
        """


@dataclass(frozen=True)
class TrajectoryPublication:
    """The checked arguments of ``TrajectoryWrites.publish``.

    Values: ``sets`` has at least one name, all distinct. ``items`` are trajectories whose ``trajectory_sets`` include
    ``sets``. ``add_ids`` and ``retire_ids`` are item IDs. No ID occurs twice in the three together, which hold 1 to
    ``MAX_ITEMS_PER_CREATE`` trajectories. ``expected_instance_ids`` maps each set kind and set name to an instance
    ID, and is empty when the caller expects none.

    Purpose: ``check_publication`` makes it, so that each store checks a publication in the same way.
    """

    sets: tuple[str, ...]
    items: tuple[NewItem, ...]
    add_ids: tuple[str, ...]
    retire_ids: tuple[str, ...]
    expected_instance_ids: Mapping[str, Mapping[str, str]]


def check_publication(
    owner: str,
    sets: Sequence[str],
    items: Sequence[NewItem],
    add_ids: Sequence[str],
    retire_ids: Sequence[str],
    expected_instance_ids: Mapping[str, Mapping[str, str]] | None,
) -> TrajectoryPublication:
    """The arguments of ``TrajectoryWrites.publish`` as a ``TrajectoryPublication``, with ``sets`` added to the
    metadata of each item. Raise ``ValueError`` for an invalid owner, ID or set name, no set, an item that is not a
    trajectory, an ID given twice, no trajectory or more than ``MAX_ITEMS_PER_CREATE``, or an expected instance of a
    set that is not in ``sets``."""
    check_owner(owner)
    names = check_names(sets, "the sets of a publication")
    if not names:
        raise ValueError("a publication names at least one trajectory set")
    added = check_names(add_ids, "add_ids")
    retired = check_names(retire_ids, "retire_ids")
    ids = [check_item_id(item_id) for item_id in (*(item.item_id for item in items), *added, *retired)]
    if not 1 <= len(ids) <= MAX_ITEMS_PER_CREATE:
        raise ValueError(f"a publication holds 1 to {MAX_ITEMS_PER_CREATE} trajectories")
    if len(set(ids)) != len(ids):
        raise ValueError("a publication names each trajectory once, in items, add_ids or retire_ids")
    joined = joining_items(names, items)
    expected = (
        {}
        if expected_instance_ids is None
        else check_expected_instances(
            expected_instance_ids, [{"kind": "trajectory", TRAJECTORY_SETS_KEY: list(names)}]
        )
    )
    return TrajectoryPublication(names, joined, added, retired, expected)


def joining_items(sets: Sequence[str], items: Sequence[NewItem]) -> tuple[NewItem, ...]:
    """``items`` with ``sets`` added to the metadata of each; ``ValueError`` when one is not a trajectory."""
    join = {TRAJECTORY_SETS_KEY: ListChange(added=tuple(sets))}
    for item in items:
        if item.metadata.get("kind") != "trajectory":
            raise ValueError(f"item {item.item_id!r} is not a trajectory, so it joins no trajectory set")
    return tuple(replace(item, metadata={**item.metadata, **changed_lists(item.metadata, join)}) for item in items)


def check_replacement_condition(expected_digest: object, unused_by: object) -> tuple[str, ...]:
    """Return ``unused_by`` as a tuple. Raise ``ValueError`` unless it is a list or tuple of distinct scenario names
    (``check_owner``) and ``expected_digest`` is a non-empty string."""
    if not isinstance(expected_digest, str) or not expected_digest:
        raise ValueError("expected_digest is a non-empty string")
    return tuple(check_owner(scenario) for scenario in check_names(unused_by, "unused_by"))


__all__ = [
    "TRAJECTORY_SETS_KEY",
    "ContentReplacement",
    "TrajectoryPublication",
    "TrajectoryWrites",
    "check_publication",
    "check_replacement_condition",
    "joining_items",
]

"""Storage contract for the data store of a deployment (RFC #1028).

The data store keeps the data that scenarios train on, once per deployment. An item is content and metadata.
Its content never changes, except that a task item's files can be replaced; its metadata says what the item is, which owner it belongs to, and which scenarios
use it. The store has create, read, query, update and delete, and each operation reads or writes the items of
one owner only. Training state, such as train counts, is not data and stays in the scenario
storage.

This module defines the ``DataStore`` plugin base. ``items`` and ``sets`` define the values,
``metadata`` the metadata rules, ``queries`` the read checks and ``item_writes`` the write checks.
``reef.storage.sql.data.store`` implements the store in a SQL database.
"""

from __future__ import annotations

import logging
import shutil
import stat
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind, check_owner
from reef.protocol.samples import FILES_DIGEST_PATTERN, TaskFiles
from reef.storage.data.call_totals import EvaluationCallTotalStore
from reef.storage.data.deleted_items import DeletedItems
from reef.storage.data.item_kinds import TaskFilesReference, task_partition
from reef.storage.data.item_uses import ItemUses
from reef.storage.data.items import ItemGroup, ItemNotFoundError, NewItem, SetMembers, StoredItem
from reef.storage.data.job_directories import JobDirectories
from reef.storage.data.metadata import ListChange, group_value
from reef.storage.data.queries import ItemFilter, check_groups, check_sets
from reef.storage.data.record_retention import RecordRetentionStore
from reef.storage.data.sets import HOLD_ITEM_KINDS, ListedSet, ScenarioHolds, StoredSet, StoredSets, held_sets
from reef.storage.data.task_collections import TaskCollectionStore
from reef.storage.data.task_holds import TaskHolds
from reef.storage.data.tasks import TaskFileStore
from reef.storage.data.trajectory_writes import TrajectoryWrites

logger = logging.getLogger(__name__)


#: How long a data store keeps a deleted item before ``maintain`` purges it: 30 days.
DELETED_ITEM_TTL_SECONDS = 30 * 24 * 3600.0
#: Grace period after a digest is first observed without a reference.
TASK_FILES_TTL_SECONDS = 30 * 24 * 3600.0


def listed_sets(
    kind: str, groups: Mapping[str, ItemGroup], stored: Mapping[str, StoredSet], limit: int
) -> tuple[ListedSet, ...]:
    """The first ``limit`` sets of the union of ``groups`` and ``stored``, in name order by code point: the items of
    each set by name, and the stored sets of ``kind`` by name. A set in ``groups`` has its count and its sequences,
    and a set only in ``stored`` has no item."""
    found = []
    for name in sorted(groups.keys() | stored.keys())[:limit]:
        group = groups.get(name)
        if group is None:
            found.append(ListedSet(kind, name, 0, None, None, None, stored[name]))
        else:
            found.append(
                ListedSet(
                    kind,
                    name,
                    group.item_count,
                    group.first_sequence,
                    group.last_sequence,
                    group.metadata,
                    stored.get(name),
                )
            )
    return tuple(found)


class EvaluationTaskPins(ABC):
    """References held outside the data store by the deployment's scenario databases."""

    #: The dispatcher sets the same retry window that its work sweeper uses.
    work_retention_seconds: float = 7 * 24 * 3600.0

    @abstractmethod
    def pinned_task_digests(self) -> set[str]:
        """Files needed by active evaluations and by evaluations still within their retry window."""


class RolloutTrajectoryReads(ABC):
    """Optional metadata projection for a verifier's files in item sequence order.

    A reader still validates each location and rechecks it after fetching the content.
    Other stores can page through the evaluation with the regular item filter.
    """

    @abstractmethod
    def rollout_trajectory_metadata(
        self, owner: str, scenario: str, evaluation_id: str, task_index: int, repeat: int, *, after: int
    ) -> tuple[StoredItem, ...]:
        """The first ``MAX_QUERY_LIMIT`` candidates after the sequence, without file contents."""


class DataStore(ABC):
    """The data of a deployment: items of content and metadata, each in one owner.

    Values: the state of a store is a finite set of ``StoredItem`` values. Within one owner, no two items have
    the same ``item_id``, and ``sequence`` increases in the order the items arrived. An item's content,
    ``digest`` and fixed metadata (``kind``, ``owner``, ``origin``) never change, except that ``replace_task`` gives a
    task item new files and ``replace_trajectory`` a trajectory item new content, and so a new ``digest``. Every
    operation names one owner
    and reads or writes only the items of that owner.

    Operations:

    * ``create(owner, items)`` stores each item, all or none. An item whose ID the owner stores with the same
      digest is unchanged. A retry that differs only in the stored spelling of the harness kind also keeps the
      first row and its digest. Any other difference in digest is an ``ItemConflictError``. Bad metadata or
      content is a ``ValueError``, and nothing is stored.
      The store copies the directory of a task into the owner's task file partition (``task_partition``). A
      ``TaskFilesReference`` that the partition does not hold is a ``TaskFilesNotFoundError``.
      It returns the stored items in the order given, without their content; ``inserted`` marks those that this
      call stored. ``create(owner, items, expected_instance_ids=...)`` stores the items only while each named
      stored set has the expected ``instance_id``; else it raises ``SetRevisionConflictError`` and stores no item.
    * ``read(owner, item_id)`` returns the item, or None: the item of ``read_many`` with this one ID.
    * ``query(owner, item_filter, after, limit, content, before)`` returns the items of ``owner`` in ``item_filter``
      (``ItemFilter``) with ``sequence > after``, in sequence order, at most ``limit``. With ``before``, a positive
      int, it returns the items with ``after < sequence < before`` newest first: the last ``limit`` of them, so that
      a reader pages backward. Without ``content``, each item's ``content`` is None, and the store does not read it.
      ``limit`` is from 1 to ``MAX_QUERY_LIMIT``. A bad ``owner``, ``after``, ``limit`` or ``before`` is a
      ``ValueError``. With ``max_bytes`` (RFC #1542), which needs ``content`` and a kind other than ``record``
      (``check_max_bytes``), the page ends before the item that would bring the UTF-8 bytes of the stored JSON content
      above it. The first item always comes, so a page is empty only when no item is left. Reef gives the keyword only
      when a client sends one.
    * ``count(owner, item_filter, after)`` returns the number of items of ``owner`` in ``item_filter`` with
      ``sequence > after``: the number of items that a reader gets when it pages through ``query(owner,
      item_filter, after=after)`` to the end, each page from the ``after`` of the last item of the page before.
    * ``last_sequence(owner, item_filter)`` returns the largest sequence of the items of ``owner`` in
      ``item_filter``, or 0 when there is none.
    * ``uses`` reads the uses of items by scenarios (``ItemUses``): a scenario uses an item for the item's own
      ``scenarios`` metadata and for each set of the item that it holds.
    * ``holds`` keeps the holds of sets by scenarios (``ScenarioHolds``).
    * ``sets(owner, kind, scenario, names, source_key, after_name, limit)`` returns the sets of ``kind`` (a key of
      ``HOLD_ITEM_KINDS``) of ``owner`` as ``ListedSet``, at most ``limit``, in name order by code point: each set
      that has an item, and each stored set (``StoredSet``), also one without an item. With ``after_name``, it
      returns only the sets whose name follows it, so a caller that gives the name of the last set of each page gets
      each set once. ``names`` keeps only the sets of these names, and ``source_key`` only the stored set with this
      source key. With ``scenario``, a set has only the items that the scenario uses, and a set without one is left
      out, also a stored set.
    * ``stored_sets`` keeps the stored sets of items (``StoredSets``, RFC #2047).
    * ``trajectory_writes`` changes trajectories and their sets in one transaction (``TrajectoryWrites``, RFC #1519), and
      replaces content under a condition (RFC #3386). It is None in a store without that capability. SQLite and PostgreSQL have it.
    * ``task_holds`` holds tasks in one split (``TaskHolds``). It is None in a store without that capability.
    * ``update(owner, item_ids, patch)`` applies one JSON merge patch to the metadata of each item, all or none
      (``patched_metadata``). An unknown ID is an ``ItemNotFoundError``. It returns the updated items, without content.
    * ``update_lists(owner, item_ids, changes)`` applies each ``ListChange`` of ``changes`` to the list under its key
      in the metadata of each item, all or none (``changed_lists``, then ``patched_metadata``), and keeps the other
      keys. It reads and writes each list in one transaction, so a concurrent change of the same list is not lost. A
      second call with the same changes changes nothing. A change of a set key (``SET_KEYS``) changes the sets of the
      items and the uses that the holds of those sets give, as ``update`` does. An unknown ID is an
      ``ItemNotFoundError``; a key whose value is not a list, or a result that ``patched_metadata`` refuses, is a
      ``ValueError``. It returns the updated items, without content.
    * ``join_set(owner, kind, name, item_ids)`` puts each item in the set ``name`` of ``kind``, all or none, and keeps
      the other sets of each item. A scenario that holds the set uses the items from then on. An unknown ID is an
      ``ItemNotFoundError``, and an item of another kind than the set's a ``ValueError``. It returns the items, without
      content.
    * ``replace_task(owner, item_id, files)`` gives the task item ``item_id`` new files. ``files`` is a task
      directory named ``item_id``, which the store copies into the owner's task file partition, or a
      ``TaskFilesReference`` to a directory named ``item_id`` that the partition holds. The item gets the digest of
      the files, and keeps its ID, sequence and metadata. When the digest changes, each use of the item gets a new use
      sequence, so a trainer reads the task again; the same files change nothing. It returns the item without
      content. An unknown ID is an ``ItemNotFoundError``; an item of another kind, or a directory of another name, is
      a ``ValueError``; a reference that the partition does not hold is a ``TaskFilesNotFoundError``. Nothing changes
      then. The files of the old digest stay, so a reader that opened them can go on.
      ``replace_task(owner, item_id, files, expected_digest=...)`` replaces the files only while the item has that
      digest (RFC #1557). Else, also for an unknown ID and when ``files`` are the item's files already, it raises
      ``ItemDigestConflictError`` and changes nothing. The check and the write are one step.
    * ``derive_task(owner, source_item_id, item_id, files, metadata)`` creates the task item ``item_id`` with the
      files of the task item ``source_item_id`` and the text files ``files``, which add to them or take their place.
      It is a ``create`` of the new directory, so the source does not change.
    * ``replace_trajectory(owner, item_id, content)`` gives the trajectory item ``item_id`` the content ``content``,
      checked as ``create`` checks a trajectory's content, and its digest (RFC #1455). The item keeps its ID,
      sequence, metadata, sets and holds. When the digest changes, each use of the item gets a new use sequence, as
      with ``replace_task``; the same content changes nothing. It returns the item without content. An unknown ID is
      an ``ItemNotFoundError``; an item of another kind, or content that a trajectory may not have, is a
      ``ValueError``, and nothing changes.
    * ``delete(owner, item_id)`` removes the item and returns True, or returns False for an unknown ID. The store
      keeps the removed item, with its sequence, metadata and content, as a deleted item of ``owner`` with the time
      of the delete (``DeletedItem``). No read, query, set, group, use or record link has a deleted item. An owner
      has at most one deleted item for each ID: a delete purges the deleted item with the same ID first. A
      ``create`` can store a new item with the ID of a deleted item. ``deleted_items`` reads, restores and purges
      them (``DeletedItems``).
    * ``delete_scenario(owner, scenario)`` removes ``scenario`` from the uses of each item of ``owner``, also from
      the record items that it made, and returns the number of items that named it. It ends the scenario's holds
      of benchmarks too. It also ends the scenario's generation. The archive
      of a scenario calls it, so that a new scenario with that name uses nothing. The items stay. It also removes
      ``scenario`` from the ``scenarios`` metadata of the deleted items of ``owner``, so that a restore does not
      give it a use; it does not count them.
    * ``scenario_generation(owner, scenario)`` returns the current generation of ``scenario``: an opaque string,
      new when the scenario has none. A writer of the scenario's records reads it when it opens the scenario, and
      gives it to ``create``. ``create(owner, items, generation=...)`` stores record items of one origin scenario
      only while that generation is current; else it raises ``ScenarioArchivedError`` and stores nothing.
    * ``record_retention`` prunes the oldest record items and keeps their losses (``RecordRetentionStore``).
    * ``task_path(item)`` returns a local directory with the files of a task item, from ``task_files``. An item of
      another kind is a ``ValueError``.
    * ``call_totals`` keeps the call totals of evaluation rollouts (``EvaluationCallTotalStore``, RFC #1770).
    * ``record_links(owner, item_ids)`` maps each ID of ``item_ids`` that names a stored record item of ``owner``
      with a message list to its ``RecordLink``. The store links such an item into a trajectory when it creates
      it, by the rule of ``reef.core.trajectory.index`` among the earlier record items of the same link scope
      (``record_link_scope``), and the link never changes; a deleted ancestor is skipped. Other IDs are left out.
    * ``groups(owner, kind, key, before, limit)`` groups the items of ``owner`` and ``kind`` by the string under
      ``key`` in their metadata (``ItemGroup``). It returns the groups whose ``first_sequence`` is below ``before``,
      when given, newest first, at most ``limit``.
    * ``task_collections`` keeps the collections of task items of each owner (``TaskCollectionStore``).
    * ``maintain()`` does the store's periodic work: it deletes the job data directories that no job used for their
      time to live (``JobDirectories.delete_unused``), purges the items deleted ``DELETED_ITEM_TTL_SECONDS`` ago or
      earlier (``DeletedItems.purge_before``), and a subclass can do more, such as moving content into segments. It changes no
      item. The data service calls it every few minutes.

    ``job_directories`` keeps the data directory of each training job (``JobDirectories``).

    The store checks the form of the metadata. It does not know the scenarios, so the service checks that
    ``scenarios`` names only scenarios of the owner.

    Purpose: Reef keeps the data in SQLite or PostgreSQL (``storage.data_store``). The service builds the store at
    startup and closes it at shutdown.
    """

    #: The deployment's scenario storage supplies digests pinned for evaluation and retry.
    evaluation_task_pins: EvaluationTaskPins | None = None

    @abstractmethod
    def create(
        self,
        owner: str,
        items: Sequence[NewItem],
        *,
        generation: str | None = None,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[StoredItem, ...]:
        """Store each new item and give it its sequence, all or none.

        The store checks each ID that the owner holds: the same digest leaves the item unchanged, and another
        digest is an ``ItemConflictError``. It never replaces an item.

        ``expected_instance_ids`` is None, or the ``instance_id`` that the caller read for each of some stored sets
        of the items, by set kind and set name (RFC #2953). ``check_expected_instances`` checks its form, and that
        each named set is a set of an item; else ``ValueError``. The store checks each named set in the transaction
        that writes the items, under the lock of the owner's holds: a set that is absent or has another
        ``instance_id`` is a ``SetRevisionConflictError``, and no item is stored. None checks nothing. Control
        passes the keyword only when the caller sent a value, so a store whose ``create`` lacks it serves the other
        calls.
        """

    def replace_trajectories(self, owner: str, items: Iterable[NewItem], previous_ids: Sequence[str]) -> None:
        """Replace the items listed in ``previous_ids`` with the new trajectories in one transaction.

        The new and previous IDs must be disjoint. Removing an item removes it from every set that contains it.
        A retry can reuse a new ID with the same digest or name a previous ID that was already removed.
        If reading the input fails, the previous items stay visible. ``ItemConflictError`` when the replacement finds
        a new item of another write in the place of a previous item that it read: nothing changes, and a retry
        checks the new item. A write that creates an item with a previous ID after that check is not refused.

        SQLite and PostgreSQL support this operation. Other storage plugins can implement it alongside ``create``.
        """
        raise NotImplementedError("the data store does not support atomic trajectory publication")

    @abstractmethod
    def scenario_generation(self, owner: str, scenario: str) -> str: ...

    def read(self, owner: str, item_id: str) -> StoredItem | None:
        """The item ``item_id`` of ``owner`` with its content, or None. It is one ``read_many`` of this ID."""
        found = self.read_many(owner, [item_id])
        return found[0] if found else None

    @abstractmethod
    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        """The items of ``owner`` that ``item_ids`` name, each once, in the order of their first ID in ``item_ids``.
        An ID that names no item gives none. A store reads them together, so that a write that names many items does
        not read each one alone. Without ``content``, each item's ``content`` is None, and the store does not read
        it."""

    @abstractmethod
    def query(
        self,
        owner: str,
        item_filter: ItemFilter,
        *,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        before: int | None = None,
        max_bytes: int | None = None,
    ) -> tuple[StoredItem, ...]: ...

    @abstractmethod
    def count(self, owner: str, item_filter: ItemFilter, *, after: int = 0) -> int: ...

    @abstractmethod
    def last_sequence(self, owner: str, item_filter: ItemFilter) -> int: ...

    def set_members(self, owner: str, scenario: str, sets: Sequence[tuple[str, str | None]]) -> SetMembers:
        """The trajectories of each of ``sets`` without content, and the splits in which ``scenario`` uses them.

        A pair of ``sets`` is the name of a trajectory set and None, or a scenario: then only the members that this
        scenario uses, in any split. The members are those of ``query`` with the same filter, in the same order.

        A SQL store reads them from one snapshot. This default reads them with ``query`` and ``ItemUses.splits``, so a
        write between its reads can show in one and not in the other.
        """
        found: dict[tuple[str, str | None], tuple[StoredItem, ...]] = {}
        for name, user in sets:
            item_filter = ItemFilter(kind="trajectory", scenario=user, trajectory_set=name)
            members: list[StoredItem] = []
            while page := self.query(
                owner,
                item_filter,
                after=members[-1].sequence if members else 0,
                limit=MAX_QUERY_LIMIT,
                content=False,
            ):
                members.extend(page)
            found[name, user] = tuple(members)
        item_ids = dict.fromkeys(item.item_id for members in found.values() for item in members)
        return SetMembers(found, self.uses.splits(owner, scenario, list(item_ids)))

    @abstractmethod
    def update(
        self,
        owner: str,
        item_ids: Sequence[str],
        patch: Mapping[str, Any],
        *,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[StoredItem, ...]:
        """Apply ``patch`` to the metadata of ``item_ids`` in one transaction. Each item whose encoded metadata changes
        has its ``metadata_revision`` incremented by 1; a no-op update preserves it.

        ``expected_revisions`` is None, or a mapping from item IDs in ``item_ids`` to their expected positive integer
        ``metadata_revision`` (RFC #3475), validated by ``check_expected_revisions``. With it, the store checks each
        named item under its row lock: an absent item or a mismatched revision raises ``ItemRevisionConflictError``
        and writes nothing. Control passes the keyword only when the caller sent ``expected_revisions``, so a store
        whose ``update`` lacks it serves unconditional calls."""

    def update_lists(
        self,
        owner: str,
        item_ids: Sequence[str],
        changes: Mapping[str, ListChange],
        *,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[StoredItem, ...]:
        """Apply ``changes`` to the lists of the metadata of the items ``item_ids`` of ``owner``, in one transaction.
        Each item whose encoded metadata changes has its ``metadata_revision`` incremented by 1; a no-op update
        preserves it.

        An update with a patch replaces a whole list, so a caller that adds one value to it would lose a value that
        another caller adds meanwhile. This call reads each list and writes it in the transaction.
        ``expected_revisions`` behaves as in ``update``: any absent checked item or mismatched revision raises
        ``ItemRevisionConflictError`` and writes nothing.

        SQLite and PostgreSQL support this operation. Other storage plugins can implement it alongside ``update``.
        """
        raise NotImplementedError("the data store does not support changes of metadata lists")

    def join_set(self, owner: str, kind: str, name: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        """Put the items ``item_ids`` of ``owner`` in the set ``name`` of ``kind``, in one transaction.

        An update with a patch replaces the whole list of an item's sets, so a caller that adds one set to it would
        lose a set that another caller adds meanwhile. This call reads each list and writes it in the transaction.

        SQLite and PostgreSQL support this operation. Other storage plugins can implement it alongside ``update``.
        """
        raise NotImplementedError("the data store does not support adding items to a set")

    @abstractmethod
    def replace_task(
        self, owner: str, item_id: str, files: Path | TaskFilesReference, *, expected_digest: str | None = None
    ) -> StoredItem: ...

    @abstractmethod
    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem: ...

    def deactivate_many(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        """Atomically withdraw items from every live index, retaining their original rows and sequences."""
        raise NotImplementedError("this store cannot deactivate items")

    def read_reference(self, owner: str, item_id: str) -> StoredItem | None:
        """Resolve a historical reference. Never use for admission, enumeration or training."""
        return self.read(owner, item_id)

    @abstractmethod
    def delete(self, owner: str, item_id: str) -> bool: ...

    def delete_many(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        """Delete the items ``item_ids`` of ``owner`` as ``delete`` does, in one transaction, and return them, each
        once, in the order given, without content. An unknown ID is an ``ItemNotFoundError``; nothing changes then.

        SQLite and PostgreSQL support this operation. Other storage plugins can implement it alongside ``delete``.
        """
        raise NotImplementedError("the data store does not support deletes of several items")

    @abstractmethod
    def delete_scenario(self, owner: str, scenario: str) -> int: ...

    def task_path(self, item: StoredItem) -> Path:
        """The local directory of the files of the task item ``item`` (``TaskFileStore.path``). Raise
        ``ValueError`` when ``item`` is not a task item."""
        if item.kind != "task":
            raise ValueError(f"item {item.item_id!r} is a {item.kind}, not a task")
        return self.task_files.path(task_partition(item.owner), item.digest)

    def derive_task(
        self,
        owner: str,
        source_item_id: str,
        item_id: str,
        files: Mapping[str, str],
        metadata: Mapping[str, Any],
    ) -> StoredItem:
        """Create the task item ``item_id`` of ``owner`` from the files of its task item ``source_item_id``.

        The new task has each file of the source, and each file of ``files``: a path relative to the task
        directory, written as a plain posix path, to its UTF-8 text. A path of ``files`` that the source has gets
        the new text. ``files`` is not empty, and no path is absolute or has a ``..`` part. ``metadata`` is the
        metadata of the new item, as for ``create``. The source item does not change.

        The result is the item that ``create`` gives: an item ``item_id`` that the owner holds with the same files
        stays as it is, and one with other files is an ``ItemConflictError``. ``ItemNotFoundError`` when the owner
        has no item ``source_item_id``, and ``ValueError`` when that item is not a task or ``files`` breaks its
        rule, or ``item_id`` is not one path component. A file of ``files`` keeps no mode of a file that it takes
        the place of, and each directory above it becomes writable for its owner in the new task.
        """
        source = self.read(owner, source_item_id)
        if source is None:
            raise ItemNotFoundError(f"{owner!r} has no item {source_item_id!r}")
        if not files:
            raise ValueError("a derived task adds or replaces at least one file")
        if not isinstance(item_id, str) or item_id in ("", ".", "..") or PurePosixPath(item_id).name != item_id:
            raise ValueError(f"the item ID {item_id!r} of a task is the name of its directory, one path component")
        for name in files:
            path = PurePosixPath(name)
            if name in ("", ".") or path.is_absolute() or ".." in path.parts or path.as_posix() != name:
                raise ValueError(f"{name!r} is not a plain relative path of a task file")
        with tempfile.TemporaryDirectory(prefix="reef-derived-task-") as work:
            directory = Path(work) / item_id
            shutil.copytree(self.task_path(source), directory, symlinks=True)
            for name, text in files.items():
                target = directory / name
                # The copy keeps the modes of the source, which can be read-only. The new file needs each directory
                # above it, and the file that it takes the place of, to be writable.
                for above in (directory, *(directory / part for part in reversed(PurePosixPath(name).parents[:-1]))):
                    above.mkdir(exist_ok=True)
                    above.chmod(above.stat().st_mode | stat.S_IWUSR | stat.S_IXUSR)
                if target.is_symlink() or target.is_file():
                    target.unlink()
                target.write_text(text, encoding="utf-8")
            (created,) = self.create(owner, [NewItem(item_id, directory, metadata)])
        return created

    @abstractmethod
    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]: ...

    def record_trajectories(self, owner: str, item_ids: Sequence[str]) -> dict[str, tuple[tuple[str, int], ...]]:
        """Map each stored item ID in ``item_ids`` to its oldest-first trajectory chain ``(item_id, entry_count)``.

        A stored item without trajectory links maps to ``()``. A missing item ID is omitted. The default walks
        ``record_links`` iteratively; SQL stores resolve every requested chain in one read-only snapshot.
        """
        check_owner(owner)
        unique_ids = list(dict.fromkeys(item_ids))
        if not unique_ids:
            return {}
        present = {item.item_id for item in self.read_many(owner, unique_ids, content=False)}
        chains: dict[str, tuple[tuple[str, int], ...]] = {}
        for item_id in unique_ids:
            if item_id not in present:
                continue
            path: list[tuple[str, int]] = []
            current: str | None = item_id
            while current is not None:
                link = self.record_links(owner, [current]).get(current)
                if link is None:
                    break
                path.append((current, link.entry_count))
                current = link.parent
            chains[item_id] = tuple(reversed(path))
        return chains

    def benchmark_counts(self, owner: str, benchmarks: Sequence[str]) -> dict[str, int]:
        """Map each requested benchmark to its current task count, defaulting missing benchmarks to 0."""
        check_owner(owner)
        found = self.benchmark_item_ids(owner, benchmarks)
        return {benchmark: len(found[benchmark]) for benchmark in benchmarks}

    def collection_task_counts(self, owner: str, collections: Mapping[str, Sequence[str]]) -> dict[str, int]:
        """Map each collection name to the count of distinct task items across its benchmarks."""
        check_owner(owner)
        all_benchmarks = tuple(dict.fromkeys(benchmark for names in collections.values() for benchmark in names))
        tasks = self.benchmark_item_ids(owner, all_benchmarks)
        return {
            name: len({item_id for benchmark in names for item_id in tasks.get(benchmark, ())})
            for name, names in collections.items()
        }

    def collection_counts(self, owner: str, benchmarks: Sequence[str]) -> tuple[dict[str, int], int]:
        """The task count of each benchmark of ``benchmarks`` (0 for a benchmark without tasks), and the number of
        distinct tasks across them, read from one state of the store, so that the two agree."""
        check_owner(owner)
        found = self.benchmark_item_ids(owner, benchmarks)
        return (
            {benchmark: len(found[benchmark]) for benchmark in benchmarks},
            len({item_id for item_ids in found.values() for item_id in item_ids}),
        )

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Map each requested benchmark to the IDs of its current task items, in the order of their sequences.

        A benchmark without any task items maps to an empty tuple. The owner must satisfy ``check_owner``,
        including when no benchmarks were requested.
        """
        check_owner(owner)
        found: dict[str, list[str]] = {benchmark: [] for benchmark in benchmarks}
        if not found:
            return {}
        after = 0
        while page := self.query(owner, ItemFilter(kind="task"), after=after, limit=MAX_QUERY_LIMIT, content=False):
            for item in page:
                for benchmark in (held_sets(item.metadata) or ("", ()))[1]:
                    if benchmark in found:
                        found[benchmark].append(item.item_id)
            after = page[-1].sequence
        return {benchmark: tuple(item_ids) for benchmark, item_ids in found.items()}

    def groups(
        self,
        owner: str,
        *,
        kind: ItemKind,
        key: str,
        scenario: str | None = None,
        before: int | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ItemGroup, ...]:
        """The groups of the items of ``owner`` and ``kind`` by ``key``, only of the items that ``scenario`` uses if it
        is given. The default reads every page of ``query`` without content; a store can read the groups at once."""
        check_groups(owner, kind, key, scenario, before, limit)
        found: dict[str | None, ItemGroup] = {}
        after = 0
        while page := self.query(owner, ItemFilter(kind=kind, scenario=scenario), after=after, content=False):
            for item in page:
                value = group_value(item.metadata, key)
                group = found.get(value)
                found[value] = (
                    ItemGroup(value, 1, item.sequence, item.sequence, item.metadata)
                    if group is None
                    else replace(group, item_count=group.item_count + 1, last_sequence=item.sequence)
                )
            after = page[-1].sequence
        newest = sorted(found.values(), key=lambda group: group.first_sequence, reverse=True)
        return tuple(group for group in newest if before is None or group.first_sequence < before)[:limit]

    def sets(
        self,
        owner: str,
        kind: str,
        *,
        scenario: str | None = None,
        names: Sequence[str] | None = None,
        source_key: str | None = None,
        after_name: str | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ListedSet, ...]:
        """The sets of ``kind`` of ``owner`` (see the class). The default reads every page of ``query`` of the set's
        item kind without content, and the stored sets; a store can read the sets at once."""
        check_sets(owner, kind, scenario, names, source_key, after_name, limit)
        stored = {each.name: each for each in self.stored_sets.read(owner, kind, names=names, source_key=source_key)}
        wanted: set[str] | None
        if source_key is not None:
            wanted = set(stored)
        elif names is not None:
            wanted = set(names)
        else:
            wanted = None
        groups: dict[str, ItemGroup] = {}
        after = 0
        while page := self.query(
            owner, ItemFilter(kind=HOLD_ITEM_KINDS[kind], scenario=scenario), after=after, content=False
        ):
            for item in page:
                for name in (held_sets(item.metadata) or ("", ()))[1]:
                    if (wanted is not None and name not in wanted) or (after_name is not None and name <= after_name):
                        continue
                    group = groups.get(name)
                    groups[name] = (
                        ItemGroup(name, 1, item.sequence, item.sequence, item.metadata)
                        if group is None
                        else replace(group, item_count=group.item_count + 1, last_sequence=item.sequence)
                    )
            after = page[-1].sequence
        if scenario is not None:
            # A set without an item that the scenario uses is left out, also a stored set.
            stored = {name: each for name, each in stored.items() if name in groups}
        else:
            stored = {name: each for name, each in stored.items() if after_name is None or name > after_name}
        return listed_sets(kind, groups, stored, limit)

    def maintain(self) -> None:
        """Do the store's periodic work: delete the job data directories that no job used for the time to live, and
        purge the items deleted ``DELETED_ITEM_TTL_SECONDS`` ago or earlier."""
        now = time.time()
        self.job_directories.delete_unused(now - self.job_directories.ttl_seconds)
        if self.deleted_items.lifecycle is None:
            self.deleted_items.purge_before(now - DELETED_ITEM_TTL_SECONDS)
        self.task_files.reclaim_unused(self.referenced_task_files, now=now, ttl=TASK_FILES_TTL_SECONDS)

    def referenced_task_files(self, candidates: set[tuple[str, str]]) -> set[tuple[str, str]]:
        """Which files are still used. A data plugin without a reference scan retains every candidate."""
        return candidates

    #: The job data directories of the store.
    job_directories: JobDirectories
    #: The deleted items of the store.
    deleted_items: DeletedItems
    #: The collections of task items of the store.
    task_collections: TaskCollectionStore
    #: The uses of items by scenarios.
    uses: ItemUses
    #: The holds of sets by scenarios.
    holds: ScenarioHolds
    #: The stored sets of items.
    stored_sets: StoredSets
    #: The writes that change trajectories and their sets in one transaction, or None when the store has none.
    trajectory_writes: TrajectoryWrites | None = None
    #: The holds of tasks in one split, or None when the store has none.
    task_holds: TaskHolds | None = None
    #: The retention of record items.
    record_retention: RecordRetentionStore
    #: The call totals of evaluation rollouts.
    call_totals: EvaluationCallTotalStore
    #: The task file store, which keeps the directory of each task item.
    task_files: TaskFileStore

    def task_path_for_digest(self, owner: str, digest: str) -> Path:
        """Materialize the task directory with ``digest`` in ``owner``'s partition.

        Replacing or deleting a task item leaves its files in the partition. Raises ``TaskStoreError`` when the
        partition does not hold the digest, and ``ValueError`` for an invalid owner or digest.
        """
        check_owner(owner)
        if not isinstance(digest, str) or FILES_DIGEST_PATTERN.fullmatch(digest) is None:
            raise ValueError(f"{digest!r} is not a files digest")
        return self.task_files.path(task_partition(owner), digest)

    def stored_task_path_for_digest(self, owner: str, digest: str) -> Path:
        """As ``task_path_for_digest``, the directory of the stored files (``TaskFileStore.stored_path``)."""
        check_owner(owner)
        if not isinstance(digest, str) or FILES_DIGEST_PATTERN.fullmatch(digest) is None:
            raise ValueError(f"{digest!r} is not a files digest")
        return self.task_files.stored_path(task_partition(owner), digest)

    def item_task_files(self, item: StoredItem) -> TaskFiles:
        """The name in the task file store of the directory of the task item ``item``, which ``task_path`` returns."""
        return TaskFiles(task_partition(item.owner), item.digest)

    @abstractmethod
    def close(self) -> None:
        """Release the store's resources. A second call does nothing."""

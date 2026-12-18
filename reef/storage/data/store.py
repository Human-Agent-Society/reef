"""Storage contract for the data store of a deployment (RFC #1028).

The data store keeps the data that scenarios train on, once per deployment. An item is content and metadata.
Its content never changes, except that a task item's files can be replaced; its metadata says what the item is, which owner it belongs to, and which scenarios
use it. The store has create, read, query, update and delete, and each operation reads or writes the items of
one owner only. Training state, such as train counts, is not data and stays in the scenario
storage.

This module defines the ``DataStore`` plugin base and an in-memory store. ``items`` and ``sets`` define the values,
``metadata`` the metadata rules, and ``queries`` the checks of a read's arguments.
``reef.storage.sql.data.store`` implements the store in a SQL database.
"""

from __future__ import annotations

import copy
import logging
import shutil
import stat
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import Any, Self

from reef.core.job_data import JobData, TaskFiles
from reef.core.plugins import Plugin, PluginConfigError
from reef.core.records_types import AgentRecord, RecordLoss, RequestType, stored_record_artifact_id
from reef.core.trajectory.index import RecordLink, TrajectoryIndex
from reef.core.values import canonical_json
from reef.core.work.jobs import JobLoader, JobPayload
from reef.storage.data.item_kinds import ITEM_KIND_RULES, TaskFilesReference, task_partition
from reef.storage.data.items import (
    DeletedItem,
    ItemConflictError,
    ItemGroup,
    ItemKind,
    ItemNotFoundError,
    ItemUse,
    NewItem,
    ScenarioArchivedError,
    StoredItem,
)
from reef.storage.data.job_data import (
    JOB_DATA_PREFIX,
    JobDataReader,
    JobDataRef,
    SampleBatches,
    job_data_key,
    job_data_kind,
    job_task_files,
    write_job_data,
    write_job_data_batches,
)
from reef.storage.data.metadata import (
    RolloutCallTotals,
    check_item_id,
    check_owner,
    created_metadata,
    declared_item_id,
    group_value,
    patched_metadata,
    record_link_scope,
    record_source,
    sum_evaluation_calls,
)
from reef.storage.data.queries import (
    MAX_QUERY_LIMIT,
    check_deleted_listing,
    check_filters,
    check_groups,
    check_query,
    check_sets,
)
from reef.storage.data.segments import LocalSegmentStore, SegmentStore
from reef.storage.data.sets import (
    HOLD_ITEM_KINDS,
    ScenarioHold,
    StoredSet,
    check_hold,
    check_set_attributes,
    check_set_key,
    existing_set,
    held_sets,
    in_set,
)
from reef.storage.data.task_collections import TaskCollection
from reef.storage.data.tasks import FILES_DIGEST_PATTERN, TaskFileStore
from reef.storage.data.training_job import TrainingJob

#: The task directories that a data store reads from the task file store at the same time. A remote store downloads
#: each directory, and one download at a time takes minutes for some thousand tasks.
TASK_PATH_READERS = 8


#: The batches of a job's samples that a data store reads at the same time by default (``storage.job_data_writers``,
#: ``write_job_directory_batches``). Each holds its batch in memory until it is written.
JOB_DATA_WRITERS = 4


logger = logging.getLogger(__name__)


#: How long a data store keeps a job data directory that no job used: 7 days.
JOB_DIRECTORY_TTL_SECONDS = 7 * 24 * 3600.0


#: How long a data store keeps a deleted item before ``maintain`` purges it: 30 days.
DELETED_ITEM_TTL_SECONDS = 30 * 24 * 3600.0


class DataStore(Plugin, JobDataReader, JobLoader[TrainingJob], ABC):
    """The data of a deployment: items of content and metadata, each in one owner.

    Values: the state of a store is a finite set of ``StoredItem`` values. Within one owner, no two items have
    the same ``item_id``, and ``sequence`` increases in the order the items arrived. An item's content,
    ``digest`` and fixed metadata (``kind``, ``owner``, ``origin``) never change, except that ``replace_task`` gives a
    task item new files and ``replace_trajectory`` a trajectory item new content, and so a new ``digest``. Every
    operation names one owner
    and reads or writes only the items of that owner.

    Operations:

    * ``create(owner, items)`` stores each item, all or none. An item whose ID the owner stores with the same
      digest is unchanged; with another digest it is an ``ItemConflictError``, and nothing is stored. Bad metadata or
      content is a ``ValueError``, and nothing is stored.
      The store copies the directory of a task into the owner's task file partition (``task_partition``). A
      ``TaskFilesReference`` that the partition does not hold is a ``TaskFilesNotFoundError``.
      It returns the stored items in the order given, without their content; ``inserted`` marks those that this
      call stored.
    * ``read(owner, item_id)`` returns the item, or None.
    * ``query(owner, kind, scenario, origin, request_type, after, limit, content, group, benchmark, trajectory_set,
      id_prefix, before)`` returns the
      items of ``owner`` with ``sequence > after``, in sequence order, at most ``limit``, of ``kind`` and used by ``scenario``
      when those are given. With ``before``, a positive int, it returns the items with ``after < sequence < before``
      newest first: the last ``limit`` of them, so that a reader pages backward. ``origin`` and ``request_type`` keep only the record items that ``origin`` made and those
      of ``request_type``; they need ``kind="record"``. ``group``, a pair ``(key, value)``, keeps only the items of
      that group of ``groups``: the items with the string ``value`` under ``key`` in their metadata, or with no
      string there when ``value`` is None. ``benchmark`` keeps only the task items whose ``benchmarks`` metadata has
      that name, and ``trajectory_set`` only the trajectory items whose ``trajectory_sets`` metadata has it.
      ``id_prefix``, a non-empty string, keeps only the items whose ID starts with it. Without
      ``content``, each item's ``content`` is None, and the store does not read it. ``limit`` is from 1 to
      ``MAX_QUERY_LIMIT``.
    * ``count(owner, kind, scenario, origin, request_type, after)`` returns the number of items that ``query``
      with these filters and no limit gives.
    * ``last_sequence(owner, kind, scenario, origin, request_type)`` returns the largest sequence of those items,
      or 0 when there is none.
    * A scenario holds sets of items (``hold``, RFC #1420): benchmarks, which are sets of tasks, and trajectory
      sets (``held_sets``). It uses an item once for the item's own mark, when ``scenario`` is in its ``scenarios``
      metadata, and once for each set of the item that it holds. So a task in two held benchmarks has two uses, and
      a task can have a ``train`` use and an ``eval`` use.
    * ``scenario_items(owner, scenario, kinds, after, limit)`` returns the uses (``ItemUse``) by ``scenario`` of the
      items of ``kinds`` of ``owner``, with content, in the order of their sequences: the uses after ``after``, at
      most ``limit``. The store reads no item of another kind; without ``content``, each item's ``content`` is None,
      and the store does not read it. Each use has its own sequence, which increases across the store: a new use,
      also of an older item, and a use whose split changes get a new one. A trainer reads its scenario's items with
      it. With ``excluding_origin``, the record items that this scenario made are left out.
    * ``item_splits(owner, scenario, item_ids)`` maps each ID of ``item_ids`` that ``scenario`` uses to the set of
      the splits of its uses. An ID that the scenario does not use is not a key.
    * ``hold(owner, scenario, kind, name, split)`` makes ``scenario`` hold the set ``name`` of ``kind`` in ``split``
      and returns the ``ScenarioHold``. It writes no item. A scenario can hold one benchmark in both splits: the
      two holds are apart, and a hold that exists stays as it is.
    * ``release(owner, scenario, kind, name, split)`` ends the hold in ``split`` and its uses, and returns True, or
      returns False when the scenario does not hold the set in that split.
    * ``holds(owner, scenario)`` returns the holds of ``scenario``, in the order of their kinds and names.
    * ``sets(owner, kind, scenario, before, before_name, limit)`` returns the sets of ``kind`` (a key of
      ``HOLD_ITEM_KINDS``) that have an item of ``owner``, as ``ItemGroup`` with the set's name as ``value``, at most
      ``limit``. The order is newest first by ``first_sequence``, then by name in code point order: an item in
      several sets is the first item of each of them. With ``before``, it returns only the sets with
      ``first_sequence < before``. With ``before_name`` too, it also returns the sets with ``first_sequence ==
      before`` whose name follows ``before_name``. A caller that gives the ``first_sequence`` and the name of the last
      set of each page as ``before`` and ``before_name`` gets each set once. With ``scenario``, a set has only the
      items that the scenario uses, and a set without one is left out. The set listing route gives ``before_name``
      only when its client sends it, so an override of ``sets`` without it serves each other listing.
    * ``create_set(owner, kind, name, source_key, attributes)`` makes the stored set (``StoredSet``, RFC #2047)
      and returns it with True. ``name`` None gives the set a new UUID as its name. When the owner has a set of
      ``kind`` with ``source_key`` already, or with ``name``, the store writes nothing and returns that set with
      False: a create is safe to send again, and the writers of one source get one set. A ``name`` and a
      ``source_key`` that two different sets have are a ``ValueError``. The set needs no item, and the create writes
      no item.
    * ``stored_sets(owner, kind, names, source_key)`` returns the stored sets of ``kind`` of ``owner`` in name
      order: only those in ``names`` when it is given, and only the one with ``source_key`` when it is given.
    * ``update_set(owner, kind, name, attributes)`` replaces the attributes of the stored set and returns it, or
      returns None when the owner has no such stored set.
    * ``holding_scenarios(owner, kind, names)`` returns the scenarios that hold one of the sets ``names`` of
      ``kind``, in name order. A write that changes the items of a set wakes them.
    * ``last_use_sequence(owner, scenario)`` returns the sequence of the newest use by ``scenario``, or 0.
    * ``scenarios_with_records(owner)`` returns each scenario that uses a record item of ``owner``. A durable reader of record items keeps one cursor for each: a
      ``sequence`` orders the items of one scenario, and it does not order the items of several (RFC #1219).
    * ``record_watermarks(owner)`` maps each scenario of ``scenarios_with_records(owner)`` to the largest item
      ``sequence`` of the record items that it uses: the ``last_sequence(owner, kind="record", scenario=...)`` of each,
      in one read. A reader that keeps a cursor for each scenario queries only the scenarios whose watermark is past
      its cursor (RFC #1842).
    * ``update(owner, item_ids, patch)`` applies one JSON merge patch to the metadata of each item, all or none
      (``patched_metadata``). An unknown ID is an ``ItemNotFoundError``. It returns the updated items, without content.
    * ``replace_task(owner, item_id, files)`` gives the task item ``item_id`` new files. ``files`` is a task
      directory named ``item_id``, which the store copies into the owner's task file partition, or a
      ``TaskFilesReference`` to a directory named ``item_id`` that the partition holds. The item gets the digest of
      the files, and keeps its ID, sequence and metadata. When the digest changes, each use of the item gets a new use
      sequence, so a trainer reads the task again; the same files change nothing. It returns the item without
      content. An unknown ID is an ``ItemNotFoundError``; an item of another kind, or a directory of another name, is
      a ``ValueError``; a reference that the partition does not hold is a ``TaskFilesNotFoundError``. Nothing changes
      then. The files of the old digest stay, so a reader that opened them can go on.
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
      ``create`` can store a new item with the ID of a deleted item.
    * ``deleted_items(owner, kind, before, limit)`` returns the deleted items of ``owner``, of ``kind`` when it is
      given, by item sequence newest first: those with ``sequence < before`` when ``before`` is given, at most
      ``limit``.
    * ``read_deleted(owner, item_ids)`` returns the deleted item of each ID of ``item_ids`` that has one, each once,
      in the order given.
    * ``restore(owner, item_ids)`` makes each deleted item of ``item_ids`` an item again, all or none, and returns
      the items without content. An item comes back with its sequence, metadata, digest and content, and gets the
      uses that its metadata gives: its own ``scenarios`` and the holds of its sets. Each use gets a new use
      sequence, so a trainer reads the item again. An ID without a deleted item is an ``ItemNotFoundError``, and an
      ID that the owner stores as an item is an ``ItemConflictError``; nothing changes then.
    * ``purge(owner, item_id)`` removes the deleted item ``item_id`` for good and returns True, or returns False
      when there is none.
    * ``purge_deleted(time)`` purges each deleted item, across owners, deleted before ``time``, and returns their
      number.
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
    * ``prune_records(max_bytes)`` deletes the oldest record items of the source ``inference``, across owners, until
      those items hold at most ``max_bytes``, and returns their number. Each deleted item adds to the ``RecordLoss``
      of its origin scenario. It deletes no evaluation call and does not count its bytes. A store counts the bytes that it keeps for a record item: its row and the trajectory nodes that
      only it needs. A retry of a deleted record stores it again. A pruned item is gone for good: it does not become
      a deleted item.
    * ``record_loss(owner, scenario)`` returns the ``RecordLoss`` of the record items of ``owner`` that
      ``scenario`` made.
    * ``task_path(item)`` returns a local directory with the files of a task item.
    * ``rollout_call_totals(owner, scenario, evaluation_id, rollouts)`` returns the ``RolloutCallTotals`` of each
      rollout ``(task_index, repeat)`` of ``rollouts``, or of every rollout of the evaluation when ``rollouts`` is
      None, whose calls ``owner`` keeps (``sum_evaluation_calls`` of the evaluation calls that ``scenario`` made). A
      rollout without a kept call is no key. It returns None while the store does not know the totals of every
      call yet; the caller then adds up the calls. A store may keep totals that the writes update, so that the
      read does not grow with the calls.
    * ``write_rollout_call_totals(owner, scenario, evaluation_id, rollout, totals)`` makes ``totals`` the kept totals
      of one rollout, for a store that keeps them: a reader that added up the rollout's calls repairs the totals
      of calls that a writer without totals kept, such as an older Reef. It does nothing while
      ``rollout_call_totals`` gives None, or in a store that adds up its calls at each read.
    * ``record_links(owner, item_ids)`` maps each ID of ``item_ids`` that names a stored record item of ``owner``
      with a message list to its ``RecordLink``. The store links such an item into a trajectory when it creates
      it, by the rule of ``reef.core.trajectory.index`` among the earlier record items of the same link scope
      (``record_link_scope``), and the link never changes; a deleted ancestor is skipped. Other IDs are left out.
    * ``groups(owner, kind, key, before, limit)`` groups the items of ``owner`` and ``kind`` by the string under
      ``key`` in their metadata (``ItemGroup``). It returns the groups whose ``first_sequence`` is below ``before``,
      when given, newest first, at most ``limit``.
    * ``collections(owner)`` returns the ``TaskCollection`` values of ``owner``, in name order.
      ``write_collection(owner, collection)`` stores ``collection``, in place of the one with its name if there is one.
      ``delete_collection(owner, name)`` removes it and returns True, or returns False for an unknown name. No
      collection operation changes an item. The store keeps each collection as it is given; the service checks that
      the collections of an owner name each other without a cycle (``reef.control.operations.collections``).
    * ``maintain()`` does the store's periodic work: it deletes the job data directories that no job used for
      ``job_directory_ttl_seconds``, purges the items deleted ``DELETED_ITEM_TTL_SECONDS`` ago or earlier
      (``purge_deleted``), and a subclass can do more, such as moving content into segments. It changes no item.
      The data service calls it every few minutes.

    The store also keeps the data directory of each training job (``reef.storage.data.job_data``), one directory for each
    content, in the segment store ``job_directories``:

    * ``write_job_directory(data)`` writes the directory of ``data`` if the store does not hold it, records its use,
      and returns its reference.
    * ``write_job_directory_batches(data_id, batches, workers)`` does the same for the samples of ``batches``, which
      ``workers`` threads read at once, one batch each. The caller gives batches when the job's samples do not fit
      in memory together.
    * ``open_job_directory(value)`` gives the reference that ``JobDataRef.to_dict`` wrote, and records its use. It
      reads and copies no file.
    * The store is the ``JobDataReader`` of these references. ``job_directory(uri)`` gives the local copy of a
      directory, and ``job_task_paths(directory)`` the local directory of each of its tasks, ``TASK_PATH_READERS``
      at a time. A reference calls them when a component reads its ``path``, ``task_paths`` or ``read``.
    * ``delete_unused_job_directories(time)`` deletes each directory that no job used since ``time``, and returns
      their number.

    A subclass sets ``job_directories`` and ``job_directory_ttl_seconds``, and keeps the time of the last use of each
    directory, by its key:
    ``write_job_directory_use(key, time)``, ``job_directories_unused_since(time)`` and
    ``delete_job_directory_record(key)``. A store that other threads or processes share overrides
    ``delete_expired_job_directory``, so that the check of the last use and the delete are one step; the default
    needs its caller to run them alone. A write registers its use before it publishes the directory
    (``job_directory_use``), so a cleanup whose cutoff is at least ``job_directory_ttl_seconds`` old keeps it.

    The store checks the form of the metadata. It does not know the scenarios, so the service checks that
    ``scenarios`` names only scenarios of the owner.

    Purpose: a deployment names a subclass in ``storage.data_store``. The service builds it at startup and closes
    it at shutdown.
    """

    @classmethod
    @abstractmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        directory: Path,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> Self:
        """Build the store a deployment names.

        ``config`` is the plugin's own configuration. ``directory`` is the deployment's
        ``storage.agent_record_dir``, for local files. ``task_files`` keeps the directories of task items, in the
        partition of each owner (``task_partition``); the caller owns it and closes it. ``segments`` is the
        ``storage.segment_backend`` store, or None when it is unset; a store can keep large content there, in the
        partition of each owner. The data store owns it and closes it with itself. ``job_directory_ttl_seconds`` is
        ``storage.job_directory_ttl_s``, and ``job_data_writers`` is ``storage.job_data_writers``.
        """

    @abstractmethod
    def create(self, owner: str, items: Sequence[NewItem], *, generation: str | None = None) -> tuple[StoredItem, ...]:
        """Store each new item and give it its sequence, all or none.

        The store checks each ID that the owner holds: the same digest leaves the item unchanged, and another
        digest is an ``ItemConflictError``. It never replaces an item.
        """

    def replace_trajectories(self, owner: str, items: Iterable[NewItem], previous_ids: Sequence[str]) -> None:
        """Replace the items listed in ``previous_ids`` with the new trajectories in one transaction.

        The new and previous IDs must be disjoint. Removing an item removes it from every set that contains it.
        A retry can reuse a new ID with the same digest or name a previous ID that was already removed.
        If reading the input fails, the previous items stay visible.

        SQLite and PostgreSQL support this operation. Other storage plugins can implement it alongside ``create``.
        """
        raise NotImplementedError("the data store does not support atomic trajectory publication")

    @abstractmethod
    def scenario_generation(self, owner: str, scenario: str) -> str: ...

    @abstractmethod
    def prune_records(self, max_bytes: int) -> int: ...

    @abstractmethod
    def record_loss(self, owner: str, scenario: str) -> RecordLoss: ...

    @abstractmethod
    def rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollouts: Sequence[tuple[int, int]] | None
    ) -> dict[tuple[int, int], RolloutCallTotals] | None: ...

    @abstractmethod
    def write_rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollout: tuple[int, int], totals: RolloutCallTotals
    ) -> None: ...

    @abstractmethod
    def read(self, owner: str, item_id: str) -> StoredItem | None: ...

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
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        group: tuple[str, str | None] | None = None,
        benchmark: str | None = None,
        trajectory_set: str | None = None,
        id_prefix: str | None = None,
        before: int | None = None,
    ) -> tuple[StoredItem, ...]: ...

    @abstractmethod
    def count(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
    ) -> int: ...

    @abstractmethod
    def last_sequence(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
    ) -> int: ...

    @abstractmethod
    def scenario_items(
        self,
        owner: str,
        scenario: str,
        *,
        kinds: Sequence[str],
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        excluding_origin: str | None = None,
    ) -> tuple[ItemUse, ...]: ...

    @abstractmethod
    def item_splits(self, owner: str, scenario: str, item_ids: Sequence[str]) -> dict[str, frozenset[str]]: ...

    @abstractmethod
    def hold(self, owner: str, scenario: str, kind: str, name: str, split: str) -> ScenarioHold: ...

    @abstractmethod
    def release(self, owner: str, scenario: str, kind: str, name: str, split: str) -> bool: ...

    @abstractmethod
    def holds(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]: ...

    @abstractmethod
    def holding_scenarios(self, owner: str, kind: str, names: Sequence[str]) -> tuple[str, ...]: ...

    @abstractmethod
    def create_set(
        self,
        owner: str,
        kind: str,
        *,
        name: str | None = None,
        source_key: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredSet, bool]: ...

    @abstractmethod
    def stored_sets(
        self, owner: str, kind: str, *, names: Sequence[str] | None = None, source_key: str | None = None
    ) -> tuple[StoredSet, ...]: ...

    @abstractmethod
    def update_set(self, owner: str, kind: str, name: str, attributes: Mapping[str, Any]) -> StoredSet | None: ...

    @abstractmethod
    def last_use_sequence(self, owner: str, scenario: str) -> int: ...

    @abstractmethod
    def scenarios_with_records(self, owner: str) -> tuple[str, ...]: ...

    @abstractmethod
    def record_watermarks(self, owner: str) -> dict[str, int]: ...

    @abstractmethod
    def update(self, owner: str, item_ids: Sequence[str], patch: Mapping[str, Any]) -> tuple[StoredItem, ...]: ...

    @abstractmethod
    def replace_task(self, owner: str, item_id: str, files: Path | TaskFilesReference) -> StoredItem: ...

    @abstractmethod
    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem: ...

    @abstractmethod
    def delete(self, owner: str, item_id: str) -> bool: ...

    @abstractmethod
    def deleted_items(
        self, owner: str, *, kind: ItemKind | None = None, before: int | None = None, limit: int = MAX_QUERY_LIMIT
    ) -> tuple[DeletedItem, ...]: ...

    @abstractmethod
    def read_deleted(self, owner: str, item_ids: Sequence[str]) -> tuple[DeletedItem, ...]: ...

    @abstractmethod
    def restore(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]: ...

    @abstractmethod
    def purge(self, owner: str, item_id: str) -> bool: ...

    @abstractmethod
    def purge_deleted(self, time: float) -> int: ...

    @abstractmethod
    def delete_scenario(self, owner: str, scenario: str) -> int: ...

    @abstractmethod
    def task_path(self, item: StoredItem) -> Path: ...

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

    @abstractmethod
    def collections(self, owner: str) -> tuple[TaskCollection, ...]: ...

    @abstractmethod
    def write_collection(self, owner: str, collection: TaskCollection) -> None: ...

    @abstractmethod
    def delete_collection(self, owner: str, name: str) -> bool: ...

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, set[str]]:
        """Map each requested benchmark to the IDs of its current task items.

        A benchmark without any task items maps to an empty set. The owner must satisfy ``check_owner``,
        including when no benchmarks were requested.
        """
        check_owner(owner)
        found: dict[str, set[str]] = {benchmark: set() for benchmark in benchmarks}
        if not found:
            return found
        after = 0
        while page := self.query(owner, kind="task", after=after, limit=MAX_QUERY_LIMIT, content=False):
            for item in page:
                for benchmark in (held_sets(item.metadata) or ("", ()))[1]:
                    if benchmark in found:
                        found[benchmark].add(item.item_id)
            after = page[-1].sequence
        return found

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
        while page := self.query(owner, kind=kind, scenario=scenario, after=after, content=False):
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
        before: int | None = None,
        before_name: str | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ItemGroup, ...]:
        """The sets of ``kind`` that have an item of ``owner`` (see the class). The default reads every page of
        ``query`` of the set's item kind without content; a store can read the sets at once."""
        check_sets(owner, kind, scenario, before, before_name, limit)
        found: dict[str, ItemGroup] = {}
        after = 0
        while page := self.query(owner, kind=HOLD_ITEM_KINDS[kind], scenario=scenario, after=after, content=False):
            for item in page:
                for name in (held_sets(item.metadata) or ("", ()))[1]:
                    group = found.get(name)
                    found[name] = (
                        ItemGroup(name, 1, item.sequence, item.sequence, item.metadata)
                        if group is None
                        else replace(group, item_count=group.item_count + 1, last_sequence=item.sequence)
                    )
            after = page[-1].sequence
        in_order = sorted(found.items(), key=lambda named: (-named[1].first_sequence, named[0]))
        return tuple(
            group
            for name, group in in_order
            if before is None
            or group.first_sequence < before
            or (before_name is not None and group.first_sequence == before and name > before_name)
        )[:limit]

    def maintain(self) -> None:
        """Do the store's periodic work: delete the job data directories that no job used for the time to live, and
        purge the items deleted ``DELETED_ITEM_TTL_SECONDS`` ago or earlier."""
        now = time.time()
        self.delete_unused_job_directories(now - self.job_directory_ttl_seconds)
        self.purge_deleted(now - DELETED_ITEM_TTL_SECONDS)

    #: The segment store of the job data directories.
    job_directories: SegmentStore
    #: The task file store, which keeps the directory of each task that a job data directory names.
    task_files: TaskFileStore
    #: How long the store keeps a job data directory that no job used, in seconds.
    job_directory_ttl_seconds: float
    #: The batches that ``write_job_directory_batches`` reads at the same time, a positive int.
    job_data_writers: int

    @abstractmethod
    def write_job_directory_use(self, key: str, time: float) -> None: ...

    @abstractmethod
    def job_directories_unused_since(self, time: float) -> tuple[str, ...]: ...

    @abstractmethod
    def delete_job_directory_record(self, key: str) -> None: ...

    @contextmanager
    def job_directory_use(self, key: str) -> Iterator[None]:
        """Record a use of ``key`` now, run the block, and record a use again when the block ends.

        The first use commits before the block publishes the directory. So a cleanup finds the files of a
        publication that failed after it wrote them, and a cleanup that runs meanwhile keeps a directory whose use
        is newer than its cutoff.
        """
        self.write_job_directory_use(key, time.time())
        yield
        self.write_job_directory_use(key, time.time())

    def delete_expired_job_directory(self, key: str, cutoff: float) -> bool:
        """Remove an expired directory and its use record. Return whether it was removed."""
        if key not in self.job_directories_unused_since(cutoff):
            return False
        self.remove_job_directory(key)
        return True

    def remove_job_directory(self, key: str) -> None:
        """Remove the directory before forgetting its key, so cleanup can retry a failed removal."""
        self.job_directories.delete_directory(f"{JOB_DATA_PREFIX}/{key}")
        self.delete_job_directory_record(key)

    def write_job_directory(self, data: JobData) -> JobDataRef:
        key = job_data_key(data)
        name = f"{JOB_DATA_PREFIX}/{key}"
        with self.job_directory_use(key):
            uri = self.job_directories.read_directory_uri(name)
            if uri is None:
                with tempfile.TemporaryDirectory() as staging:
                    directory = Path(staging) / key
                    write_job_data(data, directory)
                    uri = self.job_directories.write_directory(name, directory)
        return JobDataRef(uri, key, data.data_id, data.sample_count, job_data_kind(data), self)

    def write_job_directory_batches(
        self, data_id: str, batches: SampleBatches, workers: int | None = None
    ) -> JobDataRef:
        """The reference of the job data directory of ``batches``, under the data ID ``data_id``.

        ``workers`` threads, or ``job_data_writers`` when it is None, read the batches at once (``write_job_data_batches``), so the call holds at most
        ``workers`` batches. The key is known only after the last batch, so the call always writes a local
        directory, and keeps it in the segment store only when the store does not hold that key yet
        (``job_directory_use``).

        It raises what ``write_job_data_batches`` raises, and then writes nothing to the segment store.
        """
        with tempfile.TemporaryDirectory() as staging:
            directory = Path(staging) / "job-data"
            written = write_job_data_batches(batches, directory, self.job_data_writers if workers is None else workers)
            name = f"{JOB_DATA_PREFIX}/{written.key}"
            with self.job_directory_use(written.key):
                uri = self.job_directories.read_directory_uri(name)
                if uri is None:
                    uri = self.job_directories.write_directory(name, directory)
        return JobDataRef(uri, written.key, data_id, written.sample_count, written.kind, self)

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

    def job_directory(self, uri: str) -> Path:
        return self.job_directories.open_directory(uri)

    def job_task_paths(self, directory: Path) -> tuple[Path, ...]:
        files = job_task_files(directory)
        if not files:
            return ()
        with ThreadPoolExecutor(max_workers=TASK_PATH_READERS) as readers:
            return tuple(readers.map(lambda task: self.task_files.path(task.partition, task.digest), files))

    def open_job_directory(self, value: Mapping[str, Any]) -> JobDataRef:
        ref = JobDataRef.from_dict(value, self)
        self.write_job_directory_use(ref.key, time.time())
        return ref

    def open_training_job(self, job_id: str, scenario: str, payload: JobPayload) -> TrainingJob:
        """Bind a queued job to this store and record the directory use once."""
        return TrainingJob(
            job_id,
            payload.backend,
            payload.start,
            self.open_job_directory(payload.data),
            payload.parameters,
            scenario=scenario,
            request_id=None if payload.request is None else payload.request.id,
            component=payload.component,
            previous_job_id=payload.previous_job_id,
            train_from_artifact_id=payload.train_from_artifact_id,
            model=payload.model,
        )

    def delete_unused_job_directories(self, time: float) -> int:
        unused = self.job_directories_unused_since(time)
        return sum(self.delete_expired_job_directory(key, time) for key in unused)

    @abstractmethod
    def close(self) -> None:
        """Release the store's resources. A second call does nothing."""


def generation_origin(
    prepared: Sequence[tuple[NewItem, Mapping[str, Any], str]], generation: str | None
) -> str | None:
    """The origin scenario whose ``generation`` a ``create`` of ``prepared`` checks, or None without a generation.

    Raise ``ValueError`` unless every item is a record item of one origin scenario.
    """
    if generation is None:
        return None
    origins = {metadata["origin"]["scenario"] for _, metadata, _ in prepared if metadata["kind"] == "record"}
    if len(origins) != 1 or any(metadata["kind"] != "record" for _, metadata, _ in prepared):
        raise ValueError("a create with a generation writes record items of one origin scenario")
    return origins.pop()


def replaced_task_digest(
    owner: str, item: StoredItem, files: Path | TaskFilesReference, task_files: TaskFileStore
) -> str:
    """The digest of the task files ``files`` that ``replace_task`` gives the stored ``item``, after it copied a
    directory into the owner's task file partition, or checked that the partition holds the directory of a reference.
    Raise ``ValueError`` unless ``item`` is a task item and ``files`` is a directory named after it or a reference;
    raise ``TaskFilesNotFoundError`` for a reference that the partition does not hold."""
    if item.metadata["kind"] != "task":
        raise ValueError(
            f"item {item.item_id!r} is a {item.metadata['kind']} item; only a task's files can be replaced"
        )
    return ITEM_KIND_RULES["task"].stored_digest(owner, item.item_id, files, item.metadata, task_files)


def replaced_trajectory_digest(item: StoredItem, content: Mapping[str, Any], task_files: TaskFileStore) -> str:
    """The digest of the content ``content`` that ``replace_trajectory`` gives the stored ``item``. Raise
    ``ValueError`` unless ``item`` is a trajectory item and ``content`` follows the rules of a trajectory's content."""
    if item.metadata["kind"] != "trajectory":
        raise ValueError(
            f"item {item.item_id!r} is a {item.metadata['kind']} item; only a trajectory's content can be replaced"
        )
    rules = ITEM_KIND_RULES["trajectory"]
    return rules.stored_digest(item.owner, item.item_id, content, item.metadata, task_files)


def prepared_items(
    owner: str, items: Sequence[NewItem], task_files: TaskFileStore
) -> list[tuple[NewItem, dict[str, Any], str]]:
    """Check a ``create`` call and return each item with its created metadata and digest.

    Each item's content follows the rules of its kind (``ITEM_KIND_RULES``). A task directory is copied into the
    owner's task file partition, so its digest names stored files. The copy happens before the store checks for
    conflicts; files are kept by digest, so a refused call leaves at most an unused copy. Raise ``ValueError`` for
    an invalid owner, ID, metadata or content, or for an ID given twice, and ``TaskFilesNotFoundError`` for a task
    reference that the owner's partition does not hold.
    """
    check_owner(owner)
    prepared: list[tuple[NewItem, dict[str, Any], str]] = []
    seen: set[str] = set()
    for item in items:
        check_item_id(item.item_id)
        if item.item_id in seen:
            raise ValueError(f"item {item.item_id!r} is given twice")
        seen.add(item.item_id)
        metadata = created_metadata(owner, item.metadata)
        rules = ITEM_KIND_RULES[metadata["kind"]]
        prepared.append((item, metadata, rules.stored_digest(owner, item.item_id, item.content, metadata, task_files)))
    return prepared


def item_snapshot(item: StoredItem, *, content: bool) -> StoredItem:
    """An independent copy of the requested fields of a memory-store item."""
    return replace(
        item, metadata=copy.deepcopy(item.metadata), content=copy.deepcopy(item.content) if content else None
    )


class MemoryDataStore(DataStore):
    """A data store in memory, for tests and for a deployment that keeps nothing.

    It keeps the items of each owner in a dict from ID to item, the split and the sequence of each use (``uses``,
    by owner, item, scenario, held set and split, where "" stands for the item's own mark), the holds
    (``held``, by owner, scenario, kind, name and split), and the next sequence, which items and uses share. Task directories go to the task file store that it
    is given. ``trajectories`` links the record items of each owner and link scope (``record_link_scope``) as
    they are created; a deleted item stays there as a link of later calls. ``deleted`` keeps the deleted items of
    each owner by ID, each with its content and the time of its delete.
    """

    def __init__(
        self,
        task_files: TaskFileStore,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> None:
        self.task_files = task_files
        self.private_job_directory = Path(tempfile.mkdtemp(prefix="reef-job-directories-"))
        self.job_directories = LocalSegmentStore(self.private_job_directory)
        self.job_directory_lock = RLock()
        self.job_directory_ttl_seconds = job_directory_ttl_seconds
        self.job_data_writers = job_data_writers
        self.job_directory_uses: dict[str, float] = {}
        self.items: dict[str, dict[str, StoredItem]] = {}
        self.trajectories: dict[tuple[str, str], TrajectoryIndex] = {}
        self.uses: dict[tuple[str, str, str, str, str], int] = {}
        self.held: set[tuple[str, str, str, str, str]] = set()
        self.set_objects: dict[tuple[str, str, str], StoredSet] = {}
        self.generations: dict[tuple[str, str], str] = {}
        self.losses: dict[tuple[str, str], RecordLoss] = {}
        self.stored_collections: dict[str, dict[str, TaskCollection]] = {}
        self.deleted: dict[str, dict[str, tuple[StoredItem, float]]] = {}
        self.next_sequence = 1

    def take_sequence(self) -> int:
        """The next sequence of an item or a use."""
        self.next_sequence += 1
        return self.next_sequence - 1

    def write_uses(self, owner: str, item_id: str, metadata: Mapping[str, Any] | None) -> None:
        """Make the uses of the item those that ``metadata`` gives: its own marks, and the holds of its sets
        (``held_sets``). None stands for an item that is gone. An unchanged use keeps its sequence, and a new one
        gets its own."""
        wanted: set[tuple[str, str, str]] = set()
        if metadata is not None:
            wanted.update((scenario, "", split) for scenario, split in metadata["scenarios"].items())
            kind, names = held_sets(metadata) or ("", ())
            for hold_owner, scenario, hold_kind, name, split in self.held:
                if (hold_owner, hold_kind) == (owner, kind) and name in names:
                    wanted.add((scenario, name, split))
        for key in [key for key in self.uses if key[:2] == (owner, item_id) and key[2:] not in wanted]:
            self.uses.pop(key)
        for use in sorted(wanted):
            if (owner, item_id, *use) not in self.uses:
                self.uses[(owner, item_id, *use)] = self.take_sequence()

    def set_items(self, owner: str, kind: str, name: str) -> list[StoredItem]:
        """The items of ``owner`` in the set ``name`` of ``kind`` (``held_sets``), in the order that they arrived."""
        return [
            item
            for item in self.items.get(owner, {}).values()
            if item.kind == HOLD_ITEM_KINDS[kind] and name in (held_sets(item.metadata) or ("", ()))[1]
        ]

    def item_splits(self, owner: str, scenario: str, item_ids: Sequence[str]) -> dict[str, frozenset[str]]:
        check_owner(owner)
        wanted = set(item_ids)
        found: dict[str, set[str]] = {}
        for use_owner, item_id, use_scenario, _, split in self.uses:
            if use_owner == owner and use_scenario == scenario and item_id in wanted:
                found.setdefault(item_id, set()).add(split)
        return {item_id: frozenset(splits) for item_id, splits in found.items()}

    def hold(self, owner: str, scenario: str, kind: str, name: str, split: str) -> ScenarioHold:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        self.held.add((owner, scenario, kind, name, split))
        members = self.set_items(owner, kind, name)
        for item in members:
            self.write_uses(owner, item.item_id, item.metadata)
        return ScenarioHold(scenario, kind, name, split, len(members))

    def release(self, owner: str, scenario: str, kind: str, name: str, split: str) -> bool:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        if (owner, scenario, kind, name, split) not in self.held:
            return False
        self.held.remove((owner, scenario, kind, name, split))
        for item in self.set_items(owner, kind, name):
            self.write_uses(owner, item.item_id, item.metadata)
        return True

    def holds(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]:
        check_owner(owner)
        return tuple(
            ScenarioHold(scenario, kind, name, split, len(self.set_items(owner, kind, name)))
            for hold_owner, hold_scenario, kind, name, split in sorted(self.held)
            if hold_owner == owner and hold_scenario == scenario
        )

    def holding_scenarios(self, owner: str, kind: str, names: Sequence[str]) -> tuple[str, ...]:
        check_owner(owner)
        return tuple(
            sorted(
                {
                    scenario
                    for hold_owner, scenario, hold_kind, name, _ in self.held
                    if (hold_owner, hold_kind) == (owner, kind) and name in names
                }
            )
        )

    def create_set(
        self,
        owner: str,
        kind: str,
        *,
        name: str | None = None,
        source_key: str | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> tuple[StoredSet, bool]:
        check_owner(owner)
        check_set_key(kind, name, source_key)
        checked = check_set_attributes({} if attributes is None else attributes)
        named = None if name is None else self.set_objects.get((owner, kind, name))
        keyed = self.stored_sets(owner, kind, source_key=source_key) if source_key is not None else ()
        found = existing_set(named, keyed[0] if keyed else None)
        if found is not None:
            return found, False
        made = StoredSet(kind, name or str(uuid.uuid4()), source_key, checked, time.time())
        self.set_objects[(owner, kind, made.name)] = made
        return made, True

    def stored_sets(
        self, owner: str, kind: str, *, names: Sequence[str] | None = None, source_key: str | None = None
    ) -> tuple[StoredSet, ...]:
        check_owner(owner)
        check_set_key(kind, None, source_key)
        wanted = None if names is None else set(names)
        return tuple(
            stored
            for (set_owner, set_kind, name), stored in sorted(self.set_objects.items())
            if (set_owner, set_kind) == (owner, kind)
            and (wanted is None or name in wanted)
            and (source_key is None or stored.source_key == source_key)
        )

    def update_set(self, owner: str, kind: str, name: str, attributes: Mapping[str, Any]) -> StoredSet | None:
        check_owner(owner)
        check_set_key(kind, name, None)
        checked = check_set_attributes(attributes)
        stored = self.set_objects.get((owner, kind, name))
        if stored is None:
            return None
        self.set_objects[(owner, kind, name)] = replace(stored, attributes=checked)
        return self.set_objects[(owner, kind, name)]

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        directory: Path,
        task_files: TaskFileStore,
        segments: SegmentStore | None,
        job_directory_ttl_seconds: float = JOB_DIRECTORY_TTL_SECONDS,
        job_data_writers: int = JOB_DATA_WRITERS,
    ) -> Self:
        if config:
            raise PluginConfigError(f"MemoryDataStore takes no config, got {', '.join(sorted(map(str, config)))}")
        return cls(task_files, job_directory_ttl_seconds, job_data_writers)

    def write_job_directory_use(self, key: str, time: float) -> None:
        with self.job_directory_lock:
            self.job_directory_uses[key] = max(time, self.job_directory_uses.get(key, time))

    def job_directories_unused_since(self, time: float) -> tuple[str, ...]:
        with self.job_directory_lock:
            return tuple(key for key, last_used in self.job_directory_uses.items() if last_used < time)

    def delete_job_directory_record(self, key: str) -> None:
        with self.job_directory_lock:
            self.job_directory_uses.pop(key, None)

    def delete_expired_job_directory(self, key: str, cutoff: float) -> bool:
        with self.job_directory_lock:
            if self.job_directory_uses.get(key, cutoff) >= cutoff:
                return False
            self.remove_job_directory(key)
            return True

    def create(self, owner: str, items: Sequence[NewItem], *, generation: str | None = None) -> tuple[StoredItem, ...]:
        prepared = prepared_items(owner, items, self.task_files)
        origin = generation_origin(prepared, generation)
        if origin is not None and self.generations.get((owner, origin)) != generation:
            raise ScenarioArchivedError(f"generation {generation!r} of {origin!r} is no longer current")
        stored = self.items.setdefault(owner, {})
        for entry in prepared:
            existing = stored.get(entry[0].item_id)
            if existing is not None and existing.digest != entry[2]:
                raise ItemConflictError(f"item {entry[0].item_id!r} of {owner!r} is stored with other content")
        result: list[StoredItem] = []
        for item, metadata, digest in prepared:
            existing = stored.get(item.item_id)
            if existing is not None:
                result.append(existing)
                continue
            content = copy.deepcopy(dict(item.content)) if isinstance(item.content, Mapping) else None
            created = StoredItem(self.take_sequence(), owner, item.item_id, metadata, digest, content)
            stored[item.item_id] = created
            self.write_uses(owner, item.item_id, metadata)
            if content is not None and metadata["kind"] == "record" and content["request_type"] == "inference":
                scenario = metadata["origin"]["scenario"]
                self.trajectories.setdefault((owner, record_link_scope(metadata)), TrajectoryIndex()).add(
                    AgentRecord.create(
                        scenario=scenario,
                        request_type=RequestType.INFERENCE,
                        payload=content["payload"],
                        agent_record_id=item.item_id,
                        artifact_id=stored_record_artifact_id(content, content["payload"]),
                    ),
                    named_parent=declared_item_id(content["payload"], metadata),
                )
            result.append(replace(created, inserted=True))
        return tuple(item_snapshot(item, content=False) for item in result)

    def read(self, owner: str, item_id: str) -> StoredItem | None:
        check_owner(owner)
        item = self.items.get(owner, {}).get(item_id)
        return None if item is None else item_snapshot(item, content=True)

    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        check_owner(owner)
        stored = self.items.get(owner, {})
        found = (stored[item_id] for item_id in dict.fromkeys(item_ids) if item_id in stored)
        return tuple(item_snapshot(item, content=content) for item in found)

    def query(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        group: tuple[str, str | None] | None = None,
        benchmark: str | None = None,
        trajectory_set: str | None = None,
        id_prefix: str | None = None,
        before: int | None = None,
    ) -> tuple[StoredItem, ...]:
        check_query(
            owner,
            kind,
            scenario,
            after,
            limit,
            origin=origin,
            request_type=request_type,
            group=group,
            benchmark=benchmark,
            trajectory_set=trajectory_set,
            id_prefix=id_prefix,
            before=before,
        )
        wanted_sets = {
            set_kind: name
            for set_kind, name in (("benchmark", benchmark), ("trajectory_set", trajectory_set))
            if name is not None
        }
        matched = sorted(
            (
                item
                for item in self.matching(owner, kind, scenario, origin, request_type, after)
                if (group is None or group_value(item.metadata, group[0]) == group[1])
                and all(in_set(item.metadata, set_kind, name) for set_kind, name in wanted_sets.items())
                and (id_prefix is None or item.item_id.startswith(id_prefix))
                and (before is None or item.sequence < before)
            ),
            key=lambda item: item.sequence,
            reverse=before is not None,
        )
        return tuple(item_snapshot(item, content=content) for item in matched[:limit])

    def count(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
        after: int = 0,
    ) -> int:
        check_filters(owner, kind, scenario, origin, request_type, after)
        return sum(1 for _ in self.matching(owner, kind, scenario, origin, request_type, after))

    def last_sequence(
        self,
        owner: str,
        *,
        kind: ItemKind | None = None,
        scenario: str | None = None,
        origin: str | None = None,
        request_type: str | None = None,
    ) -> int:
        check_filters(owner, kind, scenario, origin, request_type, 0)
        return max(
            (item.sequence for item in self.matching(owner, kind, scenario, origin, request_type, 0)), default=0
        )

    def matching(
        self,
        owner: str,
        kind: ItemKind | None,
        scenario: str | None,
        origin: str | None,
        request_type: str | None,
        after: int,
    ) -> Iterator[StoredItem]:
        """The items of ``owner`` that the filters of ``query`` keep, in no order."""
        used = {
            item_id
            for use_owner, item_id, use_scenario, _, _ in self.uses
            if (use_owner, use_scenario) == (owner, scenario)
        }
        for item in self.items.get(owner, {}).values():
            if (
                item.sequence > after
                and (kind is None or item.kind == kind)
                and (scenario is None or item.item_id in used)
                and (origin is None or item.metadata["origin"]["scenario"] == origin)
                and (request_type is None or (item.content or {}).get("request_type") == request_type)
            ):
                yield item

    def scenario_items(
        self,
        owner: str,
        scenario: str,
        *,
        kinds: Sequence[str],
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        excluding_origin: str | None = None,
    ) -> tuple[ItemUse, ...]:
        check_query(owner, None, scenario, after, limit)
        stored = self.items.get(owner, {})
        used = sorted(
            (sequence, item_id, split, held_set)
            for (use_owner, item_id, use_scenario, held_set, split), sequence in self.uses.items()
            if use_owner == owner
            and use_scenario == scenario
            and sequence > after
            and stored[item_id].kind in kinds
            and (excluding_origin is None or not item_id.startswith(f"{excluding_origin}/"))
        )
        return tuple(
            ItemUse(
                sequence,
                item_snapshot(stored[item_id], content=content),
                split,
                held_set or None,
            )
            for sequence, item_id, split, held_set in used[:limit]
        )

    def scenarios_with_records(self, owner: str) -> tuple[str, ...]:
        check_owner(owner)
        stored = self.items.get(owner, {})
        return tuple(
            sorted(
                {
                    use_scenario
                    for (use_owner, item_id, use_scenario, _, _) in self.uses
                    if use_owner == owner and stored[item_id].kind == "record"
                }
            )
        )

    def record_watermarks(self, owner: str) -> dict[str, int]:
        check_owner(owner)
        stored = self.items.get(owner, {})
        watermarks: dict[str, int] = {}
        for use_owner, item_id, use_scenario, _, _ in self.uses:
            if use_owner == owner and stored[item_id].kind == "record":
                watermarks[use_scenario] = max(watermarks.get(use_scenario, 0), stored[item_id].sequence)
        return dict(sorted(watermarks.items()))

    def last_use_sequence(self, owner: str, scenario: str) -> int:
        return max(
            (
                sequence
                for (use_owner, _, use_scenario, _, _), sequence in self.uses.items()
                if use_owner == owner and use_scenario == scenario
            ),
            default=0,
        )

    def update(self, owner: str, item_ids: Sequence[str], patch: Mapping[str, Any]) -> tuple[StoredItem, ...]:
        check_owner(owner)
        stored = self.items.get(owner, {})
        missing = [item_id for item_id in item_ids if item_id not in stored]
        if missing:
            raise ItemNotFoundError(f"{owner!r} stores no item {missing[0]!r}")
        updated = [
            StoredItem(
                stored[item_id].sequence,
                owner,
                item_id,
                patched_metadata(stored[item_id].metadata, patch),
                stored[item_id].digest,
                stored[item_id].content,
            )
            for item_id in dict.fromkeys(item_ids)
        ]
        for item in updated:
            stored[item.item_id] = item
            self.write_uses(owner, item.item_id, item.metadata)
        return tuple(item_snapshot(item, content=False) for item in updated)

    def replace_task(self, owner: str, item_id: str, files: Path | TaskFilesReference) -> StoredItem:
        check_owner(owner)
        stored = self.items.get(owner, {})
        item = stored.get(item_id)
        if item is None:
            raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
        digest = replaced_task_digest(owner, item, files, self.task_files)
        if digest != item.digest:
            item = replace(item, digest=digest)
            stored[item_id] = item
            for key in sorted(key for key in self.uses if key[:2] == (owner, item_id)):
                self.uses[key] = self.take_sequence()
        return item_snapshot(item, content=False)

    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem:
        check_owner(owner)
        stored = self.items.get(owner, {})
        item = stored.get(item_id)
        if item is None:
            raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
        digest = replaced_trajectory_digest(item, content, self.task_files)
        if digest != item.digest:
            item = replace(item, digest=digest, content=copy.deepcopy(dict(content)))
            stored[item_id] = item
            for key in sorted(key for key in self.uses if key[:2] == (owner, item_id)):
                self.uses[key] = self.take_sequence()
        return item_snapshot(item, content=False)

    def delete(self, owner: str, item_id: str) -> bool:
        check_owner(owner)
        item = self.items.get(owner, {}).pop(item_id, None)
        if item is None:
            return False
        self.write_uses(owner, item_id, None)
        self.deleted.setdefault(owner, {})[item_id] = (item, time.time())
        return True

    def deleted_items(
        self, owner: str, *, kind: ItemKind | None = None, before: int | None = None, limit: int = MAX_QUERY_LIMIT
    ) -> tuple[DeletedItem, ...]:
        check_deleted_listing(owner, kind, before, limit)
        found = sorted(
            (
                (item, deleted_at)
                for item, deleted_at in self.deleted.get(owner, {}).values()
                if (kind is None or item.kind == kind) and (before is None or item.sequence < before)
            ),
            key=lambda entry: entry[0].sequence,
            reverse=True,
        )
        return tuple(DeletedItem(item_snapshot(item, content=False), deleted_at) for item, deleted_at in found[:limit])

    def read_deleted(self, owner: str, item_ids: Sequence[str]) -> tuple[DeletedItem, ...]:
        check_owner(owner)
        deleted = self.deleted.get(owner, {})
        return tuple(
            DeletedItem(item_snapshot(deleted[item_id][0], content=False), deleted[item_id][1])
            for item_id in dict.fromkeys(item_ids)
            if item_id in deleted
        )

    def restore(self, owner: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        check_owner(owner)
        deleted, stored = self.deleted.get(owner, {}), self.items.setdefault(owner, {})
        wanted = list(dict.fromkeys(item_ids))
        missing = [item_id for item_id in wanted if item_id not in deleted]
        if missing:
            raise ItemNotFoundError(f"{owner!r} has no deleted item {missing[0]!r}")
        taken = [item_id for item_id in wanted if item_id in stored]
        if taken:
            raise ItemConflictError(f"{owner!r} stores an item {taken[0]!r}, so its deleted item cannot come back")
        restored = [deleted.pop(item_id)[0] for item_id in wanted]
        for item in restored:
            stored[item.item_id] = item
            self.write_uses(owner, item.item_id, item.metadata)
        return tuple(item_snapshot(item, content=False) for item in restored)

    def purge(self, owner: str, item_id: str) -> bool:
        check_owner(owner)
        return self.deleted.get(owner, {}).pop(item_id, None) is not None

    def purge_deleted(self, time: float) -> int:
        purged = 0
        for deleted in self.deleted.values():
            for item_id in [item_id for item_id, (_, deleted_at) in deleted.items() if deleted_at < time]:
                deleted.pop(item_id)
                purged += 1
        return purged

    def delete_scenario(self, owner: str, scenario: str) -> int:
        check_owner(owner)
        stored = self.items.get(owner, {})
        used = [item for item in stored.values() if scenario in item.scenarios]
        self.held = {hold for hold in self.held if hold[:2] != (owner, scenario)}
        for use in [use for use in self.uses if (use[0], use[2]) == (owner, scenario)]:
            self.uses.pop(use)
        for item in used:
            scenarios = {name: split for name, split in item.scenarios.items() if name != scenario}
            stored[item.item_id] = replace(item, metadata={**item.metadata, "scenarios": scenarios})
        deleted = self.deleted.get(owner, {})
        for item_id, (item, deleted_at) in list(deleted.items()):
            if scenario in item.scenarios:
                scenarios = {name: split for name, split in item.scenarios.items() if name != scenario}
                deleted[item_id] = (replace(item, metadata={**item.metadata, "scenarios": scenarios}), deleted_at)
        self.generations.pop((owner, scenario), None)
        return len(used)

    def scenario_generation(self, owner: str, scenario: str) -> str:
        check_owner(owner)
        check_owner(scenario)
        return self.generations.setdefault((owner, scenario), uuid.uuid4().hex)

    def prune_records(self, max_bytes: int) -> int:
        records = sorted(
            (
                item
                for stored in self.items.values()
                for item in stored.values()
                if item.kind == "record" and record_source(item.metadata) == "inference"
            ),
            key=lambda item: item.sequence,
        )
        sizes = {item.sequence: len(canonical_json(item.content or {}).encode("utf-8")) for item in records}
        excess = sum(sizes.values()) - max_bytes
        evicted = 0
        for item in records:
            if excess <= 0:
                break
            excess -= sizes[item.sequence]
            self.delete(item.owner, item.item_id)
            key = (item.owner, item.metadata["origin"]["scenario"])
            loss = self.losses.get(key, RecordLoss())
            self.losses[key] = RecordLoss(
                loss.record_count + 1,
                loss.body_bytes + sizes[item.sequence],
                loss.first_sequence or item.sequence,
                item.sequence,
            )
            evicted += 1
        return evicted

    def record_loss(self, owner: str, scenario: str) -> RecordLoss:
        check_owner(owner)
        return self.losses.get((owner, scenario), RecordLoss())

    def rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollouts: Sequence[tuple[int, int]] | None
    ) -> dict[tuple[int, int], RolloutCallTotals] | None:
        check_owner(owner)
        wanted = None if rollouts is None else set(rollouts)
        summed = sum_evaluation_calls(item.metadata for item in self.items.get(owner, {}).values())
        return {
            (task_index, repeat): totals
            for (origin, evaluation, task_index, repeat), totals in summed.items()
            if (origin, evaluation) == (scenario, evaluation_id) and (wanted is None or (task_index, repeat) in wanted)
        }

    def write_rollout_call_totals(
        self, owner: str, scenario: str, evaluation_id: str, rollout: tuple[int, int], totals: RolloutCallTotals
    ) -> None:
        # The store adds up its calls at each read, so it keeps no totals to repair.
        check_owner(owner)

    def task_path(self, item: StoredItem) -> Path:
        if item.kind != "task":
            raise ValueError(f"item {item.item_id!r} is a {item.kind}, not a task")
        return self.task_files.path(task_partition(item.owner), item.digest)

    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]:
        check_owner(owner)
        stored = self.items.get(owner, {})
        links: dict[str, RecordLink] = {}
        for item_id in item_ids:
            item = stored.get(item_id)
            if item is None or item.kind != "record":
                continue
            index = self.trajectories.get((owner, record_link_scope(item.metadata)))
            call = None if index is None else index.calls.get(item_id)
            if index is None or call is None:
                continue
            parent = call.parent
            while parent is not None and parent not in stored:
                parent = index.calls[parent].parent
            links[item_id] = RecordLink(parent, call.entry_count)
        return links

    def collections(self, owner: str) -> tuple[TaskCollection, ...]:
        check_owner(owner)
        stored = self.stored_collections.get(owner, {})
        return tuple(stored[name] for name in sorted(stored))

    def write_collection(self, owner: str, collection: TaskCollection) -> None:
        check_owner(owner)
        self.stored_collections.setdefault(owner, {})[collection.name] = collection

    def delete_collection(self, owner: str, name: str) -> bool:
        check_owner(owner)
        return self.stored_collections.get(owner, {}).pop(name, None) is not None

    def close(self) -> None:
        if self.private_job_directory.exists():
            shutil.rmtree(self.private_job_directory)

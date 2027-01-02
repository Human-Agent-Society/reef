"""The writes of the items of the SQL data store: creates, with their group commit, updates and replaces."""

from __future__ import annotations

import json
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock
from typing import Any

from sqlalchemy import Select, bindparam, delete, insert, select, update
from sqlalchemy.engine import Connection

from reef.core.trajectory.atif_calls import call_shape
from reef.core.trajectory.index import CreateValues, ParentCandidate, RecentRequestValues, call_key
from reef.core.work.data import check_owner
from reef.protocol.base import ReefError, canonical_json
from reef.storage.data.item_kinds import TaskFilesReference
from reef.storage.data.item_writes import (
    check_record_artifact,
    generation_origin,
    prepared_items,
    replaced_task_digest,
    replaced_trajectory_digest,
)
from reef.storage.data.items import (
    ItemConflictError,
    ItemDigestConflictError,
    ItemNotFoundError,
    ItemRevisionConflictError,
    NewItem,
    ScenarioArchivedError,
    StoredItem,
    check_expected_digest,
    check_expected_revisions,
)
from reef.storage.data.metadata import (
    ListChange,
    changed_lists,
    check_item_id,
    declared_item_id,
    patched_metadata,
    record_link_scope,
)
from reef.storage.data.segments import SegmentLine
from reef.storage.data.sets import SET_KEYS, check_expected_instances, check_set_key, held_sets
from reef.storage.sql.data.call_totals import CallTotals
from reef.storage.sql.data.database import SQLDataDatabase, stored_items
from reef.storage.sql.data.deletes import ItemDeletes, stored_item
from reef.storage.sql.data.sets import HOLDS_LOCK, ItemSets
from reef.storage.sql.data.trajectory_nodes import NewNode, node_call, trajectory_json
from reef.storage.sql.data.uses import SQLItemUses, scenarios_of
from reef.storage.sql.tables import batches


class UnlockedRowError(ReefError):
    """Another write stored or deleted an item before this write locked its rows. Rows are locked in ID order, so the
    write releases its locks and takes them all again. Every caller of ``write_creates`` catches it."""


#: The content bytes of the new trajectory items of one ``create`` call from which the call writes them as a segment.
CREATE_SEGMENT_BYTES = 2**20
#: The most items that one transaction of a group commit writes.
GROUP_COMMIT_ITEMS = 200


def trajectory_batches[T](values: Iterable[tuple[T, int]]) -> Iterator[list[T]]:
    """Yield a batch when it reaches the byte or item limit. Keep each trajectory in one batch."""
    batch: list[T] = []
    size = 0
    for value, length in values:
        batch.append(value)
        size += length
        if size >= CREATE_SEGMENT_BYTES or len(batch) >= GROUP_COMMIT_ITEMS:
            yield batch
            batch = []
            size = 0
    if batch:
        yield batch


@dataclass
class PendingCreate:
    """A ``create`` call whose rows are ready, and that waits for a transaction that writes them. ``parents`` holds
    the stored nodes that can be the parent of a node in ``calls`` (``TrajectoryNodes.candidates``), read before the
    lock. None asks the transaction to read them under the lock. ``expected_instance_ids`` is None, or the instance of each stored set that the transaction checks before it
    writes the rows (``check_expected_instances``)."""

    prepared: list[tuple[NewItem, dict[str, Any], str]]
    values: dict[str, dict[str, Any]]
    calls: dict[str, NewNode]
    generation: tuple[str, str] | None
    parents: dict[tuple[str, str], list[ParentCandidate]] | None = None
    expected_instance_ids: dict[str, dict[str, str]] | None = None
    done: Event = field(default_factory=Event)
    lead: bool = False
    outcome: tuple[StoredItem, ...] | Exception | None = None


class ItemWrites:
    """The writes of the items of a data store: creates, updates and replaces.

    Values: ``database`` is the data store's database; ``item_uses``, ``item_sets``, ``call_totals`` and
    ``item_deletes`` are the uses, sets, call totals and deletes that a write changes in its transaction. ``waiting``
    maps each group of concurrent creates, an owner and the set of the scenarios of its items, to its creates that wait
    for a transaction, in the order they came; ``group_lock`` guards it. A group has a key only while a create of it
    waits or writes. ``request_values`` keeps the request values of the record items written last, so a create encodes
    and hashes only the messages that a model call adds to its conversation (``RecentRequestValues``).

    Purpose: ``SQLDataStore`` delegates ``create``, ``replace_trajectories``, ``update``, ``replace_task``,
    ``replace_trajectory`` and ``scenario_generation`` of ``DataStore`` to it. Concurrent creates of one group share
    one transaction (``commit_group``).
    """

    def __init__(
        self,
        database: SQLDataDatabase,
        item_uses: SQLItemUses,
        item_sets: ItemSets,
        call_totals: CallTotals,
        item_deletes: ItemDeletes,
    ) -> None:
        self.database = database
        self.item_uses = item_uses
        self.item_sets = item_sets
        self.call_totals = call_totals
        self.item_deletes = item_deletes
        self.group_lock = Lock()
        self.waiting: dict[tuple[str, frozenset[str]], list[PendingCreate]] = {}
        self.request_values = RecentRequestValues()

    def prepare_create(
        self,
        owner: str,
        items: Sequence[NewItem],
        generation: str | None,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> PendingCreate:
        """Validate a create and prepare its rows and segments before taking the transaction's write locks."""
        request_values = CreateValues(recent=self.request_values)
        prepared = prepared_items(owner, items, self.database.task_files, request_values)
        expected = (
            None
            if expected_instance_ids is None
            else check_expected_instances(expected_instance_ids, [metadata for _, metadata, _ in prepared])
        )
        if not prepared:
            return PendingCreate(prepared, {}, {}, None)
        origin = generation_origin(prepared, generation)
        item_ids = [entry[0].item_id for entry in prepared]
        places: dict[str, SegmentLine] = {}
        partition = self.database.partition(owner)
        if partition is not None:
            with self.database.transaction(read_only=True) as connection:
                existing = self.database.rows(connection, owner, item_ids, content=False)
            new = [
                (item.item_id, trajectory_json(item.content))
                for item, metadata, _ in prepared
                if metadata["kind"] == "trajectory"
                and isinstance(item.content, Mapping)
                and item.item_id not in existing
            ]
            # Less content waits in the rows for ``maintain``: a segment for each small write, such as one
            # trajectory, costs a reader one request for each item.
            if new and sum(len(text.encode("utf-8")) for _, text in new) >= CREATE_SEGMENT_BYTES:
                lines = self.database.write_segment(partition, [text for _, text in new])
                places = {item_id: line for (item_id, _), line in zip(new, lines, strict=True)}
        # The rows and the nodes, but for their sequences, need no lock: they depend on the items alone.
        values: dict[str, dict[str, Any]] = {}
        calls: dict[str, NewNode] = {}
        for item, metadata, digest in prepared:
            if item.item_id in values:
                continue
            content = dict(item.content) if isinstance(item.content, Mapping) else None
            place = places.get(item.item_id)
            payload = content["payload"] if content is not None and metadata["kind"] == "record" else None
            shape = None if payload is None else call_shape(payload)
            key = None if payload is None or shape is None else call_key(payload, request_values, shape)
            if content is not None and shape is not None:
                content["payload"] = {}
            if payload is not None and key is not None and shape is not None:
                if metadata.get("evaluation_id") is not None:
                    # A failed parent drops out of an evaluation. Remember whether an equal request alone
                    # proves a retry, without storing the scope or session itself in the summary.
                    metadata["evaluation_requires_unique_reply"] = key.require_unique_reply
                calls[item.item_id] = NewNode(
                    0,
                    record_link_scope(metadata),
                    item.item_id,
                    payload,
                    key,
                    shape,
                    *node_call(payload, shape),
                    declared_item_id(payload, metadata),
                )
            encode = trajectory_json if metadata["kind"] in ("record", "trajectory") else canonical_json
            values[item.item_id] = {
                "owner": owner,
                "item_id": item.item_id,
                "kind": metadata["kind"],
                "digest": digest,
                "metadata_json": canonical_json(metadata),
                "content_json": None if content is None or place is not None else encode(content),
                "message_field": None if shape is None else shape.message_field,
                "request_type": (
                    content["request_type"] if content is not None and metadata["kind"] == "record" else None
                ),
                "segment_id": None if place is None else place.segment_id,
                "segment_offset": None if place is None else place.offset,
                "segment_length": None if place is None else place.length,
            }
        # A second identical reply can arrive after an optimistic read. Resolve ties at write time,
        # even when this batch also has ordinary calls and some of its inserts are duplicates.
        parents = None
        if calls and not any(call.key.require_unique_reply for call in calls.values()):
            # The parents are read here, so the transaction that holds the lock does not wait for these reads.
            with self.database.transaction(read_only=True) as connection:
                parents = self.database.trajectory_nodes(owner).candidates(connection, list(calls.values()))
        return PendingCreate(
            prepared,
            values,
            calls,
            None if origin is None else (origin, str(generation)),
            parents=parents,
            expected_instance_ids=expected,
        )

    def create(
        self,
        owner: str,
        items: Sequence[NewItem],
        *,
        generation: str | None = None,
        expected_instance_ids: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[StoredItem, ...]:
        pending = self.prepare_create(owner, items, generation, expected_instance_ids)
        if not pending.prepared:
            return ()
        group = (owner, frozenset(scenarios_of(metadata for _, metadata, _ in pending.prepared)))
        with self.group_lock:
            pending.lead = group not in self.waiting
            self.waiting.setdefault(group, []).append(pending)
        if not pending.lead:
            pending.done.wait()
        if pending.lead:
            self.commit_group(group)
        if isinstance(pending.outcome, Exception):
            raise pending.outcome
        if pending.outcome is None:
            raise ReefError("the transaction of this create stopped before it wrote the items")
        return pending.outcome

    def replace_trajectories(self, owner: str, items: Iterable[NewItem], previous_ids: Sequence[str]) -> None:
        """Prepare each trajectory without locking readers or retaining the other documents. Write the prepared
        rows and remove the previous items in one transaction, which locks in the order of ``write_creates`` for all
        batches together: the scenarios, the previous items, then the new rows in ID order. Segment files from an
        interrupted preparation are reclaimed by the store's ordinary unused-segment cleanup."""
        check_owner(owner)
        old = {check_item_id(item_id) for item_id in previous_ids}
        # The place of each staged row in the file: its offset and length, in the order of the input.
        places: dict[str, tuple[int, int]] = {}
        seen: set[str] = set()
        # The scenarios and the sets of all the new trajectories.
        scenarios: dict[str, str] = {}
        sets: set[str] = set()

        def input_sizes() -> Iterator[tuple[NewItem, int]]:
            for item in items:
                if item.metadata.get("kind") != "trajectory" or not isinstance(item.content, Mapping):
                    raise ValueError("a replacement must contain only trajectories")
                if item.item_id in old or item.item_id in seen:
                    raise ValueError("the new trajectory IDs must be unique and disjoint from the previous IDs")
                seen.add(item.item_id)
                yield item, len(trajectory_json(item.content).encode("utf-8"))

        def staged_lines(item_ids: Iterable[str]) -> Iterator[tuple[bytes, int]]:
            for item_id in item_ids:
                offset, length = places[item_id]
                staged.seek(offset)
                yield staged.read(length), length

        with tempfile.TemporaryFile() as staged:
            has_segments = False
            for batch in trajectory_batches(input_sizes()):
                pending = self.prepare_create(owner, batch, None)
                for _, metadata, _ in pending.prepared:
                    scenarios.update(metadata.get("scenarios", {}))
                    sets.update(metadata.get(SET_KEYS["trajectory_set"], ()))
                for item_id, row in pending.values.items():
                    has_segments = has_segments or row["segment_id"] is not None
                    line = canonical_json(row).encode("utf-8")
                    places[item_id] = (staged.tell(), len(line))
                    staged.write(line)
            # Take the table lock before the first batch, even if only a later batch uses segments.
            with self.database.transaction(segment_access="read" if has_segments else None) as connection:
                old_rows = self.database.rows(connection, owner, sorted(old), content=False) if old else {}
                old_metadata = [json.loads(old_row["metadata_json"]) for old_row in old_rows.values()]
                if any(metadata.get("kind") != "trajectory" for metadata in old_metadata):
                    raise ValueError("the previous revision contains a non-trajectory item")
                earlier = self.item_deletes.deleted_rows(connection, owner, list(old_rows)).values()
                every_use = {"kind": "trajectory", "scenarios": scenarios, SET_KEYS["trajectory_set"]: sorted(sets)}
                holds = self.item_uses.lock_uses(
                    connection,
                    owner,
                    [every_use, *old_metadata, *(json.loads(row["metadata_json"]) for row in earlier)],
                )
                if old_rows:
                    self.database.rows(connection, owner, list(old_rows), lock=True, content=False)
                sequences = self.database.reserve_sequences(connection, list(places))
                inserted: set[str] = set()
                for lines in trajectory_batches(staged_lines(sequences or places)):
                    prepared = []
                    values = {}
                    for line in lines:
                        row = json.loads(line)
                        item_id = row["item_id"]
                        metadata = json.loads(row["metadata_json"])
                        # The prepared row owns the inline content or the immutable segment reference.
                        prepared.append((NewItem(item_id, {}, metadata), metadata, row["digest"]))
                        values[item_id] = {**row, "sequence": sequences[item_id]} if sequences else row
                    pending = PendingCreate(prepared, values, {}, None)
                    stored = self.write_creates_within(connection, owner, pending, write_uses=not sequences)
                    inserted.update(item.item_id for item in stored if item.inserted)
                if sequences and (scenarios or sets):
                    # A scenario reads its new items in the order of the input, not in the order of the inserts.
                    for lines in trajectory_batches(
                        staged_lines(item_id for item_id in places if item_id in inserted)
                    ):
                        rows = [json.loads(line) for line in lines]
                        new = {
                            row["item_id"]: (sequences[row["item_id"]], json.loads(row["metadata_json"]))
                            for row in rows
                        }
                        self.item_uses.write_uses(connection, owner, new, holds)
                if old_rows:
                    deleted = self.item_deletes.delete_rows(connection, owner, old_rows)
                    left = [item_id for item_id in old_rows if item_id not in deleted]
                    # ``delete_rows`` keeps an item that another write put in the place of a checked one. The error
                    # ends the transaction, so that the new revision does not stand beside it. An item that another
                    # write deleted is gone, as on a retry.
                    replaced = self.database.rows(connection, owner, left, content=False) if left else {}
                    if replaced:
                        raise ItemConflictError(
                            f"another write replaced previous item {next(iter(replaced))!r} of {owner!r}"
                        )

    def commit_group(self, group: tuple[str, frozenset[str]]) -> None:
        """Write the first waiting creates of ``group``, up to ``GROUP_COMMIT_ITEMS`` items, in one transaction, and
        give the lead to the next waiting create. When the transaction fails, write each create alone, so that one
        create's ``ItemConflictError`` does not refuse the others."""
        owner = group[0]
        with self.group_lock:
            waiting = self.waiting[group]
            batch = [waiting.pop(0)]
            count = len(batch[0].prepared)
            while waiting and count + len(waiting[0].prepared) <= GROUP_COMMIT_ITEMS:
                count += len(waiting[0].prepared)
                batch.append(waiting.pop(0))
        try:
            try:
                for pending, outcome in zip(batch, self.commit_creates(owner, batch), strict=True):
                    pending.outcome = outcome
            except Exception as error:
                if len(batch) == 1:
                    batch[0].outcome = error
                else:
                    for pending in batch:
                        try:
                            pending.outcome = self.commit_creates(owner, [pending])[0]
                        except Exception as alone:
                            pending.outcome = alone
        finally:
            with self.group_lock:
                if waiting:
                    waiting[0].lead = True
                    waiting[0].done.set()
                else:
                    self.waiting.pop(group)
            for pending in batch:
                pending.done.set()

    def commit_creates(self, owner: str, batch: Sequence[PendingCreate]) -> list[tuple[StoredItem, ...]]:
        """Write the rows of the creates ``batch`` of ``owner`` in one transaction, and return the items of each.

        An ID in two creates gets the row of the first; different content in the later one is an ``ItemConflictError``.
        """
        # Match publication's lock order. Otherwise an exclusive reclaim waiting behind a publisher
        # could block check_segments while this create holds the advisory lock the publisher needs.
        has_segments = any(row["segment_id"] is not None for pending in batch for row in pending.values.values())
        while True:
            try:
                return self.write_creates(
                    owner, batch, self.database.transaction(segment_access="read" if has_segments else None)
                )
            except UnlockedRowError:
                continue

    def write_creates_within(
        self,
        connection: Connection,
        owner: str,
        pending: PendingCreate,
        *,
        lock_existing: bool = False,
        held_segments: frozenset[str] = frozenset(),
        write_uses: bool = True,
    ) -> tuple[StoredItem, ...]:
        """``write_creates`` of one create inside the transaction of ``connection``, which keeps its earlier locks when
        the create has to lock its rows again."""
        while True:
            try:
                with self.database.savepoint(connection):
                    (stored,) = self.write_creates(
                        owner,
                        [pending],
                        nullcontext(connection),
                        lock_existing=lock_existing,
                        held_segments=held_segments,
                        write_uses=write_uses,
                    )
                    return stored
            except UnlockedRowError:
                continue

    def write_creates(
        self,
        owner: str,
        batch: Sequence[PendingCreate],
        transaction: AbstractContextManager[Connection],
        *,
        lock_existing: bool = False,
        held_segments: frozenset[str] = frozenset(),
        write_uses: bool = True,
    ) -> list[tuple[StoredItem, ...]]:
        """With ``lock_existing``, keep reused versions stable until their publication receipt commits.

        ``held_segments`` names files already checked and locked on this transaction's connection. Without
        ``write_uses``, the caller writes the uses of the inserted items in this transaction.
        """
        prepared = [entry for pending in batch for entry in pending.prepared]
        values: dict[str, dict[str, Any]] = {}
        calls: dict[str, NewNode] = {}
        first: dict[str, PendingCreate] = {}
        for pending in batch:
            for item_id, value in pending.values.items():
                values.setdefault(item_id, value)
                first.setdefault(item_id, pending)
            for item_id, call in pending.calls.items():
                calls.setdefault(item_id, call)
        # The candidates that a create read hold only the nodes that its own calls can take (``candidates``), as of
        # its read. Another create of the batch can need a node that that read left out, so a batch of several
        # creates with calls reads its candidates in the transaction.
        with_calls = [pending for pending in batch if pending.calls]
        parents = with_calls[0].parents if len(with_calls) == 1 else None
        with transaction as connection:
            # Only statements follow until the commit, and each sees the database after the locks.
            holds = self.item_uses.lock_uses(connection, owner, [metadata for _, metadata, _ in prepared], False)
            # The items of each checked set name it, so lock_uses took HOLDS_LOCK, and no stored set changes here.
            for pending in batch:
                if pending.expected_instance_ids is not None:
                    self.item_sets.check_instances(connection, owner, pending.expected_instance_ids)
            # The archive ends a generation under the same lock, so no write of an ended generation commits.
            checked = {pending.generation for pending in batch if pending.generation is not None}
            current = {origin: self.current_generation(connection, owner, origin) for origin, _ in checked}
            for origin, generation in checked:
                if current[origin] != generation:
                    raise ScenarioArchivedError(f"generation {generation!r} of {origin!r} is no longer current")
            self.database.check_segments(
                connection,
                owner,
                (
                    row["segment_id"]
                    for row in values.values()
                    if row["segment_id"] and row["segment_id"] not in held_segments
                ),
            )
            # Other writes lock their stored items before they insert, so this one does too.
            locked = (
                self.database.rows(connection, owner, list(values), lock=True, content=False) if lock_existing else {}
            )
            new = [value for item_id, value in values.items() if item_id not in locked]
            sequences = self.database.write_new_items(connection, new) if new else {}
            skipped = [value["item_id"] for value in new if value["item_id"] not in sequences]
            stored_rows = dict(locked)
            if skipped:
                if lock_existing:
                    raise UnlockedRowError
                stored_rows.update(self.database.rows(connection, owner, skipped, content=False))
                # PostgreSQL READ COMMITTED can lose a conflicting row to a delete between INSERT and SELECT.
                if any(item_id not in stored_rows for item_id in skipped):
                    raise UnlockedRowError
            if self.item_deletes.lifecycle is not None and sequences:
                # Check after the unique insert, which serializes with deactivation. Never read retained payloads.
                inactive = self.database.deleted_table
                for keys in batches(list(sequences)):
                    reserved = connection.scalar(
                        select(inactive.c.item_id)
                        .where(inactive.c.owner == owner, inactive.c.item_id.in_(keys))
                        .limit(1)
                    )
                    if reserved is not None:
                        raise ItemConflictError(f"item {reserved!r} of {owner!r} is inactive")
            metadata_of = {entry[0].item_id: entry[1] for entry in reversed(prepared)}
            inserted = {item_id: (sequence, metadata_of[item_id]) for item_id, sequence in sequences.items()}
            if write_uses:
                self.item_uses.write_uses(connection, owner, inserted, holds, inserted=True)
            self.item_sets.insert_sets(connection, owner, inserted)
            self.call_totals.add_call_totals(connection, owner, [metadata for _, metadata in inserted.values()])
            self.database.trajectory_nodes(owner).append_many(
                connection,
                [
                    replace(calls[item_id], node_sequence=sequence)
                    for item_id, sequence in sorted(sequences.items(), key=lambda pair: pair[1])
                    if item_id in calls
                ],
                parents,
            )
            # Check every create against the first row for this ID, including concurrent retries. A conflict rolls
            # back all inserts of this batch.
            stored = {item.item_id: item for item in stored_items(list(stored_rows.values()))}
            for item, metadata, digest in prepared:
                check_record_artifact(item, metadata, digest, stored.get(item.item_id))
                row = stored_rows[item.item_id] if item.item_id in stored_rows else values[item.item_id]
                if digest != row["digest"]:
                    raise ItemConflictError(f"item {item.item_id!r} of {owner!r} is stored with other content")
            return [
                tuple(
                    (
                        stored[item.item_id]
                        if item.item_id in stored
                        else StoredItem(
                            sequences[item.item_id],
                            owner,
                            item.item_id,
                            metadata_of[item.item_id],
                            values[item.item_id]["digest"],
                            None,
                            inserted=first[item.item_id] is pending,
                        )
                    )
                    for item, _, _ in pending.prepared
                )
                for pending in batch
            ]

    def update(
        self,
        owner: str,
        item_ids: Sequence[str],
        patch: Mapping[str, Any],
        *,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[StoredItem, ...]:
        return self.patch_items(owner, item_ids, patch, lambda metadata: patch, expected_revisions=expected_revisions)

    def update_lists(
        self,
        owner: str,
        item_ids: Sequence[str],
        changes: Mapping[str, ListChange],
        *,
        expected_revisions: Mapping[str, int] | None = None,
        connection: Connection | None = None,
    ) -> tuple[StoredItem, ...]:
        """With ``connection``, write in the caller's transaction on it, which has the locks of ``patch_items``."""
        if not changes:
            raise ValueError("a change of lists names at least one key")
        # The patch names each value of a changed set key, so that the transaction locks the scenarios that hold
        # one of these sets.
        named = {key: [*change.added, *change.removed] for key, change in changes.items()}
        return self.patch_items(
            owner,
            item_ids,
            named,
            lambda metadata: changed_lists(metadata, changes),
            expected_revisions=expected_revisions,
            transaction=None if connection is None else nullcontext(connection),
        )

    def join_set(self, owner: str, kind: str, name: str, item_ids: Sequence[str]) -> tuple[StoredItem, ...]:
        check_set_key(kind, name, None)
        return self.update_lists(owner, item_ids, {SET_KEYS[kind]: ListChange(added=(name,))})

    def patch_items(
        self,
        owner: str,
        item_ids: Sequence[str],
        patch: Mapping[str, Any],
        patch_of: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        *,
        expected_revisions: Mapping[str, int] | None = None,
        transaction: AbstractContextManager[Connection] | None = None,
    ) -> tuple[StoredItem, ...]:
        """Apply to each item the patch that ``patch_of`` gives for its metadata, read under the item's lock, in one
        transaction. ``patch`` names the scenarios that these patches change, and has a key of ``SET_KEYS`` when they
        can change the sets of the items. The part of a patch from ``patch_of`` under the keys of ``SET_KEYS`` depends
        only on those keys of the metadata.

        The transaction locks only the scenarios whose uses can change: those that ``patch`` names in ``scenarios``,
        and those that hold a set that an item joins or leaves. A use that does not change keeps its row and its
        sequence, so a write of it needs no lock of its scenario. ``transaction`` is None for a new transaction."""
        check_owner(owner)
        unique_ids = list(dict.fromkeys(item_ids))
        checked_revisions = (
            None if expected_revisions is None else check_expected_revisions(unique_ids, expected_revisions)
        )
        if not unique_ids:
            return ()
        with self.database.transaction() if transaction is None else transaction as connection:
            # A new use gets its sequence here, so that a reader's cursor of use sequences misses none (RFC #1219).
            scenarios = patch.get("scenarios") if isinstance(patch, Mapping) else None
            marked = set(scenarios) if isinstance(scenarios, Mapping) else set()
            holds: dict[tuple[str, str], set[tuple[str, str]]] | None = None
            if isinstance(patch, Mapping) and any(key in patch for key in SET_KEYS.values()):
                # The uses that the holds give change with the sets of the items. Under ``HOLDS_LOCK`` no other
                # write changes a set of these items or a hold, so the sets of the unlocked read below are those of
                # the locked read, and one call locks the holders of each set that an item joins or leaves.
                self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
                sets: dict[str, set[str]] = {}
                joined_or_left: dict[str, set[str]] = {}
                for row in self.database.rows(connection, owner, unique_ids, content=False).values():
                    metadata = json.loads(row["metadata_json"])
                    kind, old_names = held_sets(metadata) or ("", ())
                    _, new_names = held_sets(patched_metadata(metadata, patch_of(metadata))) or ("", ())
                    sets.setdefault(kind, set()).update(old_names, new_names)
                    joined_or_left.setdefault(kind, set()).update(set(old_names) ^ set(new_names))
                # ``write_uses`` needs the holds of every set of the items, also of the sets that do not change.
                holds = self.item_sets.holds_of(connection, owner, sets)
                marked.update(
                    scenario
                    for kind, names in joined_or_left.items()
                    for name in names
                    for scenario, _ in holds.get((kind, name), ())
                )
            self.database.lock_scenarios(connection, owner, marked)
            # A patch merges into the whole metadata, so a concurrent patch must read after this one commits.
            existing = self.database.rows(connection, owner, unique_ids, lock=True, content=False)
            if checked_revisions is not None:
                for item_id, expected in checked_revisions.items():
                    existing_row = existing.get(item_id)
                    if existing_row is None:
                        raise ItemRevisionConflictError(f"{owner!r} stores no item {item_id!r}")
                    current_revision = int(existing_row["metadata_revision"])
                    if current_revision != expected:
                        raise ItemRevisionConflictError(
                            f"item {item_id!r} of {owner!r} has metadata_revision {current_revision}, "
                            f"expected {expected}"
                        )
            missing = [item_id for item_id in unique_ids if item_id not in existing]
            if missing:
                raise ItemNotFoundError(f"{owner!r} stores no item {missing[0]!r}")
            patched = {
                item_id: patched_metadata(metadata, patch_of(metadata))
                for item_id in unique_ids
                for metadata in (json.loads(existing[item_id]["metadata_json"]),)
            }
            encoded = {item_id: canonical_json(metadata) for item_id, metadata in patched.items()}
            next_revisions = {
                item_id: (
                    int(existing[item_id]["metadata_revision"]) + 1
                    if encoded[item_id] != existing[item_id]["metadata_json"]
                    else int(existing[item_id]["metadata_revision"])
                )
                for item_id in unique_ids
            }
            items = self.database.items_table
            connection.execute(
                update(items)
                .where(items.c.owner == owner, items.c.item_id == bindparam("row_item_id"))
                .values(metadata_json=bindparam("metadata_json"), metadata_revision=bindparam("metadata_revision")),
                [
                    {
                        "row_item_id": item_id,
                        "metadata_json": encoded[item_id],
                        "metadata_revision": next_revisions[item_id],
                    }
                    for item_id in unique_ids
                ],
            )
            changed = {
                item_id: (int(existing[item_id]["sequence"]), metadata) for item_id, metadata in patched.items()
            }
            self.item_uses.write_uses(connection, owner, changed, holds)
            if holds is not None:
                # The patch named a key of the sets: the rows of the items' sets follow their new metadata.
                item_sets = self.database.item_sets_table
                for ids in batches(unique_ids):
                    connection.execute(
                        delete(item_sets).where(item_sets.c.owner == owner, item_sets.c.item_id.in_(ids))
                    )
                self.item_sets.insert_sets(connection, owner, changed)
            return tuple(
                StoredItem(
                    existing[item_id]["sequence"],
                    owner,
                    item_id,
                    metadata,
                    existing[item_id]["digest"],
                    metadata_revision=next_revisions[item_id],
                )
                for item_id, metadata in patched.items()
            )

    def scenario_generation(self, owner: str, scenario: str) -> str:
        check_owner(owner)
        check_owner(scenario)
        # A scenario that has a generation needs no write transaction. A write that names a generation checks it
        # again under the scenario's lock, so a generation that an archive ends after this read is refused there.
        with self.database.transaction(single_read=True) as connection:
            current = self.current_generation(connection, owner, scenario)
        if current is not None:
            return current
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, [scenario])
            current = self.current_generation(connection, owner, scenario)
            if current is not None:
                return current
            generation = uuid.uuid4().hex
            connection.execute(
                insert(self.database.generations_table).values(owner=owner, scenario=scenario, generation=generation)
            )
            return generation

    def current_generation(self, connection: Connection, owner: str, scenario: str) -> str | None:
        """The current generation of ``scenario`` of ``owner``, or None when it has none."""
        generations = self.database.generations_table

        def build() -> Select[str]:
            of_scenario = (generations.c.owner == bindparam("owner"), generations.c.scenario == bindparam("scenario"))
            return select(generations.c.generation).where(*of_scenario)

        query = self.database.statements.get(("current generation",), build)
        return connection.execute(query, {"owner": owner, "scenario": scenario}).scalar_one_or_none()

    def replace_task(
        self, owner: str, item_id: str, files: Path | TaskFilesReference, *, expected_digest: str | None = None
    ) -> StoredItem:
        check_owner(owner)

        def write(connection: Connection, stored: StoredItem) -> StoredItem:
            check_expected_digest(stored, expected_digest)
            digest = replaced_task_digest(owner, stored, files, self.database.task_files)
            if digest == stored.digest:
                return stored
            items = self.database.items_table
            connection.execute(
                update(items).where(items.c.owner == owner, items.c.item_id == item_id).values(digest=digest)
            )
            self.item_uses.begin_uses_again(connection, owner, stored)
            return replace(stored, digest=digest)

        try:
            return self.replace_locked(owner, item_id, write)
        except ItemNotFoundError as exc:
            if expected_digest is None:
                raise
            raise ItemDigestConflictError(str(exc)) from None

    def replace_trajectory(self, owner: str, item_id: str, content: Mapping[str, Any]) -> StoredItem:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            found = self.stored(connection, owner, item_id)
        digest = replaced_trajectory_digest(found, content, self.database.task_files)
        if digest == found.digest:
            return found
        text, place = self.staged_content(owner, content)

        def write(connection: Connection, stored: StoredItem) -> StoredItem:
            if digest == stored.digest:
                return stored
            self.write_content(connection, owner, stored, digest, text, place)
            return replace(stored, digest=digest)

        return self.replace_locked(owner, item_id, write, segments=place is not None)

    def stored(self, connection: Connection, owner: str, item_id: str, *, lock: bool = False) -> StoredItem:
        """The item ``item_id`` of ``owner`` without content, or ``ItemNotFoundError``. With ``lock``, the transaction
        holds its row until it ends."""
        row = self.database.rows(connection, owner, [item_id], lock=lock, content=False).get(item_id)
        if row is None:
            raise ItemNotFoundError(f"{owner!r} stores no item {item_id!r}")
        return stored_item(row)

    def replace_locked[T](
        self, owner: str, item_id: str, write: Callable[[Connection, StoredItem], T], *, segments: bool = False
    ) -> T:
        """Return ``write(connection, item)``, run in one transaction that holds the item's row and the lock of each
        scenario that uses it. So ``write`` can begin the uses again (``SQLItemUses.begin_uses_again``): a use gets
        its sequence under the lock of its scenario, or a trainer could skip it (RFC #1219). ``segments`` says that
        ``write`` publishes a segment."""
        while True:
            with self.database.transaction(segment_access="read" if segments else None) as connection:
                # Under this lock no hold begins or ends, and the item joins and leaves no set.
                self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
                metadata = self.stored(connection, owner, item_id).metadata
                self.item_uses.lock_uses(connection, owner, [metadata])
                current = self.stored(connection, owner, item_id, lock=True)
                if scenarios_of([current.metadata]) <= scenarios_of([metadata]):
                    return write(connection, current)
            # A scenario began to use the item before its row was locked. Scenarios are locked in one order, so end
            # the transaction and lock them all again.

    def staged_content(self, owner: str, content: Mapping[str, Any]) -> tuple[str, SegmentLine | None]:
        """The JSON of a trajectory's new ``content``, and its place in a new segment when it is large. The segment is
        written before the transaction, as a create's is; ``maintain`` deletes it when no row comes to use it."""
        text = trajectory_json(content)
        partition = self.database.partition(owner)
        if partition is None or len(text.encode("utf-8")) < CREATE_SEGMENT_BYTES:
            return text, None
        (place,) = self.database.write_segment(partition, [text])
        return text, place

    def write_content(
        self,
        connection: Connection,
        owner: str,
        stored: StoredItem,
        digest: str,
        text: str,
        place: SegmentLine | None,
    ) -> None:
        """Give the trajectory ``stored`` the content of ``staged_content`` and its ``digest``, and begin its uses
        again. ``replace_locked`` calls it. ``maintain`` deletes the old segment when no row uses it any more."""
        if stored.kind != "trajectory":
            raise ItemConflictError(f"another write replaced item {stored.item_id!r} of {owner!r}")
        if place is not None:
            self.database.check_segments(connection, owner, [place.segment_id])
        items = self.database.items_table
        connection.execute(
            update(items)
            .where(items.c.owner == owner, items.c.item_id == stored.item_id)
            .values(
                digest=digest,
                content_json=text if place is None else None,
                segment_id=None if place is None else place.segment_id,
                segment_offset=None if place is None else place.offset,
                segment_length=None if place is None else place.length,
            )
        )
        self.item_uses.begin_uses_again(connection, owner, stored)

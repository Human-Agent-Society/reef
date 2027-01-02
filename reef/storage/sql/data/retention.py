"""The record retention of the SQL data store: the prune of the oldest record items, and their losses."""

from __future__ import annotations

import json
from collections.abc import Sequence

from sqlalchemy import and_, delete, func, insert, literal, or_, select, update
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.elements import ColumnElement

from reef.core.records_types import RecordLoss
from reef.core.work.data import check_owner
from reef.storage.data.record_retention import RecordRetentionStore
from reef.storage.sql.data.compaction import SegmentCompaction
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.deletes import ItemDeletes
from reef.storage.sql.data.schema import item_is_inference, node_of_scenario_call
from reef.storage.sql.data.trajectory_nodes import EvictionSizes
from reef.storage.sql.data.uses import scenarios_of
from reef.storage.sql.tables import batches

#: The record items that one page of ``prune`` reads.
PRUNE_PAGE_SIZE = 256


class RecordRetention(RecordRetentionStore):
    """The retention of the record items of a data store.

    Values: ``database`` is the data store's database; ``item_deletes`` purges soft-deleted inference records before
    live eviction when no ``ItemLifecycle`` owns them, and exposes ``lifecycle`` when one does; ``archive`` is ``True``
    after ``use_segment_archive`` selects non-destructive archiving to segments instead of deletion, else ``False``.
    ``data_record_loss`` has the ``RecordLoss`` of each origin scenario of an owner whose live record items ``prune``
    deleted.

    Purpose: it is the ``RecordRetentionStore`` of ``SQLDataStore`` (``DataStore.record_retention``).
    """

    def __init__(self, database: SQLDataDatabase, item_deletes: ItemDeletes) -> None:
        self.database = database
        self.item_deletes = item_deletes
        self.archive = False

    def use_segment_archive(self) -> None:
        self.archive = True

    def item_bytes(self) -> ColumnElement[int]:
        """Use the same byte count for the total and for each eviction from that total."""
        return func.coalesce(self.database.item_content_bytes(), self.database.items_table.c.segment_length, 0)

    def held_bytes(self, connection: Connection | None = None) -> int:
        """The inference row bytes in ``data_item`` plus all scenario-call node bytes in ``data_record_node``.

        An evaluation call is not pruned, so neither its row nor its node counts. Its node is in a scope of its own
        (``record_link_scope``), so no node of an inference record needs it. Both counts read the rows of a partial
        index (``data_item_of_inference``, ``data_record_node_scenario_bytes``). When ``connection`` is given, read
        from that transaction's snapshot instead of opening a new one.
        """
        nodes = self.database.nodes_table

        def sum_held(active: Connection) -> int:
            held = active.execute(
                select(func.coalesce(func.sum(self.item_bytes()), 0)).where(self.database.is_inference())
            ).scalar_one()
            held += active.execute(
                select(func.coalesce(func.sum(nodes.c.body_bytes), 0)).where(node_of_scenario_call(nodes))
            ).scalar_one()
            return int(held)

        if connection is not None:
            return sum_held(connection)
        with self.database.transaction(read_only=True) as active:
            return sum_held(active)

    def purge_deleted_records(self, excess: int, max_bytes: int) -> None:
        """Purge the oldest soft-deleted inference records until ``excess`` is cleared or none remain."""
        deleted, nodes = self.database.deleted_table, self.database.nodes_table
        eligible = (
            item_is_inference(deleted, sqlite=self.database.sqlite),
            deleted.c.message_field.is_not(None),
        )
        after: tuple[float, int] | None = None
        while excess > 0:
            # Rebuild per page because the previous commit reduced ancestor reference counts in the database.
            sizes = EvictionSizes(nodes, ("owner",))
            conditions = list(eligible)
            if after is not None:
                after_time, after_sequence = after
                conditions.append(
                    or_(
                        deleted.c.deleted_at > after_time,
                        and_(deleted.c.deleted_at == after_time, deleted.c.sequence > after_sequence),
                    )
                )
            with self.database.transaction(read_only=True) as connection:
                page = (
                    connection.execute(
                        select(
                            deleted.c.sequence,
                            deleted.c.owner,
                            deleted.c.item_id,
                            deleted.c.message_field,
                            deleted.c.metadata_json,
                            deleted.c.deleted_at,
                            literal(0).label("body_bytes"),
                        )
                        .where(*conditions)
                        .order_by(deleted.c.deleted_at, deleted.c.sequence)
                        .limit(PRUNE_PAGE_SIZE)
                    )
                    .mappings()
                    .all()
                )
                sizes.read(connection, page)
            if not page:
                break
            chosen: list[RowMapping] = []
            for row in page:
                chosen.append(row)
                excess -= sizes.count(row)
                if excess <= 0:
                    break
            last = chosen[-1]
            after = (float(last["deleted_at"]), int(last["sequence"]))
            by_owner: dict[str, list[RowMapping]] = {}
            for row in chosen:
                by_owner.setdefault(row["owner"], []).append(row)
            purged = 0
            for owner, rows in by_owner.items():
                with self.database.transaction() as connection:
                    self.database.lock_scenarios(
                        connection, owner, scenarios_of(json.loads(row["metadata_json"]) for row in rows)
                    )
                    purged += self.item_deletes.purge_rows(connection, owner, rows)
            if purged < len(chosen):
                # A concurrent restore or purge took a row before ours; recheck actual bytes before continuing.
                excess = self.held_bytes() - max_bytes
            elif excess <= 0:
                break

    def deleted_node_bytes(
        self, connection: Connection | None = None
    ) -> tuple[int, dict[tuple[tuple[str, ...], int], int], dict[tuple[tuple[str, ...], int], int]]:
        """Return scenario-call node bytes held only by inactive inference records, the inactive count contributed
        to each uncredited ancestor shared with live records, and the ``body_bytes`` of each credited inactive-only
        node keyed by ``(scope, node_sequence)``.

        When ``connection`` is given, read from that transaction's snapshot instead of opening a new one.
        """
        deleted, nodes = self.database.deleted_table, self.database.nodes_table
        sizes = EvictionSizes(nodes, ("owner",))

        def scan(active: Connection) -> int:
            freed = 0
            after = 0
            while True:
                page = (
                    active.execute(
                        select(
                            deleted.c.sequence,
                            deleted.c.owner,
                            deleted.c.message_field,
                            literal(0).label("body_bytes"),
                        )
                        .where(
                            item_is_inference(deleted, sqlite=self.database.sqlite),
                            deleted.c.message_field.is_not(None),
                            deleted.c.sequence > after,
                        )
                        .order_by(deleted.c.sequence)
                        .limit(PRUNE_PAGE_SIZE)
                    )
                    .mappings()
                    .all()
                )
                if not page:
                    break
                sizes.read(active, page)
                for row in page:
                    freed += sizes.count(row)
                after = int(page[-1]["sequence"])
            return freed

        if connection is not None:
            freed = scan(connection)
        else:
            with self.database.transaction(read_only=True) as active:
                freed = scan(active)
        credited_at_start = {key for key, count in sizes.counted.items() if count >= sizes.seen[key][1]}
        inactive_only_bytes = {key: sizes.seen[key][2] for key in credited_at_start}
        inactive_counted = {key: count for key, count in sizes.counted.items() if key not in credited_at_start}
        return freed, inactive_counted, inactive_only_bytes

    def drop_vanished_inactive(
        self, connection: Connection, inactive_only_bytes: dict[tuple[tuple[str, ...], int], int]
    ) -> int:
        """Remove entries from ``inactive_only_bytes`` whose nodes are no longer in ``data_record_node`` and return
        the sum of their removed ``body_bytes``."""
        if not inactive_only_bytes:
            return 0
        nodes = self.database.nodes_table
        by_scope: dict[tuple[str, ...], list[int]] = {}
        for scope, sequence in inactive_only_bytes:
            by_scope.setdefault(scope, []).append(sequence)
        present: set[tuple[tuple[str, ...], int]] = set()
        for scope, sequences in by_scope.items():
            owner = scope[0]
            for batch in batches(sorted(sequences)):
                present.update(
                    (scope, int(sequence))
                    for (sequence,) in connection.execute(
                        select(nodes.c.node_sequence).where(nodes.c.owner == owner, nodes.c.node_sequence.in_(batch))
                    )
                )
        vanished = [key for key in inactive_only_bytes if key not in present]
        return sum(inactive_only_bytes.pop(key) for key in vanished)

    def refresh_inactive_shared(
        self,
        connection: Connection,
        inactive_counted: dict[tuple[tuple[str, ...], int], int],
        touched_shared: set[tuple[tuple[str, ...], int]],
        candidates: Sequence[tuple[tuple[str, ...], int]],
        inactive_only_bytes: dict[tuple[tuple[str, ...], int], int],
    ) -> tuple[
        int,
        set[tuple[tuple[str, ...], int]],
        dict[tuple[tuple[str, ...], int], tuple[int | None, int, int]],
    ]:
        """Refresh ``candidates`` from ``nodes`` in ``connection``, promoting nodes whose current database
        ``record_count`` is covered by ``inactive_counted`` (cascading to parents and recording promoted nodes in
        ``inactive_only_bytes``) and dropping vanished nodes.

        Return ``(credited_bytes, removed_keys, latest_rows)``, where ``removed_keys`` holds promoted and vanished
        keys and ``latest_rows`` maps each fetched node key to its ``(parent_sequence, record_count, body_bytes)``.
        """
        nodes = self.database.nodes_table
        credited = 0
        promoted: set[tuple[tuple[str, ...], int]] = set()
        removed: set[tuple[tuple[str, ...], int]] = set()
        latest: dict[tuple[tuple[str, ...], int], tuple[int | None, int, int]] = {}
        queued = set(candidates)
        pending = list(queued)
        while pending:
            by_scope: dict[tuple[str, ...], list[int]] = {}
            for scope, sequence in pending:
                by_scope.setdefault(scope, []).append(sequence)
            pending = []
            queued.clear()
            found: dict[tuple[tuple[str, ...], int], tuple[int | None, int, int]] = {}
            for scope, sequences in by_scope.items():
                owner = scope[0]
                for batch in batches(sorted(sequences)):
                    for row in connection.execute(
                        select(
                            nodes.c.node_sequence,
                            nodes.c.parent_sequence,
                            nodes.c.record_count,
                            nodes.c.body_bytes,
                        ).where(nodes.c.owner == owner, nodes.c.node_sequence.in_(batch))
                    ).mappings():
                        parent = row["parent_sequence"]
                        found[(scope, int(row["node_sequence"]))] = (
                            None if parent is None else int(parent),
                            int(row["record_count"]),
                            int(row["body_bytes"]),
                        )
            latest.update(found)
            for scope, sequences in by_scope.items():
                for sequence in sequences:
                    key = (scope, sequence)
                    if key in promoted or key not in inactive_counted:
                        continue
                    entry = found.get(key)
                    if entry is None:
                        inactive_counted.pop(key, None)
                        touched_shared.discard(key)
                        removed.add(key)
                        continue
                    parent_sequence, record_count, body_bytes = entry
                    if record_count <= inactive_counted[key]:
                        promoted.add(key)
                        credited += body_bytes
                        inactive_only_bytes[key] = body_bytes
                        inactive_counted.pop(key, None)
                        touched_shared.discard(key)
                        removed.add(key)
                        if parent_sequence is not None:
                            parent_key = (scope, parent_sequence)
                            if parent_key not in promoted:
                                inactive_counted[parent_key] = inactive_counted.get(parent_key, 0) + 1
                                touched_shared.add(parent_key)
                                if parent_key not in queued:
                                    queued.add(parent_key)
                                    pending.append(parent_key)
        return credited, removed, latest

    def inference_page(self, connection: Connection, after: int) -> Sequence[RowMapping]:
        """Read the oldest inference record items with a sequence above ``after``, at most ``PRUNE_PAGE_SIZE``."""
        items = self.database.items_table
        return (
            connection.execute(
                select(
                    items.c.sequence,
                    items.c.owner,
                    items.c.item_id,
                    items.c.message_field,
                    items.c.metadata_json,
                    self.item_bytes().label("body_bytes"),
                )
                .where(self.database.is_inference(), items.c.sequence > after)
                .order_by(items.c.sequence)
                .limit(PRUNE_PAGE_SIZE)
            )
            .mappings()
            .all()
        )

    def evict_page(self, page: Sequence[RowMapping], sizes: EvictionSizes, excess: int) -> tuple[int, int, int]:
        """Delete the oldest record items of ``page``, which has at least one, until ``excess`` bytes are free.

        Return the number of deleted items, the bytes still to free, and the sequence of the last item chosen.
        """
        chosen: list[tuple[RowMapping, int]] = []
        for row in page:
            size = sizes.count(row)
            chosen.append((row, size))
            excess -= size
            if excess <= 0:
                break
        after = int(chosen[-1][0]["sequence"])
        evicted = 0
        by_owner: dict[str, list[tuple[RowMapping, int]]] = {}
        for row, size in chosen:
            by_owner.setdefault(row["owner"], []).append((row, size))
        for owner, rows in by_owner.items():
            evicted += self.evict_records(owner, rows)
        return evicted, excess, after

    def prune(self, max_bytes: int) -> int:
        if self.archive:
            SegmentCompaction(self.database).archive_records(max_bytes)
            return 0
        nodes = self.database.nodes_table
        # Capture mutation generations before ``data_version()`` initially: a same-process mutation completing during
        # ``data_version()`` only triggers one conservative extra recheck before the next page.
        seen_delete_generation, seen_inactive_generation = self.database.mutation_generations()
        seen_data_version = self.database.data_version()
        inactive_credited_bytes = 0
        inactive_counted: dict[tuple[tuple[str, ...], int], int] = {}
        inactive_only_bytes: dict[tuple[tuple[str, ...], int], int] = {}
        touched_shared: set[tuple[tuple[str, ...], int]] = set()
        if self.item_deletes.lifecycle is None:
            excess = self.held_bytes() - max_bytes
            if excess <= 0:
                return 0
            self.purge_deleted_records(excess, max_bytes)
            excess = self.held_bytes() - max_bytes
            if excess <= 0:
                return 0
        else:
            # The deployment owns inactive rows in ``data_deleted_item``: never purge them, and exclude nodes only
            # they retain from live eviction. Read held bytes and inactive credits in one snapshot.
            with self.database.transaction(read_only=True) as connection:
                held = self.held_bytes(connection)
                if held <= max_bytes:
                    return 0
                inactive_credited_bytes, inactive_counted, inactive_only_bytes = self.deleted_node_bytes(connection)
            excess = held - inactive_credited_bytes - max_bytes
            if excess <= 0:
                return 0
        evicted, after, page_index = 0, 0, 0
        while excess > 0:
            current_data_version = seen_data_version
            current_delete_generation = seen_delete_generation
            current_inactive_generation = seen_inactive_generation
            delete_changed = False
            inactive_changed = False
            missing_external_version = False
            if self.item_deletes.lifecycle is not None and page_index > 0:
                # Read ``data_version()`` before ``mutation_generations()`` so a same-process change that commits
                # while ``data_version()`` waits on ``self.lock`` (without changing ``PRAGMA data_version``) is
                # observed before this page selects rows.
                current_data_version = self.database.data_version()
                current_delete_generation, current_inactive_generation = self.database.mutation_generations()
                # ``delete_generation`` catches in-process deletes/purges/restores after commit,
                # ``inactive_generation`` catches changes to ``data_deleted_item`` that can invalidate cascaded
                # counts or restored credits, and ``data_version`` catches writes by other SQLite connections to
                # the same file. Backends without an external-commit counter (PostgreSQL) still recheck
                # ``held_bytes`` whenever ``touched_shared`` is non-empty, matching the pre-counter sweep;
                # in-memory SQLite has no other connections, so the generation counters suffice.
                external_data_version_change = (
                    seen_data_version is not None and current_data_version != seen_data_version
                )
                delete_changed = current_delete_generation != seen_delete_generation or external_data_version_change
                inactive_changed = (
                    current_inactive_generation != seen_inactive_generation or external_data_version_change
                )
                missing_external_version = not self.database.in_memory and (
                    seen_data_version is None or current_data_version is None
                )
            # Rebuild per page because previous commits and concurrent deletes lower database reference counts.
            sizes = EvictionSizes(nodes, ("owner",))
            with self.database.transaction(read_only=True) as connection:
                if self.item_deletes.lifecycle is not None and (touched_shared or delete_changed or inactive_changed):
                    if inactive_changed:
                        seen_delete_generation = current_delete_generation
                        seen_inactive_generation = current_inactive_generation
                        seen_data_version = current_data_version
                        inactive_credited_bytes, inactive_counted, inactive_only_bytes = self.deleted_node_bytes(
                            connection
                        )
                        touched_shared.clear()
                        after = 0
                        excess = self.held_bytes(connection) - inactive_credited_bytes - max_bytes
                        if excess <= 0:
                            break
                    else:
                        credited = 0
                        removed: set[tuple[tuple[str, ...], int]] = set()
                        if touched_shared:
                            credited, removed, _ = self.refresh_inactive_shared(
                                connection, inactive_counted, touched_shared, list(touched_shared), inactive_only_bytes
                            )
                        if credited or removed or delete_changed or missing_external_version:
                            seen_delete_generation = current_delete_generation
                            seen_inactive_generation = current_inactive_generation
                            seen_data_version = current_data_version
                            inactive_credited_bytes += credited
                            inactive_credited_bytes -= self.drop_vanished_inactive(connection, inactive_only_bytes)
                            excess = self.held_bytes(connection) - inactive_credited_bytes - max_bytes
                            if excess <= 0:
                                break
                page = self.inference_page(connection, after)
                if not page:
                    break
                sizes.read(connection, page)
                if self.item_deletes.lifecycle is not None and inactive_counted:
                    overdue = [
                        key
                        for key in sizes.seen
                        if key in inactive_counted and sizes.seen[key][1] <= inactive_counted[key]
                    ]
                    if overdue:
                        inactive_credited_bytes, inactive_counted, inactive_only_bytes = self.deleted_node_bytes(
                            connection
                        )
                        touched_shared.clear()
                        excess = self.held_bytes(connection) - inactive_credited_bytes - max_bytes
                        for key in inactive_only_bytes:
                            sizes.seen.pop(key, None)
                        if excess <= 0:
                            break
                    for key in sizes.seen:
                        if key in inactive_counted and sizes.seen[key][1] > inactive_counted[key]:
                            sizes.counted[key] = inactive_counted[key]
                            touched_shared.add(key)
            count, excess, after = self.evict_page(page, sizes, excess)
            evicted += count
            page_index += 1
            if excess <= 0 and self.item_deletes.lifecycle is not None:
                # Read ``data_version()`` before ``mutation_generations()`` (same WAL ordering as above): if a
                # restore, purge, or external write committed while the final page evicted, re-enter to reconcile
                # so restored rows and dropped inactive credits cannot leave live storage above ``max_bytes``.
                end_data_version = self.database.data_version()
                _, end_inactive_generation = self.database.mutation_generations()
                if end_inactive_generation != seen_inactive_generation or (
                    seen_data_version is not None and end_data_version != seen_data_version
                ):
                    excess = 1
        return evicted

    def evict_records(self, owner: str, rows: Sequence[tuple[RowMapping, int]]) -> int:
        """Delete the record items of ``owner`` in ``rows``, each with the bytes that deleting it frees, and add them
        to the losses of their origins. Return the number that it deleted: another writer can delete one first."""
        items, uses, losses = self.database.items_table, self.database.uses_table, self.database.losses_table
        metadata = {row["item_id"]: json.loads(row["metadata_json"]) for row, _ in rows}
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, scenarios_of(metadata.values()))
            # A new item can reuse a scanned ID. Lock in the same order as ItemDeletes.delete_rows and
            # release nodes, remove uses and charge losses only for the sequences the scan actually sized.
            locked = self.database.rows(connection, owner, list(metadata), lock=True, content=False)
            present = {row["sequence"] for row in locked.values()}
            kept = [(row, size) for row, size in rows if row["sequence"] in present]
            if not kept:
                return 0
            ids = [row["item_id"] for row, _ in kept]
            ended = delete(uses).where(uses.c.owner == owner, uses.c.item_id.in_(ids)).returning(uses.c.scenario)
            self.database.mark_sync(connection, owner, connection.execute(ended).scalars())
            connection.execute(delete(items).where(items.c.owner == owner, items.c.item_id.in_(ids)))
            self.database.trajectory_nodes(owner).release(
                connection, [int(row["sequence"]) for row, _ in kept if row["message_field"] is not None]
            )
            by_origin: dict[str, list[tuple[RowMapping, int]]] = {}
            for row, size in kept:
                by_origin.setdefault(metadata[row["item_id"]]["origin"]["scenario"], []).append((row, size))
            for scenario, members in by_origin.items():
                sequences = [int(row["sequence"]) for row, _ in members]
                added = RecordLoss(len(members), sum(size for _, size in members), min(sequences), max(sequences))
                mine = (losses.c.owner == owner, losses.c.scenario == scenario)
                previous = connection.execute(select(losses).where(*mine)).mappings().first()
                if previous is None:
                    connection.execute(
                        insert(losses).values(
                            owner=owner,
                            scenario=scenario,
                            record_count=added.record_count,
                            body_bytes=added.body_bytes,
                            first_sequence=added.first_sequence,
                            last_sequence=added.last_sequence,
                        )
                    )
                else:
                    connection.execute(
                        update(losses)
                        .where(*mine)
                        .values(
                            record_count=losses.c.record_count + added.record_count,
                            body_bytes=losses.c.body_bytes + added.body_bytes,
                            first_sequence=min(int(previous["first_sequence"]), added.first_sequence),
                            last_sequence=max(int(previous["last_sequence"]), added.last_sequence),
                        )
                    )
            return len(kept)

    def loss(self, owner: str, scenario: str) -> RecordLoss:
        check_owner(owner)
        losses = self.database.losses_table
        with self.database.transaction(read_only=True) as connection:
            row = (
                connection.execute(select(losses).where(losses.c.owner == owner, losses.c.scenario == scenario))
                .mappings()
                .first()
            )
        if row is None:
            return RecordLoss()
        return RecordLoss(
            *(int(row[name]) for name in ("record_count", "body_bytes", "first_sequence", "last_sequence"))
        )

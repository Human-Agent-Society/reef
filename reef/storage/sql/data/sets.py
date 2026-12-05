"""The sets of items of the SQL data store, the holds of the sets by scenarios, and the task collections."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import and_, delete, exists, func, insert, literal, select
from sqlalchemy.engine import Connection

from reef.core.values import canonical_json
from reef.storage.data.store import (
    HOLD_ITEM_KINDS,
    MAX_QUERY_LIMIT,
    ItemGroup,
    ScenarioHold,
    check_hold,
    check_owner,
    check_sets,
    held_sets,
)
from reef.storage.data.task_collections import TaskCollection
from reef.storage.sql.data.database import SQLDataDatabase

#: The name of the lock that serializes the writes of the holds of an owner and of the benchmarks of its items. No
#: scenario has this name.
HOLDS_LOCK = "\x00benchmark-holds"


class ItemSets:
    """The sets of the items of a data store, their holds by scenarios, and the task collections.

    Values: ``database`` is the data store's database. ``data_item_set`` has one row for each set of each item
    (``held_sets``), ``data_scenario_hold`` one row for each hold of a set by a scenario in a split, and
    ``data_collection`` one row for each ``TaskCollection`` of an owner. A write of a hold, or of the sets of an item,
    holds ``HOLDS_LOCK`` of the owner (``SQLDataDatabase.lock_scenarios``).

    Purpose: ``SQLDataStore`` delegates the operations of ``DataStore`` on sets, holds and collections to it. The item
    writes write the rows of the sets of their items with ``insert_sets``, and read the holds with ``holds_of``.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def sets(
        self,
        owner: str,
        kind: str,
        *,
        scenario: str | None = None,
        before: int | None = None,
        limit: int = MAX_QUERY_LIMIT,
    ) -> tuple[ItemGroup, ...]:
        check_sets(owner, kind, scenario, before, limit)
        item_sets, uses = self.database.item_sets_table, self.database.uses_table
        first = func.min(item_sets.c.sequence)
        statement = (
            select(item_sets.c.name, func.count(), first, func.max(item_sets.c.sequence))
            .where(item_sets.c.owner == owner, item_sets.c.kind == kind)
            .group_by(item_sets.c.name)
        )
        if scenario is not None:
            # An item that the scenario uses through several sets or splits counts once.
            used = exists().where(
                uses.c.owner == owner, uses.c.item_id == item_sets.c.item_id, uses.c.scenario == scenario
            )
            statement = statement.where(used)
        if before is not None:
            statement = statement.having(first < before)
        with self.database.transaction(read_only=True) as connection:
            found = connection.execute(statement.order_by(first.desc()).limit(limit)).all()
            metadata = self.database.metadata_of(connection, owner, [int(row[2]) for row in found])
        return tuple(
            ItemGroup(name, int(count), int(low), int(high), metadata[int(low)]) for name, count, low, high in found
        )

    def insert_sets(
        self, connection: Connection, owner: str, items: Mapping[str, tuple[int, Mapping[str, Any]]]
    ) -> None:
        """Insert the rows of ``data_item_set`` of each item ID in ``items``, which maps it to the item's sequence and
        metadata: one for each set of the item (``held_sets``)."""
        rows: list[dict[str, Any]] = []
        for item_id, (sequence, metadata) in items.items():
            set_kind, names = held_sets(metadata) or ("", ())
            rows.extend(
                {"owner": owner, "kind": set_kind, "name": name, "sequence": sequence, "item_id": item_id}
                for name in names
            )
        if rows:
            connection.execute(insert(self.database.item_sets_table), rows)

    def holds_of(
        self, connection: Connection, owner: str, sets: Mapping[str, Iterable[str]]
    ) -> dict[tuple[str, str], set[tuple[str, str]]]:
        """The holds of each set of ``sets`` (kind, names) by the scenarios of ``owner``: for the kind and the name
        of a held set, the scenario and the split of each hold of it."""
        holds = self.database.holds_table
        found: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for kind, names in sorted(sets.items()):
            wanted = sorted(set(names))
            if not wanted:
                continue
            for row in connection.execute(
                select(holds.c.name, holds.c.scenario, holds.c.split).where(
                    holds.c.owner == owner, holds.c.kind == kind, holds.c.name.in_(wanted)
                )
            ):
                found.setdefault((kind, row.name), set()).add((row.scenario, row.split))
        return found

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, set[str]]:
        check_owner(owner)
        found: dict[str, set[str]] = {benchmark: set() for benchmark in benchmarks}
        if not found:
            return found
        items, members = self.database.items_table, self.database.item_sets_table
        statement = (
            select(members.c.name, items.c.item_id)
            .join(items, and_(items.c.owner == members.c.owner, items.c.sequence == members.c.sequence))
            .where(
                members.c.owner == owner,
                members.c.kind == "benchmark",
                members.c.name.in_(found),
                items.c.kind == "task",
            )
        )
        with self.database.transaction(read_only=True) as connection:
            for benchmark, item_id in connection.execute(statement):
                found[benchmark].add(item_id)
        return found

    def collections(self, owner: str) -> tuple[TaskCollection, ...]:
        check_owner(owner)
        table = self.database.collections_table
        statement = select(table.c.collection_json).where(table.c.owner == owner).order_by(table.c.name)
        with self.database.transaction(read_only=True) as connection:
            return tuple(
                TaskCollection.from_json(json.loads(value)) for value in connection.execute(statement).scalars()
            )

    def write_collection(self, owner: str, collection: TaskCollection) -> None:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            connection.execute(delete(table).where(table.c.owner == owner, table.c.name == collection.name))
            connection.execute(
                insert(table).values(
                    owner=owner, name=collection.name, collection_json=canonical_json(collection.to_json())
                )
            )

    def delete_collection(self, owner: str, name: str) -> bool:
        check_owner(owner)
        table = self.database.collections_table
        with self.database.transaction() as connection:
            removed = connection.execute(delete(table).where(table.c.owner == owner, table.c.name == name))
            return removed.rowcount > 0

    def set_count(self, connection: Connection, owner: str, kind: str, name: str) -> int:
        """The number of items of ``owner`` in the set ``name`` of ``kind``."""
        return self.set_counts(connection, owner, kind, [name]).get(name, 0)

    def set_counts(self, connection: Connection, owner: str, kind: str, names: Iterable[str]) -> dict[str, int]:
        """The number of items of ``owner`` in each set of ``names`` of ``kind``, by name. A set with no item has no
        entry. One query reads the rows of ``data_item_set`` of the sets, not the items."""
        wanted = sorted(set(names))
        if not wanted:
            return {}
        item_sets = self.database.item_sets_table
        statement = (
            select(item_sets.c.name, func.count())
            .where(item_sets.c.owner == owner, item_sets.c.kind == kind, item_sets.c.name.in_(wanted))
            .group_by(item_sets.c.name)
        )
        return {str(row[0]): int(row[1]) for row in connection.execute(statement)}

    def hold(self, owner: str, scenario: str, kind: str, name: str, split: str) -> ScenarioHold:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        uses, holds = self.database.uses_table, self.database.holds_table
        with self.database.transaction() as connection:
            # No item joins or leaves the set until this commits, and each new use gets its sequence under the
            # scenario's lock (RFC #1219).
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            self.database.lock_scenarios(connection, owner, [scenario])
            held = connection.execute(
                select(holds.c.split).where(
                    holds.c.owner == owner,
                    holds.c.scenario == scenario,
                    holds.c.kind == kind,
                    holds.c.name == name,
                    holds.c.split == split,
                )
            ).first()
            if held is None:
                connection.execute(
                    insert(holds).values(owner=owner, scenario=scenario, kind=kind, name=name, split=split)
                )
                # One statement writes the use of each member, in the order of the items.
                item_sets = self.database.item_sets_table
                begun = (
                    select(
                        literal(owner),
                        item_sets.c.item_id,
                        literal(scenario),
                        literal(name),
                        literal(split),
                        item_sets.c.sequence,
                    )
                    .where(item_sets.c.owner == owner, item_sets.c.kind == kind, item_sets.c.name == name)
                    .order_by(item_sets.c.sequence)
                )
                connection.execute(
                    insert(uses).from_select(
                        ["owner", "item_id", "scenario", "held_set", "split", "item_sequence"], begun
                    )
                )
            return ScenarioHold(scenario, kind, name, split, self.set_count(connection, owner, kind, name))

    def release(self, owner: str, scenario: str, kind: str, name: str, split: str) -> bool:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        items, uses, holds = self.database.items_table, self.database.uses_table, self.database.holds_table
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            self.database.lock_scenarios(connection, owner, [scenario])
            ended = connection.execute(
                delete(holds).where(
                    holds.c.owner == owner,
                    holds.c.scenario == scenario,
                    holds.c.kind == kind,
                    holds.c.name == name,
                    holds.c.split == split,
                )
            ).rowcount
            # A benchmark and a trajectory set can have one name: only the items of this kind lose their use.
            members = select(items.c.item_id).where(items.c.owner == owner, items.c.kind == HOLD_ITEM_KINDS[kind])
            connection.execute(
                delete(uses).where(
                    uses.c.owner == owner,
                    uses.c.scenario == scenario,
                    uses.c.held_set == name,
                    uses.c.split == split,
                    uses.c.item_id.in_(members),
                )
            )
            return ended > 0

    def holds(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]:
        check_owner(owner)
        holds = self.database.holds_table
        statement = (
            select(holds.c.kind, holds.c.name, holds.c.split)
            .where(holds.c.owner == owner, holds.c.scenario == scenario)
            .order_by(holds.c.kind, holds.c.name, holds.c.split)
        )
        with self.database.transaction(read_only=True) as connection:
            rows = connection.execute(statement).all()
            counts = {
                kind: self.set_counts(connection, owner, kind, [row.name for row in rows if row.kind == kind])
                for kind in {row.kind for row in rows}
            }
        return tuple(
            ScenarioHold(scenario, row.kind, row.name, row.split, counts[row.kind].get(row.name, 0)) for row in rows
        )

    def holding_scenarios(self, owner: str, kind: str, names: Sequence[str]) -> tuple[str, ...]:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            holds = self.holds_of(connection, owner, {kind: names})
        return tuple(sorted({scenario for held in holds.values() for scenario, _ in held}))

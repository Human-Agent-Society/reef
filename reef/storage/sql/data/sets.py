"""The sets of items of the SQL data store, the holds of the sets by scenarios, and the task collections."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import and_, delete, exists, func, insert, literal, select, update
from sqlalchemy.engine import Connection

from reef.core.work.data import check_owner
from reef.storage.data.items import ItemGroup
from reef.storage.data.sets import (
    HOLD_ITEM_KINDS,
    HoldPreconditionError,
    ScenarioHold,
    ScenarioHolds,
    SetRevisionConflictError,
    check_expected_generation,
    check_expected_instance_id,
    check_held,
    check_hold,
    held_sets,
)
from reef.storage.data.task_collections import CollectionNotFoundError, TaskCollection, collection_benchmarks
from reef.storage.data.tasks import SPLIT_NAMES
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.tables import IN_LIST_SIZE, batches

#: The name of the lock that serializes the writes of the holds of an owner, of its collections and of the benchmarks
#: of its items. No scenario has this name.
HOLDS_LOCK = "\x00benchmark-holds"

#: A set whose items a scenario uses through its holds: the set's kind (a key of ``HOLD_ITEM_KINDS``), its name and
#: the split of the uses.
HeldSet = tuple[str, str, str]


def hold_generation(stored: str) -> str | None:
    """The ``ScenarioHold.generation`` of a hold row with ``stored`` in its ``generation`` column.

    An older Reef that still runs after the upgrade writes rows without the column, so they have its default, "".
    Such a hold has no generation until ``ItemSets.hold`` gives it one."""
    return stored or None


class ItemSets(ScenarioHolds):
    """The sets of the items of a data store, their holds by scenarios, and the task collections.

    Values: ``database`` is the data store's database. ``data_item_set`` has one row for each set of each item
    (``held_sets``), and ``data_scenario_hold`` one row for each hold of a set or a collection by a scenario in a
    split. A write of a hold, of a collection or of the sets of an item holds ``HOLDS_LOCK`` of the owner
    (``SQLDataDatabase.lock_scenarios``).

    Purpose: ``SQLDataStore`` gives it as ``DataStore.holds``, and reads the sets that have items with it. The item
    writes write the rows of the sets of their items with ``insert_sets``, and read the holds with ``holds_of``.
    ``SQLTaskCollections`` reads the collections with ``collections_of`` and changes the uses of a collection's
    holders with ``effective_holds`` and ``follow_holds``.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def set_groups(
        self,
        connection: Connection,
        owner: str,
        kind: str,
        *,
        scenario: str | None,
        names: Sequence[str] | None,
        after_name: str | None,
        limit: int,
    ) -> dict[str, ItemGroup]:
        """The first ``limit`` sets of ``kind`` of ``owner`` that have an item, in name order by code point, as
        ``ItemGroup`` by name: only those in ``names`` when it is given, only those whose name follows
        ``after_name`` when it is given, and with only the items that ``scenario`` uses when it is given
        (``DataStore.sets``). One query reads the rows of ``data_item_set``, and one the metadata of the first
        items."""
        item_sets, uses = self.database.item_sets_table, self.database.uses_table
        first = func.min(item_sets.c.sequence)
        # Code point order, as the reference store sorts: SQLite compares bytes, PostgreSQL only under "C".
        name = item_sets.c.name if connection.dialect.name == "sqlite" else item_sets.c.name.collate("C")
        statement = (
            select(item_sets.c.name, func.count(), first, func.max(item_sets.c.sequence))
            .where(item_sets.c.owner == owner, item_sets.c.kind == kind)
            .group_by(item_sets.c.name)
        )
        if names is not None:
            statement = statement.where(item_sets.c.name.in_(sorted(set(names))))
        if after_name is not None:
            statement = statement.where(name > after_name)
        if scenario is not None:
            # An item that the scenario uses through several sets or splits counts once.
            used = exists().where(
                uses.c.owner == owner, uses.c.item_id == item_sets.c.item_id, uses.c.scenario == scenario
            )
            statement = statement.where(used)
        found = connection.execute(statement.order_by(name).limit(limit)).all()
        metadata = self.database.metadata_of(connection, owner, [int(row[2]) for row in found])
        return {
            str(set_name): ItemGroup(set_name, int(count), int(low), int(high), metadata[int(low)])
            for set_name, count, low, high in found
        }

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
            for chunk in batches(wanted):
                for row in connection.execute(
                    select(holds.c.name, holds.c.scenario, holds.c.split).where(
                        holds.c.owner == owner, holds.c.kind == kind, holds.c.name.in_(chunk)
                    )
                ):
                    found.setdefault((kind, row.name), set()).add((row.scenario, row.split))
        benchmarks = set(sets.get("benchmark", ()))
        if benchmarks:
            # A scenario that holds a collection holds each of its benchmarks.
            rows = connection.execute(
                select(holds.c.name, holds.c.scenario, holds.c.split).where(
                    holds.c.owner == owner, holds.c.kind == "collection"
                )
            ).all()
            collections = self.collections_of(connection, owner) if rows else {}
            for row in rows:
                for benchmark in benchmarks.intersection(collection_benchmarks(collections, row.name)):
                    found.setdefault(("benchmark", benchmark), set()).add((row.scenario, row.split))
        return found

    def check_instances(
        self, connection: Connection, owner: str, expected_instance_ids: Mapping[str, Mapping[str, str]]
    ) -> None:
        """Raise ``SetRevisionConflictError`` unless ``owner`` has, for each set kind and set name of
        ``expected_instance_ids``, a stored set whose ``instance_id`` is the one that it maps the name to (RFC #2953).
        The caller holds ``HOLDS_LOCK``, so no stored set is made or deleted until its write commits."""
        table = self.database.stored_sets_table
        for kind, expected in sorted(expected_instance_ids.items()):
            found: dict[str, str] = {}
            for chunk in batches(sorted(expected)):
                statement = select(table.c.name, table.c.instance_id).where(
                    table.c.owner == owner, table.c.kind == kind, table.c.name.in_(chunk)
                )
                found.update((str(row.name), str(row.instance_id)) for row in connection.execute(statement))
            for name, instance_id in sorted(expected.items()):
                actual = found.get(name)
                if actual != instance_id:
                    state = "absent" if actual is None else f"instance {actual!r}"
                    raise SetRevisionConflictError(
                        f"{kind} {name!r} of {owner!r} is {state}, not instance {instance_id!r}"
                    )

    def collections_of(self, connection: Connection, owner: str) -> dict[str, TaskCollection]:
        """The collections of ``owner`` by name, in name order, read in the caller's transaction."""
        table = self.database.collections_table
        statement = select(table.c.collection_json).where(table.c.owner == owner).order_by(table.c.name)
        stored = (TaskCollection.from_json(json.loads(value)) for value in connection.execute(statement).scalars())
        return {collection.name: collection for collection in stored}

    def effective_holds(
        self,
        connection: Connection,
        owner: str,
        scenarios: Iterable[str],
        collections: Mapping[str, TaskCollection],
    ) -> dict[str, set[HeldSet]]:
        """The sets whose items each scenario of ``scenarios`` of ``owner`` uses through its holds, by scenario: each
        benchmark and trajectory set that it holds, and each benchmark of each collection that it holds
        (``collection_benchmarks`` of ``collections``, the collections of ``owner``), each in the split of the
        hold. A benchmark that two holds give in one split is one ``HeldSet``."""
        holds = self.database.holds_table
        found: dict[str, set[HeldSet]] = {scenario: set() for scenario in scenarios}
        if not found:
            return found
        for row in connection.execute(
            select(holds.c.scenario, holds.c.kind, holds.c.name, holds.c.split).where(
                holds.c.owner == owner, holds.c.scenario.in_(sorted(found))
            )
        ):
            if row.kind == "collection":
                benchmarks = collection_benchmarks(collections, row.name)
                found[row.scenario].update(("benchmark", benchmark, row.split) for benchmark in benchmarks)
            else:
                found[row.scenario].add((row.kind, row.name, row.split))
        return found

    def follow_holds(
        self,
        connection: Connection,
        owner: str,
        before: Mapping[str, set[HeldSet]],
        collections: Mapping[str, TaskCollection],
    ) -> None:
        """Make the uses of each scenario of ``before`` follow its holds after a write of its holds or of the
        collections of ``owner``. ``before`` maps the scenario to its ``effective_holds`` before the write, and
        ``collections`` are the collections of ``owner`` after it. A set that the scenario holds now and did not hold
        gives it a use of each of its items, in the order of the items. A set that it held and does not hold now ends
        the uses of its items through the set. The caller holds ``HOLDS_LOCK`` and the locks of the scenarios."""
        after = self.effective_holds(connection, owner, before, collections)
        items, uses, item_sets = self.database.items_table, self.database.uses_table, self.database.item_sets_table
        self.database.mark_sync(connection, owner, (name for name in before if before[name] != after[name]))
        for scenario in sorted(before):
            for kind, name, split in sorted(after[scenario] - before[scenario]):
                # One statement writes the use of each member, in the order of the items.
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
            for kind, name, split in sorted(before[scenario] - after[scenario]):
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

    def benchmark_item_ids(self, owner: str, benchmarks: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """The IDs of the task items of each benchmark of ``benchmarks`` that ``owner`` stores, in the order of
        their sequences (``DataStore.benchmark_item_ids``). Reads benchmarks in ``batches`` inside one snapshot."""
        check_owner(owner)
        if not benchmarks:
            return {}
        with self.database.transaction(read_only=True) as connection:
            return self.benchmark_members(connection, owner, benchmarks)

    def benchmark_members(
        self, connection: Connection, owner: str, benchmarks: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """The ordered task IDs of each benchmark in the caller's snapshot."""
        found: dict[str, list[str]] = {benchmark: [] for benchmark in benchmarks}
        items, members = self.database.items_table, self.database.item_sets_table
        for chunk in batches(list(found)):
            statement = (
                select(members.c.name, items.c.item_id)
                .join(items, and_(items.c.owner == members.c.owner, items.c.sequence == members.c.sequence))
                .where(
                    members.c.owner == owner,
                    members.c.kind == "benchmark",
                    members.c.name.in_(chunk),
                    items.c.kind == "task",
                )
                .order_by(members.c.sequence)
            )
            for benchmark, item_id in connection.execute(statement):
                found[benchmark].append(item_id)
        return {benchmark: tuple(item_ids) for benchmark, item_ids in found.items()}

    def benchmark_counts(self, owner: str, benchmarks: Sequence[str]) -> dict[str, int]:
        """Map each requested benchmark to its current task count using ``set_counts`` in one read-only snapshot."""
        check_owner(owner)
        wanted = list(dict.fromkeys(benchmarks))
        if not wanted:
            return {}
        with self.database.transaction(read_only=True) as connection:
            counts = self.set_counts(connection, owner, "benchmark", wanted)
        return {benchmark: counts.get(benchmark, 0) for benchmark in benchmarks}

    def collection_task_counts(self, owner: str, collections: Mapping[str, Sequence[str]]) -> dict[str, int]:
        """Map each collection name to its distinct task count, in one read-only snapshot.

        The number of queries does not grow with the number of collections. ``set_counts`` counts the collections of
        one benchmark. The others share one read of the members of their benchmarks, because a task of two benchmarks
        counts once."""
        check_owner(owner)
        expanded = {name: set(benchmarks) for name, benchmarks in collections.items()}
        single = {benchmark for benchmarks in expanded.values() if len(benchmarks) == 1 for benchmark in benchmarks}
        shared = {benchmark for benchmarks in expanded.values() if len(benchmarks) > 1 for benchmark in benchmarks}
        members: dict[str, set[str]] = {benchmark: set() for benchmark in shared}
        item_sets = self.database.item_sets_table
        with self.database.transaction(read_only=True) as connection:
            counts = self.set_counts(connection, owner, "benchmark", single)
            for chunk in batches(sorted(shared)):
                statement = select(item_sets.c.name, item_sets.c.item_id).where(
                    item_sets.c.owner == owner, item_sets.c.kind == "benchmark", item_sets.c.name.in_(chunk)
                )
                for benchmark, item_id in connection.execute(statement):
                    members[benchmark].add(item_id)
        return {
            name: (
                sum(counts.get(benchmark, 0) for benchmark in benchmarks)
                if len(benchmarks) <= 1
                else len(set().union(*(members[benchmark] for benchmark in benchmarks)))
            )
            for name, benchmarks in expanded.items()
        }

    def collection_counts(self, owner: str, benchmarks: Sequence[str]) -> tuple[dict[str, int], int]:
        """``DataStore.collection_counts``: ``set_counts`` and ``collection_count`` in one read-only snapshot."""
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            counts = self.set_counts(connection, owner, "benchmark", benchmarks)
            total = self.collection_count(connection, owner, benchmarks)
        return {benchmark: counts.get(benchmark, 0) for benchmark in benchmarks}, total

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
        counts: dict[str, int] = {}
        for chunk in batches(wanted):
            statement = (
                select(item_sets.c.name, func.count())
                .where(item_sets.c.owner == owner, item_sets.c.kind == kind, item_sets.c.name.in_(chunk))
                .group_by(item_sets.c.name)
            )
            for row in connection.execute(statement):
                counts[str(row[0])] = int(row[1])
        return counts

    def collection_count(self, connection: Connection, owner: str, benchmarks: Iterable[str]) -> int:
        """The number of distinct task items of ``owner`` in the benchmarks ``benchmarks``: a task of two of them
        counts once."""
        wanted = sorted(set(benchmarks))
        if not wanted:
            return 0
        item_sets = self.database.item_sets_table
        if len(wanted) <= IN_LIST_SIZE:
            count_statement = select(func.count(item_sets.c.item_id.distinct())).where(
                item_sets.c.owner == owner, item_sets.c.kind == "benchmark", item_sets.c.name.in_(wanted)
            )
            return int(connection.execute(count_statement).scalar_one())
        seen: set[str] = set()
        for chunk in batches(wanted):
            id_statement = (
                select(item_sets.c.item_id)
                .where(item_sets.c.owner == owner, item_sets.c.kind == "benchmark", item_sets.c.name.in_(chunk))
                .distinct()
            )
            seen.update(connection.execute(id_statement).scalars())
        return len(seen)

    def hold(
        self, owner: str, scenario: str, kind: str, name: str, split: str, *, expected_instance_id: str | None = None
    ) -> ScenarioHold:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        if expected_instance_id is not None:
            check_expected_instance_id(kind, expected_instance_id)
        with self.database.transaction() as connection:
            # No item joins or leaves the set, no stored set is made or deleted, and no collection changes, until
            # this commits, and each new use gets its sequence under the scenario's lock (RFC #1219).
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            if expected_instance_id is not None:
                self.check_instances(connection, owner, {kind: {name: expected_instance_id}})
            self.database.lock_scenarios(connection, owner, [scenario])
            collections = self.collections_of(connection, owner)
            if kind == "collection" and name not in collections:
                raise CollectionNotFoundError(f"{owner!r} stores no collection {name!r}")
            generation = self.hold_in(connection, owner, scenario, kind, name, split, collections)
            if kind == "collection":
                count = self.collection_count(connection, owner, collection_benchmarks(collections, name))
            else:
                count = self.set_count(connection, owner, kind, name)
            return ScenarioHold(scenario, kind, name, split, count, generation=generation)

    def hold_in(
        self,
        connection: Connection,
        owner: str,
        scenario: str,
        kind: str,
        name: str,
        split: str,
        collections: Mapping[str, TaskCollection],
    ) -> str:
        """Write the hold that ``hold`` makes, with the uses that it gives, and return its generation. The caller's
        transaction on ``connection`` holds ``HOLDS_LOCK`` and then the lock of ``scenario``, and ``collections`` are
        the collections of ``owner``."""
        holds = self.database.holds_table
        this_hold = and_(
            holds.c.owner == owner,
            holds.c.scenario == scenario,
            holds.c.kind == kind,
            holds.c.name == name,
            holds.c.split == split,
        )
        held = connection.execute(select(holds.c.generation).where(this_hold)).first()
        generation = None if held is None else hold_generation(held.generation)
        if generation is not None:
            return generation
        generation = uuid.uuid4().hex
        if held is not None:
            connection.execute(update(holds).where(this_hold).values(generation=generation))
            return generation
        before = self.effective_holds(connection, owner, [scenario], collections)
        connection.execute(
            insert(holds).values(
                owner=owner, scenario=scenario, kind=kind, name=name, split=split, generation=generation
            )
        )
        self.follow_holds(connection, owner, before, collections)
        return generation

    def release(
        self, owner: str, scenario: str, kind: str, name: str, split: str, *, expected_generation: str | None = None
    ) -> bool:
        check_owner(owner)
        check_hold(scenario, kind, name, split)
        if expected_generation is not None:
            check_expected_generation(expected_generation)
        holds = self.database.holds_table
        with self.database.transaction() as connection:
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            self.database.lock_scenarios(connection, owner, [scenario])
            if expected_generation is not None:
                current = connection.execute(
                    select(holds.c.generation).where(
                        holds.c.owner == owner,
                        holds.c.scenario == scenario,
                        holds.c.kind == kind,
                        holds.c.name == name,
                        holds.c.split == split,
                    )
                ).scalar_one_or_none()
                if current is None:
                    raise HoldPreconditionError(
                        f"scenario {scenario!r} of {owner!r} does not hold {kind} {name!r} in {split!r}"
                    )
                if current != expected_generation:
                    raise HoldPreconditionError(
                        f"hold of {kind} {name!r} in {split!r} by {scenario!r} has generation {current!r}, "
                        f"expected {expected_generation!r}"
                    )
            collections = self.collections_of(connection, owner)
            before = self.effective_holds(connection, owner, [scenario], collections)
            ended = connection.execute(
                delete(holds).where(
                    holds.c.owner == owner,
                    holds.c.scenario == scenario,
                    holds.c.kind == kind,
                    holds.c.name == name,
                    holds.c.split == split,
                )
            ).rowcount
            if ended > 0:
                # The uses of a benchmark that another hold of the scenario gives stay.
                self.follow_holds(connection, owner, before, collections)
            return ended > 0

    def of_scenario(self, owner: str, scenario: str) -> tuple[ScenarioHold, ...]:
        check_owner(owner)
        holds = self.database.holds_table
        statement = (
            select(holds.c.kind, holds.c.name, holds.c.split, holds.c.generation)
            .where(holds.c.owner == owner, holds.c.scenario == scenario)
            .order_by(holds.c.kind, holds.c.name, holds.c.split)
        )
        with self.database.transaction(read_only=True) as connection:
            rows = connection.execute(statement).all()
            counts = {
                kind: self.set_counts(connection, owner, kind, [row.name for row in rows if row.kind == kind])
                for kind in {row.kind for row in rows} - {"collection"}
            }
            held = {row.name for row in rows if row.kind == "collection"}
            collections = self.collections_of(connection, owner) if held else {}
            counts["collection"] = {
                name: self.collection_count(connection, owner, collection_benchmarks(collections, name))
                for name in held
            }
        return tuple(
            ScenarioHold(
                scenario,
                row.kind,
                row.name,
                row.split,
                counts[row.kind].get(row.name, 0),
                generation=hold_generation(row.generation),
            )
            for row in rows
        )

    def holders(self, owner: str, kind: str, names: Sequence[str], *, split: str | None = None) -> tuple[str, ...]:
        check_owner(owner)
        if split is not None and split not in SPLIT_NAMES:
            raise ValueError(f"a hold's split is one of {', '.join(SPLIT_NAMES)}")
        with self.database.transaction(read_only=True) as connection:
            holds = self.holds_of(connection, owner, {kind: names})
        return tuple(
            sorted(
                {
                    scenario
                    for held in holds.values()
                    for scenario, hold_split in held
                    if split is None or hold_split == split
                }
            )
        )

    def holds_of_set_in(
        self,
        connection: Connection,
        owner: str,
        kind: str,
        name: str,
        *,
        collections: Mapping[str, TaskCollection] | None = None,
    ) -> list[tuple[str, str, str | None, str | None]]:
        """The direct and collection-derived holds of ``name`` of ``kind`` in the caller's transaction.

        Returns ``(scenario, split, via, generation)`` entries sorted by scenario, split, direct hold first, and
        ``via``. Direct holds carry their ``hold_generation``; collection-derived holds carry ``None``.
        When ``kind`` is ``benchmark``, pass ``collections`` if the caller already read the owner's collections."""
        holds = self.database.holds_table
        # Each read finds its rows through the index data_scenario_hold_by_set (owner, kind, name).
        direct = select(holds.c.scenario, holds.c.split, holds.c.generation).where(
            holds.c.owner == owner, holds.c.kind == kind, holds.c.name == name
        )
        found: list[tuple[str, str, str | None, str | None]] = [
            (row.scenario, row.split, None, hold_generation(row.generation)) for row in connection.execute(direct)
        ]
        if kind == "benchmark":
            # A scenario that holds a collection holds each benchmark of the collection.
            rows = connection.execute(
                select(holds.c.scenario, holds.c.name, holds.c.split).where(
                    holds.c.owner == owner, holds.c.kind == "collection"
                )
            ).all()
            if rows:
                known = self.collections_of(connection, owner) if collections is None else collections
                held = {row.name for row in rows}
                giving = {collection for collection in held if name in collection_benchmarks(known, collection)}
                found.extend((row.scenario, row.split, row.name, None) for row in rows if row.name in giving)
        found.sort(key=lambda hold: (hold[0], hold[1], hold[2] is not None, hold[2] or ""))
        return found

    def holds_of_set(self, owner: str, kind: str, name: str) -> tuple[ScenarioHold, ...]:
        check_owner(owner)
        check_held(kind, name)
        with self.database.transaction(read_only=True) as connection:
            found = self.holds_of_set_in(connection, owner, kind, name)
            if not found:
                return ()
            if kind == "collection":
                benchmarks = collection_benchmarks(self.collections_of(connection, owner), name)
                count = self.collection_count(connection, owner, benchmarks)
            else:
                count = self.set_count(connection, owner, kind, name)
        return tuple(
            ScenarioHold(scenario, kind, name, split, count, via, generation=generation)
            for scenario, split, via, generation in found
        )

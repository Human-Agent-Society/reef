"""The uses of the items of the SQL data store by scenarios, and the locks that order them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import batched
from typing import Any

from sqlalchemy import bindparam, delete, func, insert, select, tuple_
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from reef.core.errors import ServiceUnavailableError
from reef.core.work.data import MAX_QUERY_LIMIT, check_owner
from reef.storage.data.item_uses import ItemUses
from reef.storage.data.items import ItemUse, SetMembers, StoredItem
from reef.storage.data.metadata import record_link_scope
from reef.storage.data.queries import check_page
from reef.storage.data.sets import held_sets
from reef.storage.sql.data.database import SQLDataDatabase, stored_items
from reef.storage.sql.data.sets import HOLDS_LOCK, ItemSets
from reef.storage.sql.postgres_engine import NO_ANSWER
from reef.storage.sql.tables import IN_LIST_SIZE, batches


def scenarios_of(metadata: Iterable[Mapping[str, Any]]) -> set[str]:
    """The scenarios whose order a write of items with ``metadata`` changes: those that use them, and the origin of a
    record item, whose trajectory nodes it changes."""
    names: set[str] = set()
    for value in metadata:
        names.update(value.get("scenarios", {}))
        if value["kind"] == "record":
            names.add(value["origin"]["scenario"])
    return names


def shared_scenarios(metadata: Iterable[Mapping[str, Any]]) -> set[str]:
    """The scenarios that a create of items with ``metadata`` can lock shared: the origin of each record item whose
    nodes are in a scope of its own, such as an evaluation call (``record_link_scope``), and that no item of the
    create uses or links in the origin's scope.

    Such an item is in no listing of a scenario, so the order of its commit does not matter to a reader that pages
    with ``after``. Two writes of one scope at once each read their parents before the lock, as every create does,
    so a node can get a shorter parent than it would after the other write; its entries are still complete
    (``TrajectoryNodes.append_many``). So these writes need not wait for each other. The shared lock still waits for
    a write that locks the scenario alone: a write of the scenario's own items, a release of its nodes, or the end
    of its generation.
    """
    values = list(metadata)
    scoped = {value["origin"]["scenario"] for value in values if value["kind"] == "record"}
    own: set[str] = set()
    for value in values:
        own.update(value.get("scenarios", {}))
        if value["kind"] == "record" and record_link_scope(value) == value["origin"]["scenario"]:
            own.add(value["origin"]["scenario"])
    return scoped - own


class SQLItemUses(ItemUses):
    """The uses of the items of a data store by scenarios.

    Values: ``database`` is the data store's database, and ``item_sets`` the sets of its items, whose holds give uses.
    ``data_item_use`` has one row for each use of an item by a scenario: its split, its held set (``""`` for the use
    of the item's own ``scenarios`` metadata), its own sequence and the sequence of the item.

    Purpose: ``SQLDataStore`` gives it as ``DataStore.uses``. The item writes and deletes take
    the locks of a write with ``lock_uses`` and write the uses of their items with ``write_uses``, so that a use gets
    its sequence under the lock of its scenario.
    """

    def __init__(self, database: SQLDataDatabase, item_sets: ItemSets) -> None:
        self.database = database
        self.item_sets = item_sets

    def sync_revisions(self, scopes: Sequence[tuple[str, str]]) -> dict[tuple[str, str], tuple[str, float]]:
        if not scopes:
            return {}
        if len(scopes) > MAX_QUERY_LIMIT:
            raise ValueError(f"a sync check names at most {MAX_QUERY_LIMIT} scenarios")
        table = self.database.sync_revisions_table
        # Each scope binds two parameters. Larger checks read all batches from the same snapshot.
        size = IN_LIST_SIZE // 2
        revisions: dict[tuple[str, str], tuple[str, float]] = {}
        try:
            with self.database.transaction(read_only=True, single_read=len(scopes) <= size) as connection:
                for batch in batches(scopes, size):
                    rows = connection.execute(select(table).where(tuple_(table.c.owner, table.c.scenario).in_(batch)))
                    for row in rows:
                        revisions[row.owner, row.scenario] = (row.revision, row.changed_at)
        except (OperationalError, InterfaceError, PoolTimeoutError) as exc:
            raise ServiceUnavailableError("data sync revisions are unavailable") from exc
        return revisions

    def request_sync(self, owner: str, scenario: str) -> bool:
        with self.database.transaction() as connection:
            self.database.mark_sync(connection, check_owner(owner), [check_owner(scenario)])
        return True

    def page(
        self,
        owner: str,
        scenario: str,
        *,
        kinds: Sequence[str],
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
    ) -> tuple[ItemUse, ...]:
        check_page(owner, after, limit)
        check_owner(scenario)
        items, uses = self.database.items_table, self.database.uses_table
        # The join reads each item by ``item_sequence``, the primary key of ``data_item``, as ``filtered`` does.
        # A join on (``owner``, ``item_id``) made the database read every use of the scenario, of any kind, and
        # discard the uses of the other kinds after the join.
        # Without ``content``, the database reads and sends no content that ``stored_items`` would drop.
        columns = (
            tuple(items.c)
            if content
            else (
                items.c.sequence,
                items.c.owner,
                items.c.item_id,
                items.c.metadata_json,
                items.c.metadata_revision,
                items.c.digest,
            )
        )
        statement = (
            select(
                *columns,
                uses.c.sequence.label("use_sequence"),
                uses.c.split.label("use_split"),
                uses.c.held_set.label("use_held_set"),
            )
            .select_from(uses.join(items, items.c.sequence == uses.c.item_sequence))
            .where(
                items.c.owner == owner,
                uses.c.owner == owner,
                uses.c.scenario == scenario,
                uses.c.sequence > after,
                items.c.kind.in_(kinds),
            )
            .order_by(uses.c.sequence)
            .limit(limit)
        )
        found, texts = self.database.read_rows(
            owner, lambda connection: connection.execute(statement).mappings().all(), content=content
        )
        return tuple(
            ItemUse(int(row["use_sequence"]), item, row["use_split"], row["use_held_set"] or None)
            for row, item in zip(found, stored_items(found, texts), strict=True)
        )

    def splits(self, owner: str, scenario: str, item_ids: Sequence[str]) -> dict[str, frozenset[str]]:
        check_owner(owner)
        with self.database.transaction(read_only=True) as connection:
            return self.splits_in(connection, owner, scenario, item_ids)

    def splits_in(
        self, connection: Connection, owner: str, scenario: str, item_ids: Sequence[str]
    ) -> dict[str, frozenset[str]]:
        """``splits`` in the caller's transaction on ``connection``."""
        items, uses = self.database.items_table, self.database.uses_table
        found: dict[str, set[str]] = {}
        for batch in batched(dict.fromkeys(item_ids), MAX_QUERY_LIMIT):
            # The sequences of the items find the uses in ``data_item_use_by_item``. The index of the uses on
            # ``item_id`` has the collation of the database, which is slow for a long list (``item_id_in``).
            sequences = select(items.c.sequence).where(items.c.owner == owner, self.database.has_id_in(batch))
            statement = select(uses.c.item_id, uses.c.split).where(
                uses.c.owner == owner, uses.c.scenario == scenario, uses.c.item_sequence.in_(sequences)
            )
            for row in connection.execute(statement):
                found.setdefault(row.item_id, set()).add(row.split)
        return {item_id: frozenset(splits) for item_id, splits in found.items()}

    def set_members(self, owner: str, scenario: str, sets: Sequence[tuple[str, str | None]]) -> SetMembers:
        scenarios = {check_owner(scenario), *(check_owner(user) for _, user in sets if user is not None)}
        check_owner(owner)
        items, uses, item_sets = self.database.items_table, self.database.uses_table, self.database.item_sets_table
        members: dict[str, set[int]] = {name: set() for name, _ in sets}
        splits: dict[str, dict[int, set[str]]] = {user: {} for user in scenarios}
        rows: list[RowMapping] = []
        with self.database.transaction(read_only=True) as connection:
            for names in batches(members):
                named = (item_sets.c.owner == owner, item_sets.c.kind == "trajectory_set", item_sets.c.name.in_(names))
                found_members = select(item_sets.c.name, item_sets.c.sequence).where(*named)
                for name, sequence in connection.execute(found_members):
                    members[name].add(int(sequence))
                # The sequences find the uses in ``data_item_use_by_item`` without a comparison of item IDs.
                statement = select(uses.c.scenario, uses.c.item_sequence, uses.c.split).where(
                    uses.c.owner == owner,
                    uses.c.scenario.in_(sorted(scenarios)),
                    uses.c.item_sequence.in_(select(item_sets.c.sequence).where(*named)),
                )
                for user, sequence, split in connection.execute(statement):
                    splits[user].setdefault(int(sequence), set()).add(split)
            selected = {
                (name, user): sorted(members[name] if user is None else members[name] & splits[user].keys())
                for name, user in sets
            }
            for batch in batches(sorted(set().union(*selected.values()))):
                statement = select(
                    items.c.sequence,
                    items.c.owner,
                    items.c.item_id,
                    items.c.metadata_json,
                    items.c.metadata_revision,
                    items.c.digest,
                ).where(self.database.owner_by_sequence(owner), items.c.sequence.in_(batch))
                rows.extend(connection.execute(statement).mappings())
        found = {item.sequence: item for item in stored_items(rows)}
        return SetMembers(
            {source: tuple(found[sequence] for sequence in sequences) for source, sequences in selected.items()},
            {
                found[sequence].item_id: frozenset(used)
                for sequence, used in splits[scenario].items()
                if sequence in found
            },
        )

    def record_watermarks(self, owner: str) -> dict[str, int]:
        check_owner(owner)
        items, uses = self.database.items_table, self.database.uses_table
        # The item sequence, not the use sequence: it is the cursor of ``query`` with a scenario.
        statement = (
            select(uses.c.scenario, func.max(uses.c.item_sequence))
            .join(items, items.c.sequence == uses.c.item_sequence)
            .where(uses.c.owner == owner, items.c.owner == owner, items.c.kind == "record")
            .group_by(uses.c.scenario)
            .order_by(uses.c.scenario)
        )
        with self.database.transaction(read_only=True) as connection:
            return {scenario: int(sequence) for scenario, sequence in connection.execute(statement)}

    def write_uses(
        self,
        connection: Connection,
        owner: str,
        items: Mapping[str, tuple[int, Mapping[str, Any]]],
        holds: Mapping[tuple[str, str], set[tuple[str, str]]] | None,
        *,
        inserted: bool = False,
    ) -> None:
        """Make the uses of each item ID in ``items``, which maps it to the item's sequence and metadata, those that
        its metadata gives: one for each scenario of its ``scenarios``, and one for each hold in ``holds``
        (``holds_of``) of a set of the item (``held_sets``). With None for ``holds``, the write leaves the uses that
        holds give: the caller did not change the sets of the items, and does not hold ``HOLDS_LOCK``. An unchanged
        use keeps its row and sequence, and a new use gets a new row. One statement for each ``IN_LIST_SIZE`` items
        reads the uses, and at most two statements write them. ``inserted`` says that this transaction inserted the
        items. They have no use to read then, because the delete of an item deletes its uses with it."""
        uses = self.database.uses_table
        metadata = {item_id: value for item_id, (_, value) in items.items()}
        wanted: dict[str, set[tuple[str, str, str]]] = {}
        for item_id, value in metadata.items():
            wanted[item_id] = {(scenario, "", split) for scenario, split in value["scenarios"].items()}
            kind, names = held_sets(value) or ("", ())
            if holds is not None:
                for name in names:
                    wanted[item_id].update((scenario, name, split) for scenario, split in holds.get((kind, name), ()))
        current: dict[str, set[tuple[str, str, str]]] = {item_id: set() for item_id in metadata}
        own = () if holds is not None else (uses.c.held_set == "",)
        for item_ids in () if inserted else batches(metadata):
            for row in connection.execute(
                select(uses.c.item_id, uses.c.scenario, uses.c.held_set, uses.c.split).where(
                    uses.c.owner == owner, uses.c.item_id.in_(item_ids), *own
                )
            ):
                current[row.item_id].add((row.scenario, row.held_set, row.split))
        ended = [
            {"row_item_id": item_id, "row_scenario": scenario, "row_held_set": held_set, "row_split": split}
            for item_id, kept in wanted.items()
            for scenario, held_set, split in sorted(current[item_id] - kept)
        ]
        if ended:
            self.database.mark_sync(connection, owner, (row["row_scenario"] for row in ended))
            connection.execute(
                delete(uses).where(
                    uses.c.owner == owner,
                    uses.c.item_id == bindparam("row_item_id"),
                    uses.c.scenario == bindparam("row_scenario"),
                    uses.c.held_set == bindparam("row_held_set"),
                    uses.c.split == bindparam("row_split"),
                ),
                ended,
            )
        begun = [
            {
                "owner": owner,
                "item_id": item_id,
                "scenario": scenario,
                "held_set": held_set,
                "split": split,
                "item_sequence": items[item_id][0],
            }
            for item_id, kept in wanted.items()
            for scenario, held_set, split in sorted(kept - current[item_id])
        ]
        if begun:
            connection.execute(insert(uses).inline(), begun, execution_options=NO_ANSWER)
            self.database.mark_sync(connection, owner, (str(row["scenario"]) for row in begun))

    def lock_uses(
        self, connection: Connection, owner: str, metadata: Iterable[Mapping[str, Any]], held_now: bool = True
    ) -> dict[tuple[str, str], set[tuple[str, str]]]:
        """Take the locks of a write of items with ``metadata``, and return the holds of their sets (``holds_of``).
        ``held_now`` is that of ``SQLDataDatabase.lock_scenarios``.

        A write of an item of a set takes ``HOLDS_LOCK`` first, so that no hold of the set begins or ends until the
        write commits. It then locks, in one call, the scenarios of the items (``scenarios_of``) and the scenarios
        that hold their sets: each gets a use, and a use gets its sequence under the scenario's lock.
        """
        values = list(metadata)
        sets: dict[str, set[str]] = {}
        for value in values:
            kind, names = held_sets(value) or ("", ())
            sets.setdefault(kind, set()).update(names)
        holds: dict[tuple[str, str], set[tuple[str, str]]] = {}
        if any(sets.values()):
            self.database.lock_scenarios(connection, owner, [HOLDS_LOCK])
            holds = self.item_sets.holds_of(connection, owner, sets)
        holding = {scenario for held in holds.values() for scenario, _ in held}
        shared = shared_scenarios(values) - holding
        self.database.lock_scenarios(
            connection, owner, (scenarios_of(values) | holding) - shared, shared=shared, held_now=held_now
        )
        return holds

    def begin_uses_again(self, connection: Connection, owner: str, stored: StoredItem) -> None:
        """Give each use of the item ``stored`` a new use sequence, in the order of the uses, so that a trainer that
        pages by use sequence reads the item again after a replace."""
        uses = self.database.uses_table
        where = (uses.c.owner == owner, uses.c.item_id == stored.item_id)
        begun = [
            {
                "owner": owner,
                "item_id": stored.item_id,
                "scenario": use.scenario,
                "held_set": use.held_set,
                "split": use.split,
                "item_sequence": stored.sequence,
            }
            for use in connection.execute(
                select(uses.c.scenario, uses.c.held_set, uses.c.split).where(*where).order_by(uses.c.sequence)
            )
        ]
        connection.execute(delete(uses).where(*where))
        if begun:
            connection.execute(insert(uses), begun)
            self.database.mark_sync(connection, owner, (str(row["scenario"]) for row in begun))

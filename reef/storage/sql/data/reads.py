"""The reads of the items of the SQL data store: by ID, by query, by scenario use, and by group."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Column, FromClause, Table, and_, exists, func, select
from sqlalchemy.sql.elements import ColumnElement

from reef.storage.data.items import ItemGroup, ItemKind, ItemUse, StoredItem
from reef.storage.data.metadata import check_owner
from reef.storage.data.queries import MAX_QUERY_LIMIT, check_filters, check_groups, check_query
from reef.storage.data.store import RecordLink
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.tables import batches


class ItemReads:
    """The reads of the items of a data store.

    Values: ``database`` is the data store's database. Each read runs in one read-only transaction of it, and reads
    the content of the items, from their rows or segment lines, only when it is asked for.

    Purpose: ``SQLDataStore`` delegates the item reads of ``DataStore`` to it: ``read``, ``read_many``, ``query``,
    ``count``, ``last_sequence``, ``scenario_items``, ``groups`` and ``record_links``.
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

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
        check_groups(owner, kind, key, scenario, before, limit)
        items = self.database.items_table
        values = (
            select(items.c.sequence, self.database.metadata_string(key).label("value"))
            .where(items.c.owner == owner, items.c.kind == kind)
            .where(*self.used_by(owner, items, scenario))
            .subquery()
        )
        first = func.min(values.c.sequence)
        statement = select(values.c.value, func.count(), first, func.max(values.c.sequence)).group_by(values.c.value)
        if before is not None:
            statement = statement.having(first < before)
        with self.database.transaction(read_only=True) as connection:
            found = connection.execute(statement.order_by(first.desc()).limit(limit)).all()
            metadata = self.database.metadata_of(connection, owner, [int(row[2]) for row in found])
        return tuple(
            ItemGroup(value, int(count), int(low), int(high), metadata[int(low)]) for value, count, low, high in found
        )

    def read(self, owner: str, item_id: str) -> StoredItem | None:
        found = self.read_many(owner, [item_id])
        return found[0] if found else None

    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        check_owner(owner)
        unique_ids = list(dict.fromkeys(item_ids))
        with self.database.transaction(read_only=True, segment_access="read" if content else None) as connection:
            # One query for the rows, and one segment read for the content of all of them.
            rows = self.database.rows(connection, owner, unique_ids, content=content)
            found = [rows[item_id] for item_id in unique_ids if item_id in rows]
            return self.database.stored_items(connection, owner, found, content=content)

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
        items = self.database.items_table
        # Without content, read only the columns of the metadata: content_json can be large.
        columns = (
            (items,)
            if content
            else (items.c.sequence, items.c.owner, items.c.item_id, items.c.metadata_json, items.c.digest)
        )
        source, sequence, conditions = self.filtered(owner, kind, scenario, origin, request_type, after)
        statement = select(*columns).select_from(source).where(*conditions)
        if group is not None:
            value = self.database.metadata_string(group[0])
            statement = statement.where(value.is_(None) if group[1] is None else value == group[1])
            if group[0] == "evaluation_id" and group[1] is not None:
                # The same condition in the form of the index data_item_by_evaluation_sequence, which finds the rows.
                statement = statement.where(self.database.evaluation_id() == group[1])
        for set_kind, name in (("benchmark", benchmark), ("trajectory_set", trajectory_set)):
            if name is not None:
                member = self.database.item_sets_table.alias(f"{set_kind}_member")
                statement = statement.join(
                    member,
                    and_(
                        member.c.owner == items.c.owner,
                        member.c.sequence == items.c.sequence,
                        member.c.kind == set_kind,
                        member.c.name == name,
                    ),
                )
        if id_prefix is not None:
            statement = statement.where(self.database.has_id_prefix(id_prefix))
        # A page before a sequence reads backward from it, newest first. ``sequence`` is the column of the item
        # sequence that ``filtered`` reads in order: the use's for a scenario, else the item's.
        # A read of an ID prefix alone, such as the calls of one rollout, sorts the rows of the prefix's index range:
        # ordered by ``sequence`` itself, PostgreSQL can walk the primary key for a prefix whose row count it
        # overestimates, and read every row of the table.
        prefix_only = id_prefix is not None and all(
            value is None for value in (kind, scenario, origin, request_type, group, benchmark, trajectory_set)
        )
        ordered = sequence + 0 if prefix_only else sequence
        order = ordered if before is None else ordered.desc()
        if before is not None:
            statement = statement.where(sequence < before)
        with self.database.transaction(read_only=True, segment_access="read" if content else None) as connection:
            found = connection.execute(statement.order_by(order).limit(limit)).mappings().all()
            return self.database.stored_items(connection, owner, found, content=content)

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
        source, _, conditions = self.filtered(owner, kind, scenario, origin, request_type, after)
        statement = select(func.count()).select_from(source).where(*conditions)
        with self.database.transaction(read_only=True) as connection:
            return int(connection.execute(statement).scalar_one())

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
        source, sequence, conditions = self.filtered(owner, kind, scenario, origin, request_type, 0)
        # The largest sequence as the first row in descending order: the database reads an index backwards from the
        # newest row and stops at the first row that the conditions keep. A max() over a join reads every row.
        statement = select(sequence).select_from(source).where(*conditions).order_by(sequence.desc()).limit(1)
        with self.database.transaction(read_only=True) as connection:
            return int(connection.execute(statement).scalar() or 0)

    def filtered(
        self,
        owner: str,
        kind: ItemKind | None,
        scenario: str | None,
        origin: str | None,
        request_type: str | None,
        after: int,
    ) -> tuple[FromClause, Column[int], list[ColumnElement[bool]]]:
        """The rows that the filters of ``query`` give: a FROM clause, its column of the item sequence, and the
        conditions on its rows. The ID of a record item starts with the scenario that made it (``record_item``).

        Without a scenario, the FROM clause is ``data_item``. With a scenario, it is ``data_item`` joined with the
        first use of each item by the scenario on ``item_sequence``. The conditions on the sequence and the ID are
        on the use, and the ID condition has a form that no index serves (``use_has_id_prefix``). So the database
        reads the uses of the scenario in item order from the index ``data_item_use_by_item``, also in a prepared
        statement, and stops at the limit of a page. It never reads the items of the owner that the scenario does not use, such as
        the evaluation calls. Each item gives one row: an item that the scenario uses through several sets or
        splits gives the row of its first use.
        """
        items, uses = self.database.items_table, self.database.uses_table
        conditions = [items.c.owner == owner]
        if kind is not None:
            conditions.append(items.c.kind == kind)
        if request_type is not None:
            conditions.append(items.c.request_type == request_type)
        if scenario is None:
            source: FromClause = items
            sequence = items.c.sequence
            if origin is not None:
                conditions.append(self.database.has_id_prefix(f"{origin}/"))
        else:
            source = uses.join(items, items.c.sequence == uses.c.item_sequence)
            sequence = uses.c.item_sequence
            earlier = uses.alias("earlier_use")
            first_use = ~exists().where(
                earlier.c.owner == uses.c.owner,
                earlier.c.scenario == uses.c.scenario,
                earlier.c.item_sequence == uses.c.item_sequence,
                earlier.c.sequence < uses.c.sequence,
            )
            conditions += [uses.c.owner == owner, uses.c.scenario == scenario, first_use]
            if origin is not None:
                conditions.append(self.database.use_has_id_prefix(f"{origin}/"))
        conditions.append(sequence > after)
        return source, sequence, conditions

    def used_by(self, owner: str, items: Table, scenario: str | None) -> tuple[ColumnElement[bool], ...]:
        """The condition that ``scenario`` uses the item of the row of ``items``, or none without a scenario."""
        if scenario is None:
            return ()
        uses = self.database.uses_table
        return (exists().where(uses.c.owner == owner, uses.c.item_id == items.c.item_id, uses.c.scenario == scenario),)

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
        items, uses = self.database.items_table, self.database.uses_table
        # The join reads each item by ``item_sequence``, the primary key of ``data_item``, as ``filtered`` does.
        # A join on (``owner``, ``item_id``) made the database read every use of the scenario, of any kind, and
        # discard the uses of the other kinds after the join.
        statement = (
            select(
                items,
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
        if excluding_origin is not None:
            statement = statement.where(~uses.c.item_id.startswith(f"{excluding_origin}/", autoescape=True))
        with self.database.transaction(read_only=True, segment_access="read" if content else None) as connection:
            found = connection.execute(statement).mappings().all()
            stored = self.database.stored_items(connection, owner, found, content=content)
        return tuple(
            ItemUse(int(row["use_sequence"]), item, row["use_split"], row["use_held_set"] or None)
            for row, item in zip(found, stored, strict=True)
        )

    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]:
        check_owner(owner)
        items = self.database.items_table
        with self.database.transaction(read_only=True) as connection:
            linked: dict[int, str] = {}
            for batch in batches(dict.fromkeys(item_ids)):
                for item_id, row in self.database.rows(connection, owner, batch).items():
                    if row["kind"] == "record" and row["message_field"] is not None:
                        linked[int(row["sequence"])] = item_id
            nodes = {
                int(row["node_sequence"]): row
                for row in self.database.trajectory_nodes(owner).paths(
                    connection, linked, "agent_record_id", "entry_count"
                )
            }
            # A node stays while a child needs it, after its item is deleted; the link skips such ancestors.
            stored = set(linked)
            for ancestors in batches(sorted(set(nodes) - stored)):
                stored.update(
                    int(sequence)
                    for sequence in connection.scalars(
                        select(items.c.sequence).where(items.c.owner == owner, items.c.sequence.in_(ancestors))
                    )
                )
        links: dict[str, RecordLink] = {}
        for sequence, item_id in linked.items():
            parent = nodes[sequence]["parent_sequence"]
            while parent is not None and int(parent) not in stored:
                parent = nodes[int(parent)]["parent_sequence"]
            parent_id = None if parent is None else nodes[int(parent)]["agent_record_id"]
            links[item_id] = RecordLink(parent_id, int(nodes[sequence]["entry_count"]))
        return links

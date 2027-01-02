"""The reads of the items of the SQL data store: by ID, by query, and by group."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import FromClause, Select, Table, and_, cast, exists, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.elements import ColumnElement

from reef.core.trajectory.index import RecordLink
from reef.core.work.data import MAX_QUERY_LIMIT, ItemKind, check_owner
from reef.storage.data.items import ItemGroup, StoredItem
from reef.storage.data.queries import ItemFilter, check_groups, check_max_bytes, check_page
from reef.storage.sql.data.database import SQLDataDatabase, row_line, stored_items
from reef.storage.sql.setup import sqlite_filter
from reef.storage.sql.tables import batches

#: The most rows that a page with ``max_bytes`` reads from PostgreSQL at a time, so at most this many too many.
BYTE_PAGE_ROWS = 16


def rows_within(connection: Connection, page: Select[Any], max_bytes: int) -> list[RowMapping]:
    """The first rows of ``page``, which selects whole ``data_item`` rows: the first one, and then each next one while
    the content of all of them has at most ``max_bytes`` UTF-8 bytes.

    The size comes from the row that holds the content or names its segment line, so it is the size of what the page
    returns. The rows come from the database a few at a time, and no segment is read, so a small ``max_bytes`` does
    not load the content of a whole ``limit``."""
    rows: list[RowMapping] = []
    left = max_bytes
    options = {"stream_results": True, "max_row_buffer": BYTE_PAGE_ROWS}
    with connection.execute(page, execution_options=options) as result:
        for row in result.mappings():
            line = row_line(row)
            size = len((row["content_json"] or "").encode("utf-8")) if line is None else line.length
            if rows and size > left:
                break
            left -= size
            rows.append(row)
    return rows


class ItemReads:
    """The reads of the items of a data store.

    Values: ``database`` is the data store's database. Each read runs in one read-only transaction of it, and reads
    the content of the items, from their rows or segment lines, only when it is asked for.

    Purpose: ``SQLDataStore`` delegates the item reads of ``DataStore`` to it: ``read``, ``read_many``, ``query``,
    ``count``, ``last_sequence``, ``groups`` and ``record_links``.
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

    def read_many(self, owner: str, item_ids: Sequence[str], *, content: bool = True) -> tuple[StoredItem, ...]:
        check_owner(owner)
        # A stored item ID has no NUL, so an ID with one names no item and must not reach the database.
        unique_ids = [item_id for item_id in dict.fromkeys(item_ids) if "\0" not in item_id]
        if not unique_ids:
            return ()

        def requested_rows(connection: Connection) -> list[RowMapping]:
            # One query for the rows, and one segment read for the content of all of them.
            rows = self.database.rows(connection, owner, unique_ids, content=content)
            return [rows[item_id] for item_id in unique_ids if item_id in rows]

        return stored_items(*self.database.read_rows(owner, requested_rows, content=content))

    def query(
        self,
        owner: str,
        item_filter: ItemFilter,
        *,
        after: int = 0,
        limit: int = MAX_QUERY_LIMIT,
        content: bool = True,
        before: int | None = None,
        rollout: tuple[int, int] | None = None,
        max_bytes: int | None = None,
    ) -> tuple[StoredItem, ...]:
        check_page(owner, after, limit, before)
        check_max_bytes(item_filter, content, max_bytes)
        items = self.database.items_table
        # Without content, read only the columns of the metadata: content_json can be large.
        columns = (
            (items,)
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
        source, sequence, conditions = self.filtered(owner, item_filter, after)
        if rollout is not None:
            # Match the nested location in the evaluation's indexed range. Keep the
            # final type and shape checks in the reader, including for old metadata.
            task_index, repeat = rollout
            metadata = items.c.metadata_json
            if self.database.sqlite:
                # An outsize JSON integer can exceed SQLite's signed parameter range.
                for field, number in (("task_index", task_index), ("repeat", repeat)):
                    if 0 <= number < 2**63:
                        conditions.append(func.json_extract(metadata, f"$.evaluation.{field}") == number)
            else:
                location = {"task_index": task_index, "repeat": repeat}
                conditions.append(cast(metadata, JSONB).contains({"evaluation": location}))
        statement = select(*columns).select_from(source).where(*conditions)
        # A page before a sequence reads backward from it, newest first. ``sequence`` is the column of the item
        # sequence that ``filtered`` reads in order: the use's for a scenario, else the item's.
        # A read of an ID prefix alone, such as the calls of one rollout, sorts the rows of the prefix's index range:
        # ordered by ``sequence`` itself, PostgreSQL can walk the primary key for a prefix whose row count it
        # overestimates, and read every row of the table.
        prefix_only = item_filter.id_prefix is not None and item_filter == ItemFilter(id_prefix=item_filter.id_prefix)
        ordered = sequence + 0 if prefix_only else sequence
        order = ordered if before is None else ordered.desc()
        if before is not None:
            statement = statement.where(sequence < before)
        page = statement.order_by(order).limit(limit)
        if not content:
            with self.database.transaction(single_read=True) as connection:
                rows = connection.execute(page).mappings().all()
            return stored_items(rows)

        def page_rows(connection: Connection) -> Sequence[RowMapping]:
            if max_bytes is None:
                return connection.execute(page).mappings().all()
            return rows_within(connection, page, max_bytes)

        return stored_items(*self.database.read_rows(owner, page_rows, content=True))

    def count(self, owner: str, item_filter: ItemFilter, *, after: int = 0) -> int:
        check_page(owner, after, MAX_QUERY_LIMIT)
        source, _, conditions = self.filtered(owner, item_filter, after)
        statement = select(func.count()).select_from(source).where(*conditions)
        with self.database.transaction(single_read=True) as connection:
            return int(connection.execute(statement).scalar_one())

    def last_sequence(self, owner: str, item_filter: ItemFilter) -> int:
        check_owner(owner)
        source, sequence, conditions = self.filtered(owner, item_filter, 0)
        # The largest sequence as the first row in descending order: the database reads an index backwards from the
        # newest row and stops at the first row that the conditions keep. A max() over a join reads every row.
        statement = select(sequence).select_from(source).where(*conditions).order_by(sequence.desc()).limit(1)
        with self.database.transaction(single_read=True) as connection:
            return int(connection.execute(statement).scalar() or 0)

    def filtered(
        self, owner: str, item_filter: ItemFilter, after: int
    ) -> tuple[FromClause, ColumnElement[int], list[ColumnElement[bool]]]:
        """The rows of the items of ``owner`` in ``item_filter`` with a sequence above ``after``: a FROM clause, its
        column of the item sequence, and the conditions on its rows. ``query``, ``count`` and ``last_sequence`` read
        these rows, so they keep the same items. The ID of a record item starts with the scenario that made it
        (``record_item``).

        Without a scenario, the FROM clause is ``data_item``. With a scenario, it is ``data_item`` joined with the
        first use of each item by the scenario on ``item_sequence``, or with a split, the first use in that split.
        The conditions on the sequence and the origin are on the use, and the origin condition has a form that no
        index serves (``use_has_id_prefix``). So the database reads the uses of the scenario in item order from the
        index ``data_item_use_by_item``, also in a prepared statement, and stops at the limit of a page. It never
        reads the items of the owner that the scenario does not use, such as the evaluation calls. Each item gives
        one row: an item that the scenario uses through several sets or splits gives the row of its first use.

        A benchmark or a trajectory set joins the item's row of ``data_item_set``, which has one row for each set of
        an item, so each item still gives one row.
        """
        items, uses = self.database.items_table, self.database.uses_table
        conditions = [items.c.owner == owner]
        if item_filter.kind is not None:
            # With an evaluation ID, its (owner, evaluation, sequence) index wins over the equally long
            # (owner, kind, sequence) index even before SQLite has statistics for this owner's first upload.
            by_evaluation = (
                item_filter.group is not None
                and item_filter.group[0] == "evaluation_id"
                and item_filter.group[1] is not None
            )
            filter_kind = self.database.sqlite and (by_evaluation or item_filter.id_prefix is not None)
            kind = sqlite_filter(items.c.kind) if filter_kind else items.c.kind
            conditions.append(kind == item_filter.kind)
        if item_filter.request_type is not None:
            conditions.append(items.c.request_type == item_filter.request_type)
        if item_filter.scenario is None:
            source: FromClause = items
            sequence: ColumnElement[int] = items.c.sequence
            if item_filter.origin is not None:
                conditions.append(self.database.has_id_prefix(f"{item_filter.origin}/"))
        else:
            source = uses.join(items, items.c.sequence == uses.c.item_sequence)
            sequence = uses.c.item_sequence
            earlier = uses.alias("earlier_use")
            same_split = () if item_filter.split is None else (earlier.c.split == uses.c.split,)
            first_use = ~exists().where(
                earlier.c.owner == uses.c.owner,
                earlier.c.scenario == uses.c.scenario,
                earlier.c.item_sequence == uses.c.item_sequence,
                earlier.c.sequence < uses.c.sequence,
                *same_split,
            )
            conditions += [uses.c.owner == owner, uses.c.scenario == item_filter.scenario, first_use]
            if item_filter.split is not None:
                conditions.append(uses.c.split == item_filter.split)
            if item_filter.origin is not None:
                conditions.append(self.database.use_has_id_prefix(f"{item_filter.origin}/"))
        if item_filter.group is not None:
            key, value = item_filter.group
            group_string = self.database.metadata_string(key)
            conditions.append(group_string.is_(None) if value is None else group_string == value)
            if key == "evaluation_id" and value is not None:
                # The same condition in the form of the index data_item_by_evaluation_sequence, which finds the rows.
                conditions.append(self.database.evaluation_id() == value)
        for set_kind, name in (("benchmark", item_filter.benchmark), ("trajectory_set", item_filter.trajectory_set)):
            if name is not None:
                member = self.database.item_sets_table.alias(f"{set_kind}_member")
                if self.database.sqlite and item_filter.scenario is None:
                    # Walk the named set's primary key in page order, then look up the items by sequence.
                    sequence = member.c.sequence
                source = source.join(
                    member,
                    and_(
                        member.c.owner == items.c.owner,
                        member.c.sequence == items.c.sequence,
                        member.c.kind == set_kind,
                        member.c.name == name,
                    ),
                )
        if item_filter.id_prefix is not None:
            conditions.append(self.database.has_id_prefix(item_filter.id_prefix))
        conditions.append(sequence > after)
        return source, sequence, conditions

    def used_by(self, owner: str, items: Table, scenario: str | None) -> tuple[ColumnElement[bool], ...]:
        """The condition that ``scenario`` uses the item of the row of ``items``, or none without a scenario."""
        if scenario is None:
            return ()
        uses = self.database.uses_table
        return (exists().where(uses.c.owner == owner, uses.c.item_id == items.c.item_id, uses.c.scenario == scenario),)

    def record_links(self, owner: str, item_ids: Sequence[str]) -> dict[str, RecordLink]:
        check_owner(owner)
        items = self.database.items_table
        with self.database.transaction(read_only=True) as connection:
            linked: dict[int, str] = {}
            for batch in batches(dict.fromkeys(item_ids)):
                rows = connection.execute(
                    select(items.c.sequence, items.c.item_id, items.c.kind, items.c.message_field).where(
                        items.c.owner == owner, items.c.item_id.in_(batch)
                    )
                ).mappings()
                for row in rows:
                    if row["kind"] == "record" and row["message_field"] is not None:
                        linked[int(row["sequence"])] = str(row["item_id"])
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
                        select(items.c.sequence).where(
                            self.database.owner_by_sequence(owner), items.c.sequence.in_(ancestors)
                        )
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

    def record_trajectories(self, owner: str, item_ids: Sequence[str]) -> dict[str, tuple[tuple[str, int], ...]]:
        """Resolve oldest-first trajectory chains for all stored items in ``item_ids`` in one read-only snapshot."""
        check_owner(owner)
        unique_ids = list(dict.fromkeys(item_ids))
        if not unique_ids:
            return {}
        items = self.database.items_table
        present: list[str] = []
        linked: dict[int, str] = {}
        linked_by_item: dict[str, int] = {}
        with self.database.transaction(read_only=True) as connection:
            for batch in batches(unique_ids):
                rows = connection.execute(
                    select(items.c.sequence, items.c.item_id, items.c.kind, items.c.message_field).where(
                        items.c.owner == owner, items.c.item_id.in_(batch)
                    )
                ).mappings()
                for row in rows:
                    item_id = str(row["item_id"])
                    present.append(item_id)
                    if row["kind"] == "record" and row["message_field"] is not None:
                        sequence = int(row["sequence"])
                        linked[sequence] = item_id
                        linked_by_item[item_id] = sequence
            nodes: dict[int, RowMapping] = {}
            if linked:
                trajectory_nodes = self.database.trajectory_nodes(owner)
                # The path query also tells which nodes have a stored item, so the number of queries does not grow
                # with the length of a trajectory.
                is_stored = exists().where(
                    items.c.owner == owner, items.c.sequence == trajectory_nodes.nodes.table.c.node_sequence
                )
                nodes = {
                    int(row["node_sequence"]): row
                    for row in trajectory_nodes.paths(
                        connection, linked, "agent_record_id", "entry_count", is_stored.label("is_stored")
                    )
                }
        chains: dict[str, tuple[tuple[str, int], ...]] = {}
        for item_id in present:
            start = linked_by_item.get(item_id)
            if start is None:
                chains[item_id] = ()
                continue
            path: list[tuple[str, int]] = []
            current: int | None = start
            while current is not None:
                node = nodes[current]
                if node["is_stored"]:
                    path.append((str(node["agent_record_id"]), int(node["entry_count"])))
                parent = node["parent_sequence"]
                current = None if parent is None else int(parent)
            chains[item_id] = tuple(reversed(path))
        return chains

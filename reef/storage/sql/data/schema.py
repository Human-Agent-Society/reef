"""Ordered upgrades of the SQL data store and the schema entry points used by the store.

``tables`` defines the current tables and the query expressions matching their indexes. Keep each step here
in the position of the version it upgrades. Opening a new store creates the current tables directly.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    Index,
    MetaData,
    String,
    Table,
    Text,
    and_,
    bindparam,
    delete,
    exists,
    func,
    insert,
    inspect,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy.engine import Connection

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.base import canonical_json
from reef.storage.data.item_kinds import json_digest
from reef.storage.data.sets import MAX_SET_ATTRIBUTES_BYTES, SET_KEYS
from reef.storage.sql.data.tables import (
    USES_TABLE,
    item_is_inference,
    node_of_scenario_call,
)
from reef.storage.sql.data.token_id_step import SeparateTokenIds
from reef.storage.sql.data.trajectory_nodes import trajectory_node_table
from reef.storage.sql.schema_upgrades import SchemaStep

logger = logging.getLogger(__name__)

#: The table of the version of the data tables (``reef.storage.sql.schema_upgrades``).
VERSION_TABLE = "data_schema_version"


class UsesWithHeldSets(SchemaStep):
    """Version 1 to 2 of the data tables (RFC #1420): the uses of items by scenarios move from
    ``data_item_scenario`` to ``data_item_use``, which also has the held set of a use.

    Version 1 had one use for each item and scenario, of the item's own ``scenarios`` metadata, so each copied use
    has no held set. The sequences are new, and their order is the earlier one, so a trainer reads its samples in
    the same order. Each copied use has the sequence of its item (``UseItemSequences``); a use of no item gives no
    row, as no query found its item.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        tables = MetaData(schema=schema)
        earlier = Table(
            "data_item_scenario",
            tables,
            Column("sequence", BigInteger),
            Column("owner", Text),
            Column("item_id", Text),
            Column("scenario", Text),
            Column("split", String(8)),
        )
        uses = Table(
            USES_TABLE,
            tables,
            Column("owner", Text),
            Column("item_id", Text),
            Column("scenario", Text),
            Column("held_set", Text),
            Column("split", String(8)),
            Column("item_sequence", BigInteger),
        )
        items = Table(
            "data_item", tables, Column("sequence", BigInteger), Column("owner", Text), Column("item_id", Text)
        )
        rows = select(
            earlier.c.owner, earlier.c.item_id, earlier.c.scenario, literal(""), earlier.c.split, items.c.sequence
        ).join(items, (items.c.owner == earlier.c.owner) & (items.c.item_id == earlier.c.item_id))
        connection.execute(
            insert(uses).from_select(
                ["owner", "item_id", "scenario", "held_set", "split", "item_sequence"],
                rows.order_by(earlier.c.sequence),
            )
        )
        earlier.drop(connection)


class ItemIdIndex(SchemaStep):
    """Version 2 to 3 of the data tables: on PostgreSQL, ``data_item`` gets the index ``data_item_by_item_id`` of
    (``owner``, ``item_id`` in the "C" collation), so that a query of an ID prefix reads only the rows of its range
    (``item_id_prefix``). On SQLite nothing changes: the unique index of (``owner``, ``item_id``) is in that order.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        if connection.dialect.name == "sqlite":
            return
        items = Table("data_item", MetaData(schema=schema), Column("owner", Text), Column("item_id", Text))
        Index("data_item_by_item_id", items.c.owner, items.c.item_id.collate("C")).create(connection)


class ItemSets(SchemaStep):
    """Version 3 to 4 of the data tables: a trajectory can be in many trajectory sets, as a task in many benchmarks,
    and ``data_item_set`` holds the sets of each item.

    The ``set_id`` of a trajectory's metadata, when it is a non-empty string, becomes ``trajectory_sets``, a list of
    that one name, and leaves the metadata. A trajectory sample that a scenario's stage made from its records
    (``origin`` with a ``component``) joins the set ``samples:<scenario>``.
    ``data_item_set`` then gets one row for each set of each task and trajectory: the names of its ``benchmarks`` or
    ``trajectory_sets``. The step reads the items a page at a time, and parses only the metadata whose text has one
    of these keys.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        tables = MetaData(schema=schema)
        items = Table(
            "data_item",
            tables,
            Column("sequence", BigInteger),
            Column("owner", Text),
            Column("item_id", Text),
            Column("kind", String(16)),
            Column("metadata_json", Text),
        )
        item_sets = Table(
            "data_item_set",
            tables,
            Column("owner", Text),
            Column("kind", String(16)),
            Column("name", Text),
            Column("sequence", BigInteger),
            Column("item_id", Text),
        )
        set_keys = {"task": ("benchmark", "benchmarks"), "trajectory": ("trajectory_set", "trajectory_sets")}
        keyed = or_(
            *(
                items.c.metadata_json.contains(f'"{key}"')
                for key in ("set_id", "benchmarks", "trajectory_sets", "component")
            )
        )
        after = 0
        while rows := connection.execute(
            select(items.c.sequence, items.c.owner, items.c.item_id, items.c.kind, items.c.metadata_json)
            .where(items.c.sequence > after, items.c.kind.in_(list(set_keys)), keyed)
            .order_by(items.c.sequence)
            .limit(MAX_QUERY_LIMIT)
        ).all():
            rewritten: list[dict[str, Any]] = []
            members: list[dict[str, Any]] = []
            for row in rows:
                metadata = json.loads(row.metadata_json)
                joined: list[str] = []
                if row.kind == "trajectory":
                    name, origin = metadata.get("set_id"), metadata.get("origin")
                    if isinstance(name, str) and name:
                        metadata.pop("set_id")
                        joined.append(name)
                    if isinstance(origin, dict) and "component" in origin:
                        joined.append(f"samples:{origin['scenario']}")
                if joined:
                    metadata["trajectory_sets"] = joined
                    rewritten.append({"row_sequence": row.sequence, "metadata_json": canonical_json(metadata)})
                set_kind, key = set_keys[row.kind]
                names = metadata.get(key)
                members.extend(
                    {
                        "owner": row.owner,
                        "kind": set_kind,
                        "name": name,
                        "sequence": row.sequence,
                        "item_id": row.item_id,
                    }
                    for name in dict.fromkeys(names if isinstance(names, list) else [])
                    if isinstance(name, str) and name
                )
            if rewritten:
                connection.execute(
                    update(items)
                    .where(items.c.sequence == bindparam("row_sequence"))
                    .values(metadata_json=bindparam("metadata_json")),
                    rewritten,
                )
            if members:
                connection.execute(insert(item_sets), members)
            after = rows[-1].sequence


class UseItemSequences(SchemaStep):
    """Version 4 to 5 of the data tables: each row of ``data_item_use`` gets ``item_sequence``, the sequence of its
    item, and the index ``data_item_use_by_item`` of (``owner``, ``scenario``, ``item_sequence``). A query of the
    items that a scenario uses then reads them in item order from that index (``ItemReads.filtered``), and no
    longer reads every item of the owner that the other filters give.

    The step deletes the uses of no item first: no query found their items. A table that this upgrade made at the
    current layout, from version 1, has the column and the index already, and the step changes nothing in it.
    SQLite adds a ``NOT NULL`` column only with a default, so there the column has the default 0, which no write
    uses.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        if any(column["name"] == "item_sequence" for column in inspect(connection).get_columns(USES_TABLE, schema)):
            return
        tables = MetaData(schema=schema)
        uses = Table(
            USES_TABLE,
            tables,
            Column("owner", Text),
            Column("item_id", Text),
            Column("scenario", Text),
            Column("item_sequence", BigInteger),
        )
        items = Table(
            "data_item", tables, Column("sequence", BigInteger), Column("owner", Text), Column("item_id", Text)
        )
        item_of_use = (items.c.owner == uses.c.owner) & (items.c.item_id == uses.c.item_id)
        connection.execute(delete(uses).where(~exists().where(item_of_use)))
        name = connection.dialect.identifier_preparer.format_table(uses)
        sqlite = connection.dialect.name == "sqlite"
        connection.exec_driver_sql(
            f"ALTER TABLE {name} ADD COLUMN item_sequence BIGINT" + (" NOT NULL DEFAULT 0" if sqlite else "")
        )
        connection.execute(
            update(uses).values(item_sequence=select(items.c.sequence).where(item_of_use).scalar_subquery())
        )
        if not sqlite:
            connection.exec_driver_sql(f"ALTER TABLE {name} ALTER COLUMN item_sequence SET NOT NULL")
        Index("data_item_use_by_item", uses.c.owner, uses.c.scenario, uses.c.item_sequence).create(connection)


class RetentionIndexes(SchemaStep):
    """Version 5 to 6 of the data tables: the partial indexes ``data_item_of_inference`` of the record items of the
    source inference (``item_is_inference``) and ``data_record_node_scenario_bytes`` of the nodes of the scenarios'
    own calls (``node_of_scenario_call``). Record retention counts and reads these rows from them. ``data_item``
    is in every version. A database of version 1 can lack ``data_record_node``: this upgrade then made it at the
    current layout, with its index, and the step leaves that index.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        sqlite = connection.dialect.name == "sqlite"
        tables = MetaData(schema=schema)
        items = Table(
            "data_item",
            tables,
            Column("sequence", BigInteger),
            Column("kind", String(16)),
            Column("metadata_json", Text),
        )
        nodes = Table("data_record_node", tables, Column("scenario", Text), Column("body_bytes", BigInteger))
        inference = item_is_inference(items, sqlite=sqlite)
        own_calls = node_of_scenario_call(nodes)
        Index("data_item_of_inference", items.c.sequence, sqlite_where=inference, postgresql_where=inference).create(
            connection
        )
        Index(
            "data_record_node_scenario_bytes", nodes.c.body_bytes, sqlite_where=own_calls, postgresql_where=own_calls
        ).create(connection, checkfirst=True)


class DeletedItems(SchemaStep):
    """Version 6 to 7 of the data tables: a delete keeps the item in ``data_deleted_item``, which ``upgrade_schema``
    makes, empty. The step moves no row. The version changes all the same, so that an earlier Reef refuses the
    tables: it would delete the segments that only deleted items use."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        return None


class TaskDigestMoves(SchemaStep):
    """Version 7 to 8 of the data tables: the step makes the partial index ``data_item_task_by_sequence`` of the task
    items. A Reef of RFC #1918 also made ``data_task_digest_move`` and ``data_task_digest_cursor``, and moved each task
    item to the current digest of its files with them. The move ended; ``DropTaskDigestMoves`` drops the index and the
    tables. An earlier Reef refuses the tables: it would give a moved task item's files under the older digest again,
    and the data store would refuse its retried create."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        items = Table("data_item", MetaData(schema=schema), Column("sequence", BigInteger), Column("kind", String(16)))
        is_task = items.c.kind == "task"
        Index("data_item_task_by_sequence", items.c.sequence, sqlite_where=is_task, postgresql_where=is_task).create(
            connection, checkfirst=True
        )


class DropTaskDigestMoves(SchemaStep):
    """Version 8 to 9 of the data tables: the step drops ``data_task_digest_move``, ``data_task_digest_cursor`` and
    the index ``data_item_task_by_sequence``, each when it exists. The move of the task items to the current digest of
    their files (RFC #1918) ended, and no Reef since that step reads them. A database that a Reef after the move made
    at version 8 has the index and no tables. The version changes, so that a Reef of the move refuses the tables: its
    ``maintain`` would read the dropped tables."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        tables = MetaData(schema=schema)
        items = Table("data_item", tables, Column("sequence", BigInteger))
        Index("data_item_task_by_sequence", items.c.sequence).drop(connection, checkfirst=True)
        for name in ("data_task_digest_move", "data_task_digest_cursor"):
            Table(name, tables).drop(connection, checkfirst=True)


class CurrentNames(SchemaStep):
    """Version 9 to 10 of the data tables (RFC #2667): the rows get the current names of two older forms, so that no
    read translates them.

    * An artifact item, in ``data_item`` or ``data_deleted_item``, whose content has the kind ``harness_plugin`` gets
      the kind ``harness``. Its ``digest`` becomes the ``json_digest`` of the new content, as a create of that
      content gives it. An artifact's content is always in ``content_json``, never in a segment.
    * The trajectory set ``samples:<scenario>`` of an owner, which has items in ``data_item_set`` or deleted
      trajectories in ``data_deleted_item`` that a restore puts in it, and is the set of the samples that the
      stages of the scenario made before RFC #2047, gets that name as its source key. When the owner has a stored set of this source key, nothing changes. Else a stored set of this
      name without a source key gets the key. Else a new stored set of this name and key gets the attributes
      ``{source: {kind: "record_samples", scenario}}``, unless these attributes are longer than
      ``MAX_SET_ATTRIBUTES_BYTES``: then no stored set is made. A stored set of this name with another source key
      stays as it is.

    The step logs the number of artifact items and stored sets that it changed. The version changes, so that an
    earlier Reef refuses the tables: it would write ``harness_plugin`` again.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        tables = MetaData(schema=schema)
        artifact_count = 0
        for name in ("data_item", "data_deleted_item"):
            items = Table(
                name,
                tables,
                Column("owner", Text),
                Column("item_id", Text),
                Column("kind", String(16)),
                Column("digest", String(64)),
                Column("content_json", Text),
            )
            after: tuple[str, str] | None = None
            while True:
                statement = select(items.c.owner, items.c.item_id, items.c.content_json).where(
                    items.c.kind == "artifact", items.c.content_json.contains('"harness_plugin"', autoescape=True)
                )
                if after is not None:
                    after_owner, after_item_id = after
                    statement = statement.where(
                        or_(
                            items.c.owner > after_owner,
                            and_(items.c.owner == after_owner, items.c.item_id > after_item_id),
                        )
                    )
                rows = connection.execute(
                    statement.order_by(items.c.owner, items.c.item_id).limit(MAX_QUERY_LIMIT)
                ).all()
                if not rows:
                    break
                moved: list[dict[str, Any]] = []
                for row in rows:
                    content = json.loads(row.content_json)
                    if content.get("kind") != "harness_plugin":
                        continue
                    content["kind"] = "harness"
                    moved.append(
                        {
                            "row_owner": row.owner,
                            "row_item_id": row.item_id,
                            "content_json": canonical_json(content),
                            "digest": json_digest(content),
                        }
                    )
                if moved:
                    connection.execute(
                        update(items)
                        .where(items.c.owner == bindparam("row_owner"), items.c.item_id == bindparam("row_item_id"))
                        .values(content_json=bindparam("content_json"), digest=bindparam("digest")),
                        moved,
                    )
                    artifact_count += len(moved)
                after = (rows[-1].owner, rows[-1].item_id)
        item_sets = Table(
            "data_item_set", tables, Column("owner", Text), Column("kind", String(16)), Column("name", Text)
        )
        stored_sets = Table(
            "data_set",
            tables,
            Column("owner", Text),
            Column("kind", String(16)),
            Column("name", Text),
            Column("source_key", Text),
            Column("attributes_json", Text),
            Column("created_at", Float),
        )
        prefix = "samples:"
        keys = set(
            connection.execute(
                select(item_sets.c.owner, item_sets.c.name)
                .where(
                    item_sets.c.kind == "trajectory_set",
                    func.substr(item_sets.c.name, 1, len(prefix)) == prefix,
                )
                .distinct()
            ).tuples()
        )
        # A deleted trajectory keeps its sets in its metadata, and a restore puts it in them again.
        deleted_items = Table(
            "data_deleted_item",
            MetaData(schema=schema),
            Column("owner", Text),
            Column("kind", String(16)),
            Column("metadata_json", Text),
        )
        for deleted in connection.execute(
            select(deleted_items.c.owner, deleted_items.c.metadata_json).where(
                deleted_items.c.kind == "trajectory",
                deleted_items.c.metadata_json.contains(f'"{prefix}', autoescape=True),
            )
        ):
            keys.update(
                (deleted.owner, name)
                for name in json.loads(deleted.metadata_json).get(SET_KEYS["trajectory_set"], ())
                if name.startswith(prefix)
            )
        set_count = 0
        for owner, key in sorted(keys):
            owned = (stored_sets.c.owner == owner, stored_sets.c.kind == "trajectory_set")
            if connection.execute(select(stored_sets.c.name).where(*owned, stored_sets.c.source_key == key)).first():
                continue
            named = connection.execute(
                select(stored_sets.c.source_key).where(*owned, stored_sets.c.name == key)
            ).first()
            if named is not None and named.source_key is not None:
                logger.warning(
                    "the data store upgrade left stored set %r of %r with its existing source key %r; "
                    "future recorded samples will use a separate set for %r",
                    key,
                    owner,
                    named.source_key,
                    key,
                )
                continue
            attributes = {"source": {"kind": "record_samples", "scenario": key[len(prefix) :]}}
            if named is None and len(canonical_json(attributes).encode("utf-8")) > MAX_SET_ATTRIBUTES_BYTES:
                # No stored set can have these attributes.
                continue
            if named is None:
                connection.execute(
                    insert(stored_sets).values(
                        owner=owner,
                        kind="trajectory_set",
                        name=key,
                        source_key=key,
                        attributes_json=canonical_json(attributes),
                        created_at=time.time(),
                    )
                )
            else:
                connection.execute(update(stored_sets).where(*owned, stored_sets.c.name == key).values(source_key=key))
            set_count += 1
        logger.info(
            "the data store upgrade gave %d artifact items the kind harness and %d stored sets their source key",
            artifact_count,
            set_count,
        )


class CollectionHolds(SchemaStep):
    """Version 10 to 11 of the data tables: a row of ``data_scenario_hold`` can have the kind ``collection`` (RFC
    #2658). The step moves no row: each earlier hold stays a hold of its benchmark or trajectory set. The version
    changes all the same, so that an earlier Reef refuses the tables: it would refuse a collection hold when it lists
    the holds of its scenario, and its writes of items and collections would not follow the hold."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        return None


class StoredSetRevisions(SchemaStep):
    """Version 11 to 12 of the data tables (RFC #2676): ``data_set`` gets ``revision`` and ``instance_id``.

    ``revision`` is a positive integer that starts at 1 and increases by 1 on each accepted update. ``instance_id``
    identifies one row incarnation so a recreated set with the same name never matches a prior validator.

    The step idempotently adds ``revision INTEGER NOT NULL DEFAULT 1`` and ``instance_id TEXT NOT NULL DEFAULT '1'``
    when either column is absent. It then assigns each row whose ``instance_id`` is ``'1'`` or empty a distinct UUID
    hex string. Existing rows created by newer code already carry UUID hex IDs and stay unchanged. The version
    changes so that an earlier Reef refuses the tables."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        columns = {column["name"] for column in inspect(connection).get_columns("data_set", schema)}
        stored_sets = Table(
            "data_set",
            MetaData(schema=schema),
            Column("owner", Text),
            Column("kind", String(16)),
            Column("name", Text),
            Column("instance_id", String),
        )
        name = connection.dialect.identifier_preparer.format_table(stored_sets)
        if "revision" not in columns:
            connection.exec_driver_sql(f"ALTER TABLE {name} ADD COLUMN revision INTEGER NOT NULL DEFAULT 1")
        if "instance_id" not in columns:
            connection.exec_driver_sql(f"ALTER TABLE {name} ADD COLUMN instance_id TEXT NOT NULL DEFAULT '1'")
        rows = connection.execute(
            select(stored_sets.c.owner, stored_sets.c.kind, stored_sets.c.name).where(
                or_(stored_sets.c.instance_id == "1", stored_sets.c.instance_id == "")
            )
        ).all()
        for row in rows:
            connection.execute(
                update(stored_sets)
                .where(
                    stored_sets.c.owner == row.owner,
                    stored_sets.c.kind == row.kind,
                    stored_sets.c.name == row.name,
                )
                .values(instance_id=uuid.uuid4().hex)
            )


class DataPreconditions(SchemaStep):
    """Version 12 to 13 of the data tables (RFC #3475): ``data_scenario_hold`` gets ``generation`` and ``data_item``
    and ``data_deleted_item`` get ``metadata_revision``.

    Each direct hold row gets a distinct UUID hex ``generation`` so conditional ``DELETE`` with ``If-Match`` rejects
    stale or recreated holds. Each item row gets a positive integer ``metadata_revision`` starting at 1 and
    incrementing by 1 on each metadata update.

    The step idempotently adds missing columns and assigns every hold whose ``generation`` is empty a distinct UUID
    hex string. The version changes so an earlier Reef refuses the tables."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        inspector = inspect(connection)
        preparer = connection.dialect.identifier_preparer
        hold_columns = {column["name"] for column in inspector.get_columns("data_scenario_hold", schema)}
        holds = Table(
            "data_scenario_hold",
            MetaData(schema=schema),
            Column("owner", Text),
            Column("scenario", Text),
            Column("kind", String(16)),
            Column("name", Text),
            Column("split", String(8)),
            Column("generation", String),
        )
        if "generation" not in hold_columns:
            connection.exec_driver_sql(
                f"ALTER TABLE {preparer.format_table(holds)} ADD COLUMN generation TEXT NOT NULL DEFAULT ''"
            )
        rows = connection.execute(
            select(holds.c.owner, holds.c.scenario, holds.c.kind, holds.c.name, holds.c.split).where(
                holds.c.generation == ""
            )
        ).all()
        for row in rows:
            connection.execute(
                update(holds)
                .where(
                    holds.c.owner == row.owner,
                    holds.c.scenario == row.scenario,
                    holds.c.kind == row.kind,
                    holds.c.name == row.name,
                    holds.c.split == row.split,
                )
                .values(generation=uuid.uuid4().hex)
            )
        for table_name in ("data_item", "data_deleted_item"):
            columns = {column["name"] for column in inspector.get_columns(table_name, schema)}
            if "metadata_revision" not in columns:
                table = Table(table_name, MetaData(schema=schema))
                connection.exec_driver_sql(
                    f"ALTER TABLE {preparer.format_table(table)} ADD COLUMN metadata_revision INTEGER NOT NULL DEFAULT 1"
                )


class OrderedRequestLookup(SchemaStep):
    """Version 13 to 14. Find either endpoint of a request or reply in index order, regardless of retry count.

    An older installation may already have the current node table if it was missing when an upgrade began.
    Existing records and their parent links are untouched.
    """

    def apply(self, connection: Connection, schema: str | None) -> None:
        nodes = trajectory_node_table(
            MetaData(schema=schema), "data_record_node", Column("owner", Text, primary_key=True), segments=True
        )
        for index in nodes.indexes:
            if index.name in ("data_record_node_by_request_sequence", "data_record_node_by_reply_sequence"):
                index.create(connection, checkfirst=True)
        # The new request index also serves every lookup of the old prefix index.
        Index("data_record_node_by_prefix", nodes.c.owner, nodes.c.scenario, nodes.c.list_sha256).drop(
            connection, checkfirst=True
        )


class EntryMarks(SchemaStep):
    """Version 15 to 16 of the data tables: ``data_record_node`` gets ``inherited_count`` and ``entry_marks``, which
    stay NULL in the stored nodes. The version changes, so that an earlier Reef refuses the tables: it would read all
    entries of a parent for a node that inherits only some of them."""

    def apply(self, connection: Connection, schema: str | None) -> None:
        present = {column["name"] for column in inspect(connection).get_columns("data_record_node", schema)}
        name = connection.dialect.identifier_preparer.format_table(Table("data_record_node", MetaData(schema=schema)))
        for column, kind in (("inherited_count", "BIGINT"), ("entry_marks", "TEXT")):
            if column not in present:
                connection.exec_driver_sql(f"ALTER TABLE {name} ADD COLUMN {column} {kind}")


#: The steps of the data tables, in the order of their versions: step ``n`` upgrades version ``n``.
DATA_SCHEMA_STEPS: tuple[SchemaStep, ...] = (
    UsesWithHeldSets(),
    ItemIdIndex(),
    ItemSets(),
    UseItemSequences(),
    RetentionIndexes(),
    DeletedItems(),
    TaskDigestMoves(),
    DropTaskDigestMoves(),
    CurrentNames(),
    CollectionHolds(),
    StoredSetRevisions(),
    DataPreconditions(),
    OrderedRequestLookup(),
    SeparateTokenIds(),
    EntryMarks(),
)


__all__ = ["DATA_SCHEMA_STEPS"]

"""The tables of the SQL data store (``SQLDataStore``) and the steps that upgrade them.

``data_tables`` defines the tables of the store and their indexes. The column expressions here match these indexes.
The index definitions and the queries of the store use the same ``item_evaluation_id``, ``item_is_inference`` and
``node_of_scenario_call``, so that a query uses its index. ``item_id_prefix`` and ``item_id_in`` give conditions that an
index of the item IDs serves, and ``use_id_prefix`` a condition that no index of the uses serves. ``DATA_SCHEMA_STEPS`` upgrades
the tables of an earlier version (``reef.storage.sql.schema_upgrades``).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Sequence
from typing import Any, NamedTuple

from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    Identity,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    bindparam,
    cast,
    delete,
    exists,
    func,
    insert,
    inspect,
    literal,
    literal_column,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Connection
from sqlalchemy.sql.elements import ColumnElement

from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.base import canonical_json
from reef.storage.data.item_kinds import json_digest
from reef.storage.data.sets import MAX_SET_ATTRIBUTES_BYTES, SET_KEYS
from reef.storage.sql.data.trajectory_nodes import trajectory_node_table
from reef.storage.sql.schema_upgrades import SchemaStep
from reef.storage.sql.setup import prefix_range

logger = logging.getLogger(__name__)

#: The table of the uses of items by scenarios.
USES_TABLE = "data_item_use"
#: The columns of ``data_evaluation_call_total`` that a call adds to, and the field of ``EvaluationCallTotals`` of each.
CALL_TOTAL_COLUMNS = (
    ("call_count", "count"),
    ("failed_count", "failed"),
    ("prompt_tokens", "prompt_tokens"),
    ("completion_tokens", "completion_tokens"),
)
#: The key of a row of ``data_evaluation_call_total``.
CALL_TOTAL_KEY = ("owner", "scenario", "evaluation_id", "task_index", "repeat", "attempt", "caller")
#: The table of the version of the data tables (``reef.storage.sql.schema_upgrades``).
VERSION_TABLE = "data_schema_version"


def item_evaluation_id(items: Table, *, sqlite: bool) -> ColumnElement[Any]:
    """The ``evaluation_id`` of the metadata of an item row, in the form of the index
    ``data_item_by_evaluation_sequence``.

    The JSON path is a literal, not a parameter, so that a query with the same expression can use the index.
    """
    if sqlite:
        return func.json_extract(items.c.metadata_json, literal_column("'$.evaluation_id'"))
    return cast(items.c.metadata_json, JSONB).op("->>")(literal_column("'evaluation_id'"))


def item_id_prefix(items: Table, prefix: str, *, sqlite: bool) -> ColumnElement[bool]:
    """The condition that the ``item_id`` of an item row starts with ``prefix``, in the form of an index: on SQLite
    the unique index of (``owner``, ``item_id``), on PostgreSQL ``data_item_by_item_id``.

    The condition is the range of the IDs that start with ``prefix`` in code point order (``prefix_range``), not
    ``LIKE``: PostgreSQL uses an index for ``LIKE`` only under the "C" collation, and SQLite only when ``LIKE`` is
    case-sensitive. Without an index, a query of one prefix reads every row of the table.
    """
    return prefix_range(items.c.item_id if sqlite else items.c.item_id.collate("C"), prefix)


def item_id_in(items: Table, item_ids: Sequence[str], *, sqlite: bool) -> ColumnElement[bool]:
    """The condition that the ``item_id`` of an item row is one of ``item_ids``, in the form of the index that
    ``item_id_prefix`` uses.

    The IDs of one evaluation or one run share a long prefix. In the collation of the database, PostgreSQL compares
    such IDs several times slower than in code point order, and a read of many IDs spends its time there.
    """
    return (items.c.item_id if sqlite else items.c.item_id.collate("C")).in_(item_ids)


def use_id_prefix(uses: Table, prefix: str, *, sqlite: bool) -> ColumnElement[bool]:
    """The condition that the ``item_id`` of a row of ``data_item_use`` starts with ``prefix``, in a form that no
    index of the table serves.

    A query of the uses of one scenario then reads them from ``data_item_use_by_item`` in item order and checks the
    ID of each (``ItemReads.filtered``). On PostgreSQL the condition is the range of ``prefix_range`` in the "C"
    collation, which no index of the table has. On SQLite that range would use the unique index of the uses, so the
    condition compares the first ``len(prefix)`` characters of the ID with ``prefix`` instead. SQLite counts these
    characters in code points, as Python does, and compares strings by their bytes, so it keeps the same rows.
    """
    if sqlite:
        return func.substr(uses.c.item_id, 1, len(prefix)) == prefix
    return prefix_range(uses.c.item_id.collate("C"), prefix)


def item_is_inference(items: Table, *, sqlite: bool) -> ColumnElement[bool]:
    """The condition that an item row is a record item of the source ``inference``
    (``reef.storage.data.metadata.record_source``), in the form of the predicate of the partial index ``data_item_of_inference``.

    The condition holds only literals, not parameters, so that the database can prove that a query with the same
    condition reads only rows of the index, also in a prepared statement.
    """
    source: ColumnElement[str] = (
        func.json_extract(items.c.metadata_json, literal_column("'$.origin.source'"))
        if sqlite
        else cast(items.c.metadata_json, JSONB).op("#>>", return_type=Text)(literal_column("'{origin,source}'"))
    )
    return and_(
        items.c.kind == literal_column("'record'"),
        func.coalesce(source, literal_column("'inference'")) == literal_column("'inference'"),
    )


def node_of_scenario_call(nodes: Table) -> ColumnElement[bool]:
    """The condition that a row of ``data_record_node`` is the node of a scenario's own call, not of an evaluation
    call, in the form of the predicate of the partial index ``data_record_node_scenario_bytes``.

    The scenario of a node is the link scope of its record (``record_link_scope``): the origin scenario of a
    scenario's own call, and ``<scenario>/<rollout>`` for an evaluation call. A scenario name has no ``/``, so only
    the node of an evaluation call has one. The pattern is a literal for the same reason as in
    ``item_is_inference``.
    """
    return nodes.c.scenario.not_like(literal_column("'%/%'"))


def item_columns() -> list[Column[Any]]:
    """New columns of an item row but ``sequence``, which ``data_item`` and ``data_deleted_item`` both have."""
    return [
        Column("owner", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("kind", String(16), nullable=False),
        Column("digest", String(64), nullable=False),
        Column("metadata_json", Text, nullable=False),
        Column("metadata_revision", Integer, nullable=False, server_default="1"),
        Column("content_json", Text, nullable=True),
        Column("message_field", Text, nullable=True),
        Column("request_type", String(16), nullable=True),
        Column("segment_id", Text, nullable=True),
        Column("segment_offset", BigInteger, nullable=True),
        Column("segment_length", BigInteger, nullable=True),
    ]


class DataTables(NamedTuple):
    """The SQL data tables in the order that the store opens them."""

    items: Table
    uses: Table
    nodes: Table
    segments: Table
    job_directories: Table
    generations: Table
    losses: Table
    collections: Table
    holds: Table
    item_sets: Table
    deleted: Table
    call_totals: Table
    call_total_fill: Table
    stored_sets: Table
    segment_reclaims: Table
    sync_revisions: Table


def data_tables(metadata: MetaData, *, sqlite: bool) -> DataTables:
    """Define ``data_item``, ``data_item_use``, ``data_record_node``, ``data_segment``, ``data_job_directory``,
    ``data_scenario``, ``data_record_loss``, ``data_collection``, ``data_scenario_hold``, ``data_item_set``,
    ``data_deleted_item``, ``data_evaluation_call_total``, ``data_evaluation_call_total_fill``, ``data_set``,
    ``data_segment_reclaim`` and ``data_sync_revision`` in ``metadata``.
    ``data_set`` has one row for each stored set of an owner (``StoredSet``): its kind and name, its
    source key or null, its attributes as JSON, the time of its create, its revision starting at 1, and its
    incarnation ``instance_id``. An owner has at most one set of a kind
    with a given source key.
    ``data_evaluation_call_total`` has one row for each attempt and ``Caller`` of an evaluation rollout with a counted
    call: the key ``CALL_TOTAL_KEY``, where ``scenario`` is the origin of the calls, and the ``EvaluationCallTotals``
    of these calls in ``CALL_TOTAL_COLUMNS``, with ``call_count`` from 1. ``data_evaluation_call_total_fill`` has at
    most one row, ``id`` 1: ``end_sequence``, the largest item sequence when a store first kept the totals, and
    ``through_sequence``, from 0 to ``end_sequence``, up to which ``fill_call_totals`` counted the earlier calls. A
    call is counted when its sequence is at most ``through_sequence`` or above ``end_sequence``. ``data_deleted_item`` has the columns of ``data_item`` and
    ``deleted_at``, one row per deleted item (``DataStore.delete``): the row that the item had, and the time of the
    delete in seconds since the epoch. Its ``sequence`` is the item's, not a new one. ``data_item_set`` has one row
    for each set that an item is in (``held_sets``): the owner, the
    set's kind and name, and the item's sequence and ID. It changes with the item's metadata in one transaction.
    ``data_scenario_hold`` has one row per hold of a set or a collection by a scenario of an owner, with the kind
    (``HOLD_KINDS``) and the name of the set or collection and the hold's split (``ScenarioHolds.hold``); a scenario
    can hold one benchmark or collection in both splits. ``data_collection`` has one row
    per ``TaskCollection`` of an owner, with its JSON. ``data_scenario`` has the current generation of each
    scenario of an owner (``DataStore.scenario_generation``). ``data_record_loss`` has the ``RecordLoss`` of each
    origin scenario of an owner whose record items ``RecordRetention.prune`` deleted. ``data_job_directory`` has the key of each job data directory and the time that a job last used it.

    ``sequence`` orders the items as they arrived. ``data_item_use`` has one row per use of an item by a
    scenario, with its split and its held set: the name of the held benchmark or trajectory set that gives the use,
    or "" for the use of the item's own ``scenarios`` metadata. Its own ``sequence`` orders the uses as they began, and a use whose split
    changes is a new row (``ItemUses.page``). ``item_sequence`` is the ``sequence`` of the used item, so
    that a query of the items that a scenario uses reads them in item order from the index ``data_item_use_by_item``.
    ``content_json`` is the canonical JSON of a trajectory's or a
    record's content, and NULL for a task. ``message_field`` names the message list of a record payload that the
    item's trajectory node keeps (``call_shape``); the content then holds an empty payload. It is NULL for an
    item without one. ``request_type`` is a record's request type, from its content, and NULL for another kind.
    ``metadata_json`` is the item's metadata. ``data_record_node`` is the node table of ``TrajectoryNodes``,
    scoped by ``owner``; a node's sequence is its item's, and its scenario the item's link scope
    (``record_link_scope``).

    The ``SEGMENT_COLUMNS`` of ``data_item`` and ``data_record_node`` are NULL, or the segment line that holds the
    content of the row: then ``content_json`` of the item, or the JSON columns of the node, are NULL.
    ``data_segment`` has one row per segment that the store wrote: its owner, ID, creation time in seconds since the
    epoch and size. Only a segment with this row can get a reference (``check_segments``).
    ``data_segment_reclaim`` has one row per segment whose delete started (``delete_unused_segments``): its owner, ID
    and the time of the start. The delete moves the segment's row from ``data_segment`` to this table in one
    transaction, so a segment is in at most one of the two tables.
    """
    sequence = (
        Column("sequence", Integer, primary_key=True)
        if sqlite
        else Column("sequence", BigInteger, Identity(), primary_key=True)
    )
    items = Table(
        "data_item",
        metadata,
        sequence,
        *item_columns(),
        UniqueConstraint("owner", "item_id"),
        Index("data_item_by_segment", "owner", "segment_id"),
        Index("data_item_by_kind", "owner", "kind", "sequence"),
        # SQLite reuses the largest rowid after a delete without it; other dialects ignore the option.
        sqlite_autoincrement=sqlite,
    )
    uses = Table(
        USES_TABLE,
        metadata,
        (
            Column("sequence", Integer, primary_key=True)
            if sqlite
            else Column("sequence", BigInteger, Identity(), primary_key=True)
        ),
        Column("owner", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("held_set", Text, nullable=False),
        Column("split", String(8), nullable=False),
        Column("item_sequence", BigInteger, nullable=False),
        UniqueConstraint("owner", "item_id", "scenario", "held_set", "split"),
        Index("data_item_use_by_scenario", "owner", "scenario", "sequence"),
        Index("data_item_use_by_item", "owner", "scenario", "item_sequence"),
        sqlite_autoincrement=sqlite,
    )
    holds = Table(
        "data_scenario_hold",
        metadata,
        Column("owner", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("kind", String(16), nullable=False),
        Column("name", Text, nullable=False),
        Column("split", String(8), nullable=False),
        Column("generation", String, nullable=False, server_default=""),
        PrimaryKeyConstraint("owner", "scenario", "kind", "name", "split"),
        Index("data_scenario_hold_by_set", "owner", "kind", "name"),
    )
    nodes = trajectory_node_table(metadata, "data_record_node", Column("owner", Text, primary_key=True), segments=True)
    segments = Table(
        "data_segment",
        metadata,
        Column("owner", Text, nullable=False),
        Column("segment_id", Text, nullable=False),
        Column("created_at", Float, nullable=False),
        Column("byte_count", BigInteger, nullable=False),
        PrimaryKeyConstraint("owner", "segment_id"),
    )
    # The table has no step and no version of its own, as ``data_set``: a Reef before it checks that the row of a
    # segment is in ``data_segment`` before it refers to the segment, and that check also refuses a segment whose
    # delete started here. So a deployment can mix the two.
    segment_reclaims = Table(
        "data_segment_reclaim",
        metadata,
        Column("owner", Text, nullable=False),
        Column("segment_id", Text, nullable=False),
        Column("reclaiming_at", Float, nullable=False),
        PrimaryKeyConstraint("owner", "segment_id"),
    )
    job_directories = Table(
        "data_job_directory",
        metadata,
        Column("key", String(64), primary_key=True),
        Column("last_used_at", Float, nullable=False),
    )
    generations = Table(
        "data_scenario",
        metadata,
        Column("owner", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("generation", String(32), nullable=False),
        PrimaryKeyConstraint("owner", "scenario"),
    )
    losses = Table(
        "data_record_loss",
        metadata,
        Column("owner", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("record_count", BigInteger, nullable=False),
        Column("body_bytes", BigInteger, nullable=False),
        Column("first_sequence", BigInteger, nullable=False),
        Column("last_sequence", BigInteger, nullable=False),
        PrimaryKeyConstraint("owner", "scenario"),
    )
    # The calls of one evaluation are read by their evaluation_id, a page at a time in sequence order
    # (``ItemReads.query``). With ``sequence`` in the index, a page reads only its own rows, not every row of the
    # evaluation.
    Index(
        "data_item_by_evaluation_sequence",
        items.c.owner,
        item_evaluation_id(items, sqlite=sqlite),
        items.c.sequence,
    )
    if not sqlite:
        # A query of an ID prefix reads the range of its IDs in code point order (``item_id_prefix``). The unique
        # index of (owner, item_id) has the database's collation, whose order is another one.
        Index("data_item_by_item_id", items.c.owner, items.c.item_id.collate("C"))
    # Record retention (``RecordRetention.prune``) counts the bytes of the record items of the source inference
    # and of the nodes of the scenarios' own calls, then reads those items in sequence order. The partial indexes
    # hold only these rows, so that the counts parse no metadata and read no row of an evaluation call.
    inference = item_is_inference(items, sqlite=sqlite)
    Index("data_item_of_inference", items.c.sequence, sqlite_where=inference, postgresql_where=inference)
    own_calls = node_of_scenario_call(nodes)
    Index("data_record_node_scenario_bytes", nodes.c.body_bytes, sqlite_where=own_calls, postgresql_where=own_calls)
    collections = Table(
        "data_collection",
        metadata,
        Column("owner", Text, nullable=False),
        Column("name", Text, nullable=False),
        Column("collection_json", Text, nullable=False),
        PrimaryKeyConstraint("owner", "name"),
    )
    # A page of a set reads its rows in item order, and a delete of an item finds the rows of its sets.
    item_sets = Table(
        "data_item_set",
        metadata,
        Column("owner", Text, nullable=False),
        Column("kind", String(16), nullable=False),
        Column("name", Text, nullable=False),
        Column("sequence", BigInteger, nullable=False),
        Column("item_id", Text, nullable=False),
        PrimaryKeyConstraint("owner", "kind", "name", "sequence"),
        Index("data_item_set_by_item", "owner", "item_id"),
    )
    # A stored set (``StoredSet``, RFC #2047). A unique index allows many rows without a source key. ``revision``
    # starts at 1 and increases by 1 on each accepted update (RFC #2676). ``instance_id`` distinguishes incarnations
    # across delete and recreate.
    stored_sets = Table(
        "data_set",
        metadata,
        Column("owner", Text, nullable=False),
        Column("kind", String(16), nullable=False),
        Column("name", Text, nullable=False),
        Column("source_key", Text),
        Column("attributes_json", Text, nullable=False),
        Column("created_at", Float, nullable=False),
        Column("revision", Integer, nullable=False, server_default="1"),
        Column("instance_id", String, nullable=False, server_default="1"),
        PrimaryKeyConstraint("owner", "kind", "name"),
        UniqueConstraint("owner", "kind", "source_key", name="data_set_by_source_key"),
    )
    deleted = Table(
        "data_deleted_item",
        metadata,
        Column("sequence", BigInteger, nullable=False),
        *item_columns(),
        Column("deleted_at", Float, nullable=False),
        PrimaryKeyConstraint("owner", "item_id"),
        Index("data_deleted_item_by_sequence", "owner", "sequence"),
        Index("data_deleted_item_by_segment", "owner", "segment_id"),
        Index("data_deleted_item_by_time", "deleted_at"),
    )
    call_totals = Table(
        "data_evaluation_call_total",
        metadata,
        Column("owner", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("evaluation_id", Text, nullable=False),
        Column("task_index", Integer, nullable=False),
        Column("repeat", Integer, nullable=False),
        Column("attempt", Integer, nullable=False),
        Column("caller", String(16), nullable=False),
        *(Column(name, BigInteger, nullable=False) for name, _ in CALL_TOTAL_COLUMNS),
        PrimaryKeyConstraint(*CALL_TOTAL_KEY),
    )
    call_total_fill = Table(
        "data_evaluation_call_total_fill",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=False),
        Column("end_sequence", BigInteger, nullable=False),
        Column("through_sequence", BigInteger, nullable=False),
    )
    sync_revisions = Table(
        "data_sync_revision",
        metadata,
        Column("owner", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("revision", String(32), nullable=False),
        Column("changed_at", Float, nullable=False),
        PrimaryKeyConstraint("owner", "scenario"),
    )
    return DataTables(
        items,
        uses,
        nodes,
        segments,
        job_directories,
        generations,
        losses,
        collections,
        holds,
        item_sets,
        deleted,
        call_totals,
        call_total_fill,
        stored_sets,
        segment_reclaims,
        sync_revisions,
    )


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
)


__all__ = ["DATA_SCHEMA_STEPS", "data_tables"]

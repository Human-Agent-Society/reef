"""Current SQL data tables, indexes and the query expressions served by those indexes.

The queries and index definitions share the same expressions so the database can match a predicate to its
index. Keep these definitions independent of the upgrade history in ``reef.storage.sql.data.schema``.
"""

from __future__ import annotations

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
    cast,
    func,
    literal_column,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql.elements import ColumnElement

from reef.storage.sql.data.trajectory_nodes import trajectory_node_table
from reef.storage.sql.setup import prefix_range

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

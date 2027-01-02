"""The coordination tables of a deployment in a SQL database, for SQLite and PostgreSQL (``coordination_tables``).

The services of a deployment hand work to each other through these tables:

- ``served_model``, ``serving_request`` and ``scheduled_stop`` track routes, in-flight calls and retirement;
- ``training_stop`` holds recoverable dispatches and pending stops through job retention;
- ``control_lease`` holds the control lease (``reef.storage.coordination.control_lease``);
- ``work_item`` holds the work queues (``reef.storage.coordination.work_queue``). In PostgreSQL the view
  ``reef_queue_backlog_v1`` counts their open items (``backlog_view_query``);
- ``job_record_selection`` keeps the winning training records for the lifetime of the scenario history;
- ``work_queue_sequence`` holds the change counter of each work queue, and ``coordination_sequence`` that of
  ``served_models`` (``reef.storage.sql.coordination.database``).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlalchemy
from sqlalchemy import (
    BigInteger,
    Column,
    ColumnElement,
    Float,
    FromClause,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    SelectBase,
    String,
    Table,
    Text,
    and_,
    case,
    exists,
    extract,
    func,
    literal_column,
    not_,
    select,
)


@dataclass(frozen=True)
class CoordinationTables:
    """The tables of one coordination database.

    Values: tables of one ``MetaData``, defined by ``coordination_tables``.

    Purpose: a ``CoordinationDatabase`` makes it; the coordination stores query it.
    """

    sequence: Table
    queue_sequence: Table
    served_model: Table
    serving_request: Table
    serving_config: Table
    traffic_weights: Table
    scheduled_stop: Table
    training_stop: Table
    control_lease: Table
    work_item: Table
    trajectory_publication: Table
    work_log: Table
    work_request: Table
    work_signing_key: Table
    job_record_selection: Table


#: The indexes of ``work_item`` that a database of an earlier Reef can lack (``CoordinationDatabase.create``).
ADDED_INDEXES = frozenset(
    {
        "work_item_by_state",
        "work_item_by_lease",
        "work_item_by_scenario",
        "work_item_by_id",
        "work_item_active_by_serial",
        "work_item_held_by_serial",
        "work_item_by_ended",
        "work_item_by_queue_changed",
        "work_item_by_queue_created",
        "work_item_fair_by_id_prefix",
        "work_item_fair_by_scenario",
    }
)


#: The PostgreSQL view of the open items of each queue. An autoscaler outside Reef reads it, so any other definition needs
#: a new view name: a database that has the view keeps it.
BACKLOG_VIEW = "reef_queue_backlog_v1"


def ready_item(item: Table, moment: ColumnElement[float]) -> ColumnElement[bool]:
    """Whether a row of ``item``, the ``work_item`` table, waits for no more than a worker at ``moment``.

    True exactly when the item is queued, is available at ``moment``, and its serial key has no earlier open item and
    no held one. A held item can be later than this one when this one was final and a retry queued it again.
    """
    held = item.alias("held_of_key")
    return and_(
        first_of_key(item, moment),
        not_(
            and_(
                item.c.serial_key.is_not(None),
                exists(
                    select(held.c.item_id).where(
                        held.c.queue == item.c.queue,
                        held.c.serial_key == item.c.serial_key,
                        held.c.serial_key.is_not(None),
                        # A literal, as in ``first_of_key``.
                        literal_column("held_of_key.state IN ('assigned', 'running')"),
                    )
                ),
            )
        ),
    )


def first_of_key(item: Table, moment: ColumnElement[float]) -> ColumnElement[bool]:
    """Whether a row of ``item`` is queued, is available at ``moment``, and has no earlier open item of its serial
    key."""
    earlier = item.alias("earlier")
    blocked = exists(
        select(earlier.c.item_id).where(
            earlier.c.queue == item.c.queue,
            earlier.c.serial_key == item.c.serial_key,
            earlier.c.serial_key.is_not(None),
            earlier.c.created_sequence < item.c.created_sequence,
            # Literal predicate lets SQLite and PostgreSQL match the partial index at prepare time.
            literal_column("earlier.state IN ('queued', 'assigned', 'running')"),
        )
    )
    return and_(
        item.c.state == "queued",
        item.c.available_at <= moment,
        not_(and_(item.c.serial_key.is_not(None), blocked)),
    )


def queue_order(item: FromClause) -> ColumnElement[int]:
    """The place of a row of ``item``, the ``work_item`` table or an alias of it, in the order of its queue."""
    return func.coalesce(item.c.queue_sequence, item.c.created_sequence)


def id_prefix(item_id: ColumnElement[str], *, sqlite: bool) -> ColumnElement[str]:
    """The ``"id_prefix"`` group of an item ID (``WorkQueue.take``), for SQLite when ``sqlite``, else for PostgreSQL.

    The numbers and texts are literals, so the database finds the index of this expression also for a prepared
    statement."""
    position = func.instr if sqlite else func.strpos
    zero, one, colon = literal_column("0", Integer), literal_column("1", Integer), literal_column("':'", Text)
    first = position(item_id, colon, type_=Integer)
    second = position(func.substr(item_id, first + one), colon, type_=Integer)
    return case(
        (first == zero, item_id),
        (second == zero, func.substr(item_id, one, first - one)),
        else_=func.substr(item_id, one, first + second - one),
    )


def backlog_view_query(item: Table) -> SelectBase:
    """The query of ``BACKLOG_VIEW``: one row for each queue of ``item`` that has an open item.

    The columns are ``queue`` and the fields of ``WorkBacklog`` for all scenarios and kinds of the queue, at the time
    of the statement on the database's clock. An item whose serial key has a later held item counts as ready here and as
    waiting in ``WorkBacklog``: the view keeps its first definition.
    """
    moment = sqlalchemy.cast(extract("epoch", func.statement_timestamp()), Float)
    look = (
        select(item.c.queue, item.c.state, item.c.available_at, first_of_key(item, moment).label("ready"))
        .where(item.c.state.in_(("queued", "assigned", "running")))
        .subquery("look")
    )
    ready = func.count(case((look.c.ready, 1)))
    held = func.count(case((look.c.state.in_(("assigned", "running")), 1)))
    return select(
        look.c.queue,
        ready.label("ready"),
        (func.count() - ready - held).label("waiting"),
        held.label("held"),
        (moment - func.min(case((look.c.ready, look.c.available_at)))).label("oldest_ready_age_seconds"),
    ).group_by(look.c.queue)


def coordination_tables(metadata: MetaData, *, sqlite: bool) -> CoordinationTables:
    """Define the coordination tables in ``metadata``, for SQLite when ``sqlite``, else for PostgreSQL. Times are
    seconds since the epoch; JSON is text."""
    sequence = Table(
        "coordination_sequence",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("value", BigInteger, nullable=False),
    )
    queue_sequence = Table(
        "work_queue_sequence",
        metadata,
        Column("queue", Text, primary_key=True),
        Column("value", BigInteger, nullable=False),
    )
    served_model = Table(
        "served_model",
        metadata,
        Column("scenario", Text, nullable=False),
        Column("name", Text, nullable=False),
        Column("artifact_id", Text, nullable=False),
        Column("url", Text, nullable=False),
        Column("model_name", Text, nullable=False),
        PrimaryKeyConstraint("scenario", "name"),
    )
    serving_request = Table(
        "serving_request",
        metadata,
        Column("id", String(32), primary_key=True),
        Column("url", Text, nullable=False),
        Column("model_name", Text, nullable=False),
    )
    # The override of the served component that each scenario's routes serve with (RFC #1097); no row is no field.
    serving_config = Table(
        "serving_config",
        metadata,
        Column("scenario", Text, primary_key=True),
        Column("value_json", Text, nullable=False),
    )
    # The weight of each artifact in each scenario's traffic split; no row is no split.
    traffic_weights = Table(
        "traffic_weights",
        metadata,
        Column("scenario", Text, primary_key=True),
        Column("value_json", Text, nullable=False),
    )
    scheduled_stop = Table(
        "scheduled_stop",
        metadata,
        Column("artifact_id", Text, nullable=False),
        Column("url", Text, nullable=False),
        Column("model_name", Text, nullable=False),
        Column("stop_after", Float, nullable=False),
        PrimaryKeyConstraint("artifact_id", "url", "model_name"),
    )
    training_stop = Table(
        "training_stop",
        metadata,
        Column("job_id", Text, nullable=False),
        Column("created_sequence", BigInteger, nullable=False),
        Column("attempt", Integer, nullable=False),
        Column("kind", Text, nullable=False),
        Column("scope", Text, nullable=False),
        Column("due_at", Float),
        Column("deliveries", Integer, nullable=False),
        PrimaryKeyConstraint("job_id", "created_sequence", "attempt"),
        Index("training_stop_by_due", "kind", "scope", "due_at"),
    )
    control_lease = Table(
        "control_lease",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("instance_id", Text, nullable=False),
        Column("number", BigInteger, nullable=False),
        Column("expires_at", Float, nullable=False),
    )
    work_item = Table(
        "work_item",
        metadata,
        Column("queue", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("scenario", Text, nullable=False),
        Column("kind", Text, nullable=False),
        Column("payload_json", Text, nullable=False),
        Column("state", String(16), nullable=False),
        Column("cancelled", sqlalchemy.Boolean, nullable=False, server_default=sqlalchemy.false()),
        Column("submission_mode", String(8), nullable=False, server_default="append"),
        Column("serial_key", Text, nullable=True),
        Column("available_at", Float, nullable=False),
        Column("created_at", Float, nullable=False),
        Column("changed_at", Float, nullable=False),
        Column("started_at", Float, nullable=True),
        Column("ended_at", Float, nullable=True),
        Column("attempt_count", Integer, nullable=False),
        Column("stopped_attempt_count", Integer, nullable=False, server_default="0"),
        Column("worker_id", Text, nullable=True),
        Column("lease_expires_at", Float, nullable=True),
        Column("progress_json", Text, nullable=False),
        Column("result_json", Text, nullable=True),
        Column("error", Text, nullable=True),
        Column("metadata_json", Text, nullable=False, server_default="{}"),
        Column("created_sequence", BigInteger, nullable=False),
        Column("changed_sequence", BigInteger, nullable=False),
        Column("queue_sequence", BigInteger, nullable=True),
        PrimaryKeyConstraint("queue", "item_id"),
        # Each idle worker looks for a queued item (``take``) and for an expired lease (``requeue_expired``) several
        # times a second. Without these indexes each look reads every item of the queue, ended ones too.
        Index("work_item_by_state", "queue", "state", "created_sequence"),
        Index("work_item_by_lease", "state", "lease_expires_at"),
        # The items of one scenario of a queue, newest first (``page``), and their counts by state (``counts``).
        Index("work_item_by_scenario", "queue", "scenario", "created_sequence"),
        # Explicit short names avoid SQLAlchemy's 63-char PostgreSQL auto-name MD5 truncation collisions.
        Index("work_item_by_serial_key", "serial_key"),
        Index("work_item_by_created_sequence", "created_sequence"),
        Index("work_item_by_changed_sequence", "changed_sequence"),
        Index("work_item_by_ended", "state", "ended_at"),
        Index("work_item_by_queue_changed", "queue", "changed_sequence"),
        Index("work_item_by_queue_created", "queue", "created_sequence"),
    )
    active_serial = sqlalchemy.and_(
        work_item.c.state.in_(("queued", "assigned", "running")),
        work_item.c.serial_key.is_not(None),
    )
    # Speed up serial-order checks in ``take`` by skipping ended items and rows without a serial key.
    Index(
        "work_item_active_by_serial",
        work_item.c.queue,
        work_item.c.serial_key,
        work_item.c.created_sequence,
        sqlite_where=active_serial,
        postgresql_where=active_serial,
    )
    held_serial = sqlalchemy.and_(
        work_item.c.state.in_(("assigned", "running")),
        work_item.c.serial_key.is_not(None),
    )
    Index(
        "work_item_held_by_serial",
        work_item.c.queue,
        work_item.c.serial_key,
        sqlite_where=held_serial,
        postgresql_where=held_serial,
    )
    # The queued items of each fair group in their order, so a fair claim reads the first ones of a group only.
    queued = work_item.c.state == literal_column("'queued'")
    fair_groups = (
        ("work_item_fair_by_id_prefix", id_prefix(work_item.c.item_id, sqlite=sqlite)),
        ("work_item_fair_by_scenario", work_item.c.scenario),
    )
    for name, group in fair_groups:
        # Each entry has the same state. With it, SQLite does not prefer ``work_item_by_queue_order``, which has the
        # items of all groups. PostgreSQL drops a condition on the state, and then cannot use the columns after it.
        keys = (work_item.c.state, group) if sqlite else (group.collate("C"),)
        Index(
            name,
            work_item.c.queue,
            *keys,
            queue_order(work_item),
            sqlite_where=queued,
            postgresql_where=queued,
        )
    if not sqlite:
        # The items of an ID prefix are a range of IDs in code point order (``WorkQueue.items``). The primary key has
        # the database's collation, whose order is another one; SQLite's is that order already.
        Index("work_item_by_id", work_item.c.queue, work_item.c.item_id.collate("C"))
    # A publication belongs to one incarnation of a work item. Retention removes its receipts even when a
    # deployment runs an older queue sweeper. No reference to a data row: a later delete must preserve the receipt.
    trajectory_publication = Table(
        "trajectory_publication",
        metadata,
        Column("queue", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("created_sequence", BigInteger, nullable=False),
        Column("group_number", BigInteger, nullable=False),
        Column("data_schema", Text, nullable=False),
        Column("owner", Text, nullable=False),
        Column("worker_id", Text, nullable=False),
        Column("attempt", Integer, nullable=False),
        Column("input_digest", String(64), nullable=False),
        Column("items_json", Text, nullable=False),
        PrimaryKeyConstraint("queue", "item_id", "created_sequence", "group_number"),
        sqlalchemy.ForeignKeyConstraint(
            ["queue", "item_id"], [work_item.c.queue, work_item.c.item_id], ondelete="CASCADE"
        ),
    )
    work_log = Table(
        "work_log",
        metadata,
        Column("queue", Text, nullable=False),
        Column("item_id", Text, nullable=False),
        Column("attempt", Integer, nullable=False),
        Column("number", Integer, nullable=False),
        Column("at", Float, nullable=False),
        Column("level", String(16), nullable=False),
        Column("logger", Text, nullable=False),
        Column("message", Text, nullable=False),
        PrimaryKeyConstraint("queue", "item_id", "attempt", "number"),
    )
    work_request = Table(
        "work_request",
        metadata,
        Column("request_id", String(64), primary_key=True),
        Column("fingerprint", String(64), nullable=False),
        Column("reply_json", Text, nullable=False),
        Column("expires_at", Float, nullable=False),
        Index("work_request_by_expires_at", "expires_at"),
    )
    work_signing_key = Table(
        "work_signing_key",
        metadata,
        Column("id", Integer, primary_key=True),
        Column("secret", String(64), nullable=False),
    )
    # A retained step still names its training job after queue retention has removed the work item.
    job_record_selection = Table(
        "job_record_selection",
        metadata,
        Column("scenario", Text, nullable=False),
        Column("job_id", Text, nullable=False),
        Column("content", Text, nullable=True),
        PrimaryKeyConstraint("scenario", "job_id"),
    )
    return CoordinationTables(
        sequence,
        queue_sequence,
        served_model,
        serving_request,
        serving_config,
        traffic_weights,
        scheduled_stop,
        training_stop,
        control_lease,
        work_item,
        trajectory_publication,
        work_log,
        work_request,
        work_signing_key,
        job_record_selection,
    )


__all__ = ["CoordinationTables", "coordination_tables"]

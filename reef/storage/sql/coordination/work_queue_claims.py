"""How a worker takes an item of a SQL work queue (``SQLWorkClaims``): which items it can take, in which order, and
the claim itself."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import takewhile
from typing import Any

from sqlalchemy import (
    CTE,
    BigInteger,
    ColumnElement,
    Float,
    FromClause,
    Integer,
    Select,
    String,
    Subquery,
    Text,
    and_,
    bindparam,
    case,
    cast,
    column,
    extract,
    func,
    literal_column,
    select,
    true,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.sql.dml import ReturningUpdate

from reef.core.work.queue import ATTEMPT_STARTED_AT, HELD_STATES, OPEN_STATES, RUN_SCOPE, WorkItem
from reef.protocol.base import canonical_json, require_text
from reef.storage.coordination.work_queue import FairGroup, WorkBacklog, WorkQueue, check_kinds
from reef.storage.sql.coordination.schema import id_prefix, queue_order, ready_item
from reef.storage.sql.coordination.work_queue_rows import SQLWorkPart, SQLWorkRows, item_from_row, queue_operation
from reef.storage.sql.postgres_engine import FLUSH_AFTER

#: How many items a claim reads before it takes the first one that is still free. Workers that look at the same time
#: read the same items, so more workers than this can find all of them taken, and look again.
CANDIDATES = 32

#: A literal, as in the condition of the indexes of the fair groups, so that both databases use these indexes.
QUEUED = literal_column("'queued'", String)

#: Limits are literals too. PostgreSQL cannot know the number of a parameter, so it takes a plan that is the same for all
#: calls to be a slow one, and plans each call anew: that takes ten times as long as the query.
ONE = literal_column("1", Integer)

#: How often a claim looks without a lock before it looks under the lock.
UNLOCKED_CLAIMS = 3

#: The longest wait for the counter, in seconds, after which a claim without a lock still assigns its item. The times of
#: the attempt and of its lease are from before the wait, so they are early by at most this.
MAX_CLAIM_WAIT = 1.0


@dataclass(frozen=True)
class ClaimRequest:
    """The arguments of one ``WorkQueue.take`` with at least one kind."""

    queue: str
    worker_id: str
    kinds: list[str]
    now: float | None
    run_scope: str | None
    exclude_item_ids: Collection[str]
    fair_group: FairGroup | None
    item_ids: Collection[str] | None


def assignment(row: RowMapping, moment: float, run_scope: str | None) -> dict[str, object]:
    """The metadata and the start time of the item ``row`` when its next attempt starts at ``moment``."""
    prior_ran = row["attempt_count"] > row["stopped_attempt_count"]
    started_at = row["started_at"] if (row["started_at"] is not None and prior_ran) else moment
    metadata_json = assigned_metadata(row["metadata_json"], row["attempt_count"] + 1, moment, run_scope)
    return {"metadata_json": metadata_json, "started_at": started_at}


@lru_cache(maxsize=CANDIDATES)
def assigned_metadata(metadata_json: str, attempt: int, moment: float, run_scope: str | None) -> str:
    """The metadata ``metadata_json`` with the start of ``attempt``. Most items of one look have the same metadata, so
    the cache makes it once for them."""
    metadata = json.loads(metadata_json)
    metadata[ATTEMPT_STARTED_AT] = {"attempt": attempt, "at": moment}
    if run_scope is not None:
        metadata[RUN_SCOPE] = {"attempt": attempt, "scope": run_scope}
    else:
        metadata.pop(RUN_SCOPE, None)
    return canonical_json(metadata)


class SQLWorkClaims(SQLWorkPart):
    """The part of a SQL work queue that gives items to workers.

    Values: ``work_queue`` is the queue that holds this part, and gives the length of a lease. ``rows`` are its rows, and
    ``database`` and ``table`` are its database and its item table. ``ready`` is the SQL condition of an item that waits for no more than a worker,
    and ``takeable`` adds the queue and the kinds of one look. ``take`` claims the oldest such item under the
    counter of its queue, with a fair order between groups when the caller asks for one. ``next_ids`` and ``backlog`` read
    without the counter.

    Purpose: ``SQLWorkQueue.claims``.
    """

    def __init__(self, work_queue: WorkQueue, rows: SQLWorkRows) -> None:
        self.work_queue = work_queue
        self.rows = rows
        self.database = rows.database
        self.table = rows.table

    @cached_property
    def ready(self) -> ColumnElement[bool]:
        """Whether an item waits for no more than a worker: it is queued, available at ``look_moment``, and its
        serial key has no earlier open item and no held one."""
        return ready_item(self.table, bindparam("look_moment"))

    @cached_property
    def takeable(self) -> tuple[ColumnElement[bool], ...]:
        """The conditions of an item that a worker can take: ``ready``, in the queue ``look_queue`` and of one of the
        kinds ``look_kinds``."""
        return (
            self.table.c.queue == bindparam("look_queue"),
            self.table.c.kind.in_(bindparam("look_kinds", expanding=True)),
            self.ready,
        )

    def any_takeable(self, named: bool) -> Select[tuple[str]]:
        """The query of a look for an item, one of ``look_named`` when ``named``."""
        return self.database.statements.get(
            ("any takeable", named),
            lambda: select(self.table.c.item_id).where(*self.takeable, *self.chosen(named)).limit(ONE),
        )

    def next_ids(
        self,
        queue: str,
        kinds: Sequence[str],
        *,
        exclude_item_ids: Collection[str] = (),
        fair_group: FairGroup | None = None,
        item_ids: Collection[str] | None = None,
    ) -> tuple[str, ...]:
        """The IDs of at most ``CANDIDATES`` items that successive calls of ``take`` would give now, read without the
        counter. A ``transaction`` that then takes only from them does not sort the other items under the counter."""
        claim = ClaimRequest(queue, "", list(kinds), None, None, exclude_item_ids, fair_group, item_ids)
        with self.database.read() as connection:
            found = connection.execute(self.candidates(claim), self.look(claim, self.database.current_time()))
            return tuple(row["item_id"] for row in found.mappings())

    @queue_operation
    def backlog(self, queue: str, *, kinds: Sequence[str] | None = None, now: float | None = None) -> WorkBacklog:
        check_kinds(kinds)
        moment = self.database.moment(now)
        item = self.table
        # Equality on the queue and the open states: the index by queue and state skips the ended items.
        conditions = [item.c.queue == queue, item.c.state.in_(sorted(OPEN_STATES))]
        if kinds is not None:
            conditions.append(item.c.kind.in_(list(kinds)))
        look = select(item.c.state, item.c.available_at, self.ready.label("ready")).where(*conditions).subquery("look")
        query = select(
            func.count(),
            func.count(case((look.c.ready, 1))),
            func.count(case((look.c.state.in_(sorted(HELD_STATES)), 1))),
            func.min(case((look.c.ready, look.c.available_at))),
        )
        with self.database.read() as connection:
            open_count, ready, held, first_available = connection.execute(query, {"look_moment": moment}).one()
        return WorkBacklog(
            ready=ready,
            waiting=open_count - ready - held,
            held=held,
            oldest_ready_age_seconds=None if first_available is None else moment - first_available,
        )

    @queue_operation
    def take(
        self,
        queue: str,
        worker_id: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        run_scope: str | None = None,
        exclude_item_ids: Collection[str] = (),
        fair_group: FairGroup | None = None,
        item_ids: Collection[str] | None = None,
    ) -> WorkItem | None:
        """Claim an eligible item, keeping earlier serial predecessors in the blocking query.

        On a database that ``commits_statements``, the claim reads the first items without a lock and takes one of them
        in one statement. An item that became takeable after the read waits for the next claim. Whether an item with a
        serial key can be taken depends on other items, so its claim reads under the lock.
        """
        require_text(worker_id, "worker_id")
        if run_scope is not None:
            require_text(run_scope, "run_scope")
        if fair_group is not None and fair_group not in ("scenario", "id_prefix"):
            raise ValueError(f"unknown fair_group {fair_group!r}")
        if not kinds:
            return None
        claim = ClaimRequest(queue, worker_id, list(kinds), now, run_scope, exclude_item_ids, fair_group, item_ids)
        if self.database.commits_statements:
            for _ in range(UNLOCKED_CLAIMS):
                moment = self.database.moment(now)
                with self.database.connection() as connection:
                    waiting = connection.execute(self.candidates(claim), self.look(claim, moment)).mappings().all()
                    if not waiting:
                        # The caller asks again, so it does not matter whether a crash can bring an item back.
                        self.database.forgo_disk(connection)
                        return None
                    free = list(takewhile(lambda row: row["serial_key"] is None, waiting))
                    if not free:
                        break
                    taken = self.claim_candidate(connection, claim, free, moment)
                if taken is not None:
                    return taken
                if now is None and self.database.current_time() - moment > MAX_CLAIM_WAIT:
                    break
        return self.take_locked(claim)

    def look(self, claim: ClaimRequest, moment: float) -> dict[str, object]:
        """The values of ``takeable`` and of ``chosen`` for ``claim``."""
        return {
            "look_queue": claim.queue,
            "look_kinds": claim.kinds,
            "look_moment": moment,
            "look_excluded": sorted(claim.exclude_item_ids),
            "look_named": sorted(claim.item_ids or ()),
        }

    def chosen(self, named: bool) -> list[ColumnElement[bool]]:
        """The conditions of a claim on the item IDs: not one of ``look_excluded`` and, of ``named`` items, one of
        ``look_named``."""
        conditions: list[ColumnElement[bool]] = [
            self.table.c.item_id.not_in(bindparam("look_excluded", expanding=True))
        ]
        if named:
            conditions.append(self.table.c.item_id.in_(bindparam("look_named", expanding=True)))
        return conditions

    def group_of(self, table: FromClause, fair_group: FairGroup) -> ColumnElement[str]:
        """The fair group of an item of ``table``, the item table or an alias of it, as the indexes have it."""
        scenario = fair_group == "scenario"
        group = table.c.scenario if scenario else id_prefix(table.c.item_id, sqlite=not self.database.locks_rows)
        return self.database.code_point_order(group)

    def held_counts(self, fair_group: FairGroup) -> CTE:
        """The number of held items of the queue ``look_queue`` for each fair group that has one."""
        active = self.table.alias("active")
        # Split HELD_STATES via UNION ALL so SQLite probes the (queue, state) index instead of scanning
        # work_item_by_scenario, and group in a subquery so PostgreSQL never sees mismatched GROUP BY binds.
        active_keys = union_all(
            *(
                select(self.group_of(active, fair_group).label("group_key")).where(
                    active.c.queue == bindparam("look_queue"), active.c.state == state
                )
                for state in sorted(HELD_STATES)
            )
        ).subquery("active_keys")
        return (
            select(active_keys.c.group_key, func.count().label("active_count"))
            .group_by(active_keys.c.group_key)
            .cte("active_counts")
        )

    def candidates(self, claim: ClaimRequest) -> Select[tuple[object, ...]]:
        """The first ``CANDIDATES`` items that ``claim`` can take, in the order in which successive claims take them."""
        form = (claim.fair_group, claim.item_ids is not None)
        return self.database.statements.get(
            ("claim candidates", *form), lambda: self.in_order(*form, select(*self.offered_columns), CANDIDATES)
        )

    def first(self, claim: ClaimRequest) -> Select[tuple[object, ...]]:
        """The first item that ``claim`` can take, for a transaction that holds the counter."""
        form = (claim.fair_group, claim.item_ids is not None)

        def build() -> Select[tuple[object, ...]]:
            item = self.table
            # SQLite has one writer. PostgreSQL skips an item that a statement without the counter locked.
            locks = self.database.locks_rows
            query = self.in_order(*form, select(item), CANDIDATES if locks else 1).limit(ONE)
            return query.with_for_update(skip_locked=True, of=item) if locks else query

        return self.database.statements.get(("claim first", *form), build)

    @cached_property
    def offered_columns(self) -> list[ColumnElement[Any]]:
        """The columns of an item that ``claim_candidate`` needs."""
        return [
            self.table.c[name]
            for name in (
                "item_id",
                "serial_key",
                "changed_sequence",
                "attempt_count",
                "stopped_attempt_count",
                "started_at",
                "metadata_json",
            )
        ]

    def in_order(
        self, fair_group: FairGroup | None, named: bool, query: Select[tuple[object, ...]], count: int
    ) -> Select[tuple[object, ...]]:
        """``query``, which reads columns of the item table, for the first ``count`` items that a claim can take.

        In a fair order, the item at place ``n`` of its group is taken when the group holds ``n`` items more than now.
        So workers that look at the same time take from different groups, as they do one after the other.
        """
        item = self.table
        if fair_group is None:
            conditions = (*self.takeable, *self.chosen(named))
            return query.where(*conditions).order_by(queue_order(item)).limit(literal_column(str(count), Integer))
        held = self.held_counts(fair_group)
        waiting = self.waiting(fair_group, named, held, count)
        place = func.row_number().over(partition_by=waiting.c.group_key, order_by=waiting.c.turn)
        level = func.coalesce(held.c.active_count, 0) + place
        first = (
            select(waiting.c.queue, waiting.c.item_id, level.label("level"), waiting.c.turn)
            .select_from(waiting.outerjoin(held, held.c.group_key == waiting.c.group_key))
            .order_by(level, waiting.c.turn)
            .limit(literal_column(str(count), Integer))
            .subquery("first")
        )
        found = and_(item.c.queue == first.c.queue, item.c.item_id == first.c.item_id)
        # Each item is there. The outer join makes SQLite, which does not know that ``first`` is short, look up the items
        # of ``first``; PostgreSQL knows it, and cannot lock the rows of an outer join.
        look_up = query.join_from(first, item, found, isouter=not self.database.locks_rows)
        return look_up.order_by(first.c.level, first.c.turn)

    def waiting(self, fair_group: FairGroup, named: bool, held: CTE, count: int) -> Subquery:
        """The queue, the ID, the group and the ``queue_order`` of items that a claim can take, with at least the first
        ``count`` of its fair order among them.

        A claim of named items reads these. Any other claim steps through the groups of the queue in their index, reads
        the first item of each, and keeps the ``count`` groups whose first items come first: ``count`` items come before
        each item of another group. So its work grows with the groups and not with the items that wait.
        """
        item = self.table
        group = self.group_of(item, fair_group)
        if named:
            columns = (item.c.queue, item.c.item_id, group.label("group_key"), queue_order(item).label("turn"))
            return select(*columns).where(*self.takeable, *self.chosen(named)).subquery("waiting")
        queued = (item.c.queue == bindparam("look_queue"), item.c.state == QUEUED)
        first_group = select(func.min(group)).where(*queued).scalar_subquery()
        groups = select(first_group.label("group_key")).cte("fair_groups", recursive=True)
        next_group = select(func.min(group)).where(*queued, group > groups.c.group_key).correlate(groups)
        groups = groups.union_all(select(next_group.scalar_subquery()).where(groups.c.group_key.is_not(None)))
        heads = self.first_of_each(groups, fair_group, 1).subquery("heads")
        best = (
            select(heads.c.group_key)
            .select_from(heads.outerjoin(held, held.c.group_key == heads.c.group_key))
            .order_by(func.coalesce(held.c.active_count, 0), heads.c.turn)
            .limit(literal_column(str(count), Integer))
            .subquery("best")
        )
        return self.first_of_each(best, fair_group, count).subquery("waiting")

    def first_of_each(
        self, groups: FromClause, fair_group: FairGroup, count: int
    ) -> Select[tuple[str, str, str, int]]:
        """The first ``count`` items of each of ``groups`` that a claim which names no items can take, with the columns
        of ``waiting``."""
        item = self.table
        turn = queue_order(item)
        look = (
            select(item.c.queue, item.c.item_id, turn.label("turn"))
            .where(*self.takeable, *self.chosen(False), item.c.state == QUEUED)
            .where(self.group_of(item, fair_group) == groups.c.group_key)
            .order_by(turn)
            .limit(literal_column(str(count), Integer))
            .correlate(groups)
        )
        if self.database.locks_rows:
            found = look.lateral("found")
            columns = select(found.c.queue, found.c.item_id, groups.c.group_key, found.c.turn)
            return columns.select_from(groups.join(found, true()))
        # SQLite has no LATERAL, and looks the items up by their IDs.
        ids = look.with_only_columns(item.c.item_id)
        found_here = and_(item.c.queue == bindparam("look_queue"), item.c.item_id.in_(ids))
        columns = select(item.c.queue, item.c.item_id, groups.c.group_key, turn.label("turn"))
        return columns.select_from(groups.join(item, found_here))

    def claim_candidate(
        self, connection: Connection, claim: ClaimRequest, rows: Sequence[RowMapping], moment: float
    ) -> WorkItem | None:
        """Assign the first of ``rows`` that did not change since it was read, in one statement, or return None.

        ``rows`` have no serial key: whether such an item can be taken depends on its own row alone. The statement
        takes the next number, and with it the lock of the counter, before it locks an item. It assigns nothing when it
        waited for the counter longer than ``MAX_CLAIM_WAIT``: a deadline of the attempt counts from ``moment``.
        """
        assigned = [assignment(row, moment, claim.run_scope) for row in rows]
        bound = {
            "step_queue": claim.queue,
            "claim_queue": claim.queue,
            "claim_moment": moment,
            "claim_worker": claim.worker_id,
            "claim_lease": moment + self.work_queue.lease_seconds,
            "offered_ids": [row["item_id"] for row in rows],
            "offered_sequences": [row["changed_sequence"] for row in rows],
            "offered_metadata": [entry["metadata_json"] for entry in assigned],
            "offered_starts": [entry["started_at"] for entry in assigned],
        }
        timed = claim.now is None
        taken = self.database.statements.get(("claim candidate", timed), lambda: self.claim_statement(timed))
        found = connection.execute(taken, bound, execution_options=FLUSH_AFTER).mappings().first()
        return None if found is None else item_from_row(found)

    def claim_statement(self, timed: bool) -> ReturningUpdate[tuple[object, ...]]:
        """The statement of ``claim_candidate``. ``timed`` adds the limit of the wait for the counter."""
        item = self.table
        step = self.rows.next_number()
        offered = (
            func.unnest(
                bindparam("offered_ids", type_=ARRAY(Text)),
                bindparam("offered_sequences", type_=ARRAY(BigInteger)),
                bindparam("offered_metadata", type_=ARRAY(Text)),
                bindparam("offered_starts", type_=ARRAY(Float)),
            )
            .table_valued(
                column("item_id", Text),
                column("changed_sequence", BigInteger),
                column("metadata_json", Text),
                column("started_at", Float),
                with_ordinality="position",
                name="offered",
            )
            .render_derived()
        )
        claim_queue = bindparam("claim_queue", type_=Text)
        claim_moment = bindparam("claim_moment", type_=Float)
        unlocked = (
            select(offered.c.item_id, offered.c.metadata_json, offered.c.started_at)
            .join_from(offered, item, item.c.item_id == offered.c.item_id)
            # The condition on ``step`` makes the database take the counter before this lock.
            .where(
                step.c.value > 0,
                item.c.queue == claim_queue,
                item.c.changed_sequence == offered.c.changed_sequence,
            )
            .order_by(offered.c.position)
            .limit(ONE)
            .with_for_update(skip_locked=True, of=item)
            .correlate(step)
        )
        if timed:
            # The server's clock, which ``claim_moment`` estimates, read after the wait for ``step``.
            waited = cast(extract("epoch", func.clock_timestamp()), Float) - claim_moment
            unlocked = unlocked.where(waited <= MAX_CLAIM_WAIT)
        first = unlocked.lateral("first")
        pick = (
            select(first.c.item_id, first.c.metadata_json, first.c.started_at, step.c.value)
            .select_from(step.join(first, true()))
            .cte("pick")
        )
        return (
            update(item)
            .where(item.c.queue == claim_queue, item.c.item_id == pick.c.item_id)
            .values(
                changed_sequence=pick.c.value,
                changed_at=claim_moment,
                state="assigned",
                worker_id=bindparam("claim_worker"),
                lease_expires_at=bindparam("claim_lease"),
                attempt_count=item.c.attempt_count + 1,
                metadata_json=pick.c.metadata_json,
                started_at=pick.c.started_at,
                error=None,
            )
            .returning(*item.c)
        )

    def take_locked(self, claim: ClaimRequest) -> WorkItem | None:
        """Claim the first item of ``claim`` under the lock of the counter, which no other change can pass."""
        # Most looks find nothing: read first, so that an idle worker takes no write lock. In ``transaction`` the lock is
        # already held. The write runs the query
        # again, so an item that another worker took meanwhile is not taken twice.
        if self.database.open_queues is None:
            with self.database.read() as connection:
                look = self.look(claim, self.database.moment(claim.now))
                if connection.execute(self.any_takeable(claim.item_ids is not None), look).first() is None:
                    return None
        with self.database.write_queues((claim.queue,)) as (connection, counters):
            # The wait for the counter can be longer than a lease, which starts now.
            moment = self.database.moment(claim.now)
            found = connection.execute(self.first(claim), self.look(claim, moment)).mappings().first()
            if found is None:
                return None
            return self.rows.write_item(
                connection,
                counters,
                item_from_row(found),
                moment,
                state="assigned",
                worker_id=claim.worker_id,
                lease_expires_at=moment + self.work_queue.lease_seconds,
                attempt_count=found["attempt_count"] + 1,
                error=None,
                **assignment(found, moment, claim.run_scope),
            )


__all__ = ["SQLWorkClaims"]

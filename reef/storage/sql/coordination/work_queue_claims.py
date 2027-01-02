"""How a worker takes an item of a SQL work queue (``SQLWorkClaims``): which items it can take, in which order, and
the claim itself."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from functools import cached_property

from sqlalchemy import ColumnElement, Select, bindparam, case, func, select, union_all

from reef.core.work.queue import ATTEMPT_STARTED_AT, HELD_STATES, OPEN_STATES, RUN_SCOPE, WorkItem
from reef.protocol.base import canonical_json, require_text
from reef.storage.coordination.work_queue import FairGroup, WorkBacklog, check_kinds
from reef.storage.sql.coordination.database import WORK_SEQUENCE
from reef.storage.sql.coordination.schema import ready_item
from reef.storage.sql.coordination.work_queue_rows import SQLWorkQueueBase, item_from_row, queue_operation


class SQLWorkClaims(SQLWorkQueueBase):
    """The part of a SQL work queue that gives items to workers.

    Values: as ``SQLWorkQueueBase``. ``ready`` is the SQL condition of an item that waits for no more than a worker,
    and ``takeable`` adds the queue and the kinds of one look. ``take`` claims the oldest such item under the work
    counter, with a fair order between groups when the caller asks for one. ``has_claimable`` and ``backlog`` read
    without the counter.

    Purpose: ``SQLWorkQueue`` inherits it, and adds the changes of an item after its claim.
    """

    @staticmethod
    def _group_key(col: ColumnElement[str], dialect: str) -> ColumnElement[str]:
        """The ``"id_prefix"`` group of the item ID ``col`` (``WorkQueue.take``)."""
        position = func.instr if dialect == "sqlite" else func.strpos
        first = position(col, ":")
        second = position(func.substr(col, first + 1), ":")
        return case(
            (first == 0, col),
            (second == 0, func.substr(col, 1, first - 1)),
            else_=func.substr(col, 1, first + second - 1),
        )

    @cached_property
    def ready(self) -> ColumnElement[bool]:
        """Whether an item waits for no more than a worker: it is queued, available at ``look_moment``, and has no
        earlier open item of its serial key."""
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

    @cached_property
    def any_takeable(self) -> Select[tuple[str]]:
        """The query of a look for an item. Each idle worker runs it several times a second, and to build it takes
        longer than to run it."""
        return select(self.table.c.item_id).where(*self.takeable).limit(1)

    def has_claimable(
        self,
        queue: str,
        kinds: Sequence[str],
        *,
        now: float | None = None,
        exclude_item_ids: Collection[str] = (),
    ) -> bool:
        """Whether at least one item in ``queue`` matches ``take`` without acquiring ``WORK_SEQUENCE``."""
        if not kinds:
            return False
        any_takeable = self.any_takeable
        if exclude_item_ids:
            any_takeable = any_takeable.where(self.table.c.item_id.not_in(sorted(exclude_item_ids)))
        look = {"look_queue": queue, "look_kinds": list(kinds), "look_moment": self.database.moment(now)}
        with self.database.read() as connection:
            return connection.execute(any_takeable, look).first() is not None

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
        """Claim an eligible item, keeping earlier serial predecessors in the blocking query."""
        require_text(worker_id, "worker_id")
        if run_scope is not None:
            require_text(run_scope, "run_scope")
        if fair_group is not None and fair_group not in ("scenario", "id_prefix"):
            raise ValueError(f"unknown fair_group {fair_group!r}")
        if not kinds:
            return None
        moment = self.database.moment(now)
        item = self.table
        conditions = list(self.takeable)
        any_takeable = self.any_takeable
        if exclude_item_ids:
            not_excluded = item.c.item_id.not_in(sorted(exclude_item_ids))
            conditions.append(not_excluded)
            any_takeable = any_takeable.where(not_excluded)
        if item_ids is not None:
            named = item.c.item_id.in_(sorted(item_ids))
            conditions.append(named)
            any_takeable = any_takeable.where(named)
        look = {"look_queue": queue, "look_kinds": list(kinds), "look_moment": moment}
        # Most looks find nothing: read first, so that an idle worker takes no write lock. The write runs the query
        # again, so an item that another worker took meanwhile is not taken twice.
        with self.database.read() as connection:
            dialect = connection.dialect.name
            if connection.execute(any_takeable, look).first() is None:
                return None
        base_query = select(item).where(*conditions)
        order_sequence = func.coalesce(item.c.queue_sequence, item.c.created_sequence)
        if fair_group is None:
            query = base_query.order_by(order_sequence).limit(1)
        else:
            active = self.table.alias("active")
            active_branches = []
            for state in sorted(HELD_STATES):
                if fair_group == "scenario":
                    branch_group: ColumnElement[str] = active.c.scenario
                else:
                    branch_group = self._group_key(active.c.item_id, dialect)
                active_branches.append(
                    select(branch_group.label("group_key")).where(active.c.queue == queue, active.c.state == state)
                )
            if fair_group == "scenario":
                item_group: ColumnElement[str] = item.c.scenario
            else:
                item_group = self._group_key(item.c.item_id, dialect)
            # Split HELD_STATES via UNION ALL so SQLite probes the (queue, state) index instead of scanning
            # work_item_by_scenario, and group in a subquery so PostgreSQL never sees mismatched GROUP BY binds.
            active_keys = union_all(*active_branches).subquery("active_keys")
            active_counts = (
                select(active_keys.c.group_key, func.count().label("active_count"))
                .group_by(active_keys.c.group_key)
                .cte("active_counts")
            )
            query = (
                select(item)
                .select_from(item.outerjoin(active_counts, active_counts.c.group_key == item_group))
                .where(*conditions)
                .order_by(func.coalesce(active_counts.c.active_count, 0), order_sequence)
                .limit(1)
            )
        if self.database.locks_rows:
            query = query.with_for_update(skip_locked=True, of=item)
        with self.database.write(WORK_SEQUENCE) as (connection, counter):
            if now is None:
                # The wait for the counter can be longer than a lease, which starts now.
                moment = self.database.current_time()
            found = connection.execute(query, {**look, "look_moment": moment}).mappings().first()
            if found is None:
                return None
            chosen = item_from_row(found)
            next_attempt = chosen.attempt_count + 1
            metadata = dict(chosen.metadata)
            metadata[ATTEMPT_STARTED_AT] = {"attempt": next_attempt, "at": moment}
            if run_scope is not None:
                metadata[RUN_SCOPE] = {"attempt": next_attempt, "scope": run_scope}
            else:
                metadata.pop(RUN_SCOPE, None)
            prior_ran = chosen.attempt_count > chosen.stopped_attempt_count
            started_at = chosen.started_at if (chosen.started_at is not None and prior_ran) else moment
            return self.write_item(
                connection,
                counter,
                chosen,
                moment,
                state="assigned",
                worker_id=worker_id,
                lease_expires_at=moment + self.lease_seconds,
                attempt_count=next_attempt,
                metadata_json=canonical_json(metadata),
                started_at=started_at,
                error=None,
            )


__all__ = ["SQLWorkClaims"]

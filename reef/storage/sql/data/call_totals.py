"""The call totals of the evaluation rollouts in the SQL data store (RFC #1770)."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import Select, and_, delete, func, insert, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Connection

from reef.core.evaluation.calls import EvaluationCallTotals
from reef.core.work.data import check_owner
from reef.protocol.base import ReefError
from reef.storage.data.call_totals import EvaluationCallTotalStore
from reef.storage.data.metadata import RolloutCallTotals, sum_evaluation_calls
from reef.storage.sql.data.database import SQLDataDatabase
from reef.storage.sql.data.schema import CALL_TOTAL_COLUMNS, CALL_TOTAL_KEY
from reef.storage.sql.tables import IN_LIST_SIZE, batches

#: The item sequences that one transaction of ``fill_call_totals`` reads.
CALL_TOTAL_FILL_SEQUENCES = 20_000


def rollout_queries(
    database: SQLDataDatabase,
    owner: str,
    scenario: str,
    evaluation_id: str,
    rollouts: Sequence[tuple[int, int]] | None,
) -> Iterable[Select[Any]]:
    """Read exact rollout positions, or all positions for an unpaged read."""
    table = database.call_totals_table
    c = table.c
    statement = select(c.task_index, c.repeat, c.attempt, c.caller, *(c[name] for name, _ in CALL_TOTAL_COLUMNS))
    evaluation = and_(c.owner == owner, c.scenario == scenario, c.evaluation_id == evaluation_id)
    if rollouts is None:
        yield statement.where(evaluation)
        return
    # A larger coordinate cannot be stored in an integer column or bound as a SQLite parameter.
    positions = sorted(
        {(task, repeat) for task, repeat in rollouts if -(2**63) <= task < 2**63 and -(2**63) <= repeat < 2**63}
    )
    if not positions:
        return
    (first, low), (last, high) = positions[0], positions[-1]
    if first == last and high - low + 1 == len(positions):
        # One run of repeats fits in one index range regardless of the size of the page.
        yield statement.where(evaluation, c.task_index == first, c.repeat.between(low, high))
        return
    for batch in batches(positions, IN_LIST_SIZE // 2):
        if database.sqlite:
            # SQLite 3.40 can scan the table for (task_index, repeat) IN (VALUES ...). Keep the
            # requested pairs on the left of an outer join so each one drives a full key lookup.
            pairs = func.json_each(json.dumps(batch)).table_valued("value")
            match = and_(
                evaluation,
                c.task_index == func.json_extract(pairs.c.value, "$[0]"),
                c.repeat == func.json_extract(pairs.c.value, "$[1]"),
            )
            yield statement.select_from(pairs.outerjoin(table, match))
        else:
            yield statement.where(evaluation, tuple_(c.task_index, c.repeat).in_(batch))


class CallTotals(EvaluationCallTotalStore):
    """The call totals of the evaluation rollouts of a data store (RFC #1770).

    Values: ``database`` is the data store's database. ``data_evaluation_call_total`` has the totals of the counted
    calls of each attempt and ``Caller`` of each evaluation rollout, and ``data_evaluation_call_total_fill`` has the
    state of the count of the calls that the database kept before the table (``data_tables``).

    Purpose: it is the ``EvaluationCallTotalStore`` of ``SQLDataStore`` (``DataStore.call_totals``). The item writes
    and deletes change the totals in their own transaction (``add_call_totals``, ``counts_call``), and ``maintain``
    counts the earlier calls (``fill_call_totals``).
    """

    def __init__(self, database: SQLDataDatabase) -> None:
        self.database = database

    def start_call_total_fill(self, connection: Connection) -> None:
        """Give ``data_evaluation_call_total_fill`` its row when it has none: the store keeps the call totals from now
        on, and ``fill_call_totals`` counts the calls up to the largest sequence that the database holds now. A new
        database holds none, so its row is complete at once. The caller holds the lock of the stores that open the
        database together."""
        fill = self.database.call_total_fill_table
        if connection.execute(select(fill.c.id)).first() is not None:
            return
        end = int(
            connection.execute(select(func.coalesce(func.max(self.database.items_table.c.sequence), 0))).scalar_one()
        )
        connection.execute(insert(fill).values(id=1, end_sequence=end, through_sequence=0))

    def call_fill_state(self, connection: Connection, *, lock: bool = False) -> tuple[int, int]:
        """``(end_sequence, through_sequence)`` of ``data_evaluation_call_total_fill``. With ``lock``, the row stays
        locked shared until the transaction ends, so that no fill counts a page meanwhile."""
        fill = self.database.call_total_fill_table
        statement = select(fill.c.end_sequence, fill.c.through_sequence)
        row = connection.execute(statement.with_for_update(read=True) if lock else statement).first()
        if row is None:
            raise ReefError("the data store has no state of its call totals")
        return int(row.end_sequence), int(row.through_sequence)

    def add_call_totals(
        self, connection: Connection, owner: str, metadata: Iterable[Mapping[str, Any]], *, sign: int = 1
    ) -> None:
        """Add the evaluation calls among the items of ``owner`` with ``metadata`` to their rows of
        ``data_evaluation_call_total`` (``sum_evaluation_calls``), or subtract them with ``sign`` -1. An upsert
        adds to each row in key order, so that concurrent writes of the calls of one evaluation do not deadlock. A
        row whose count reaches 0 goes."""
        summed = sum_evaluation_calls(metadata)
        rows = sorted(
            (
                {
                    "owner": owner,
                    "scenario": scenario,
                    "evaluation_id": evaluation_id,
                    "task_index": task_index,
                    "repeat": repeat,
                    "attempt": attempt,
                    "caller": caller,
                    **{name: sign * getattr(found, field) for name, field in CALL_TOTAL_COLUMNS},
                }
                for (scenario, evaluation_id, task_index, repeat), rollout in summed.items()
                for (attempt, caller), found in rollout.items()
            ),
            key=lambda row: tuple(row[name] for name in CALL_TOTAL_KEY),
        )
        if not rows:
            return
        table = self.database.call_totals_table
        upsert = (postgresql_insert if connection.dialect.name == "postgresql" else sqlite_insert)(table)
        connection.execute(
            upsert.on_conflict_do_update(
                index_elements=list(CALL_TOTAL_KEY),
                set_={name: table.c[name] + upsert.excluded[name] for name, _ in CALL_TOTAL_COLUMNS},
            ),
            rows,
        )
        if sign < 0:
            key_columns = tuple(table.c[name] for name in CALL_TOTAL_KEY)
            key_tuples = [tuple(row[name] for name in CALL_TOTAL_KEY) for row in rows]
            chunk_size = max(1, IN_LIST_SIZE // len(CALL_TOTAL_KEY))
            for key_chunk in batches(key_tuples, size=chunk_size):
                connection.execute(delete(table).where(tuple_(*key_columns).in_(key_chunk), table.c.call_count <= 0))

    def fill_call_totals(self, seconds: float) -> bool:
        """Count the calls that the database kept before the store kept their totals, ``CALL_TOTAL_FILL_SEQUENCES``
        item sequences at a time, for at most about ``seconds``; return whether all are counted.

        Each page reads its items and adds their calls in one transaction that locks the row of
        ``data_evaluation_call_total_fill``, so two processes never count one page. A call that a writer of an
        older Reef kept after ``end_sequence`` is not counted: a reader repairs its rollout
        (``write``)."""
        items, fill = self.database.items_table, self.database.call_total_fill_table
        deadline = time.monotonic() + seconds
        while True:
            with self.database.transaction() as connection:
                row = connection.execute(
                    select(fill.c.end_sequence, fill.c.through_sequence).with_for_update()
                ).first()
                if row is None or row.through_sequence >= row.end_sequence:
                    return True
                upper = min(int(row.through_sequence) + CALL_TOTAL_FILL_SEQUENCES, int(row.end_sequence))
                found = connection.execute(
                    select(items.c.owner, items.c.metadata_json).where(
                        items.c.sequence > row.through_sequence, items.c.sequence <= upper, items.c.kind == "record"
                    )
                ).all()
                by_owner: dict[str, list[dict[str, Any]]] = {}
                for owner, text in found:
                    # Only an evaluation call has this key, so the other records need no parse.
                    if '"evaluation_id"' in text:
                        by_owner.setdefault(owner, []).append(json.loads(text))
                for owner, metadata in by_owner.items():
                    self.add_call_totals(connection, owner, metadata)
                connection.execute(update(fill).values(through_sequence=upper))
            if upper >= row.end_sequence:
                return True
            if time.monotonic() >= deadline:
                return False

    def read(
        self, owner: str, scenario: str, evaluation_id: str, rollouts: Sequence[tuple[int, int]] | None
    ) -> dict[tuple[int, int], RolloutCallTotals] | None:
        check_owner(owner)
        found: dict[tuple[int, int], RolloutCallTotals] = {}
        with self.database.transaction(read_only=True) as connection:
            end, through = self.call_fill_state(connection)
            if through < end:
                return None
            for statement in rollout_queries(self.database, owner, scenario, evaluation_id, rollouts):
                with connection.execute(statement) as rows:
                    for task, repeat, attempt, caller, *counts in rows:
                        if task is None:  # A requested pair without totals in the SQLite outer join.
                            continue
                        found.setdefault((task, repeat), {})[(attempt, caller)] = EvaluationCallTotals(
                            *map(int, counts)
                        )
        return found

    def write(
        self, owner: str, scenario: str, evaluation_id: str, rollout: tuple[int, int], totals: RolloutCallTotals
    ) -> None:
        check_owner(owner)
        table = self.database.call_totals_table
        task_index, repeat = rollout
        with self.database.transaction() as connection:
            end, through = self.call_fill_state(connection, lock=True)
            if through < end:
                return
            connection.execute(
                delete(table).where(
                    table.c.owner == owner,
                    table.c.scenario == scenario,
                    table.c.evaluation_id == evaluation_id,
                    table.c.task_index == task_index,
                    table.c.repeat == repeat,
                )
            )
            rows = [
                {
                    "owner": owner,
                    "scenario": scenario,
                    "evaluation_id": evaluation_id,
                    "task_index": task_index,
                    "repeat": repeat,
                    "attempt": attempt,
                    "caller": caller,
                    **{name: getattr(found, field) for name, field in CALL_TOTAL_COLUMNS},
                }
                for (attempt, caller), found in sorted(totals.items())
            ]
            if rows:
                connection.execute(insert(table), rows)

    def counted_metadata(
        self, connection: Connection, records: Sequence[tuple[int, Mapping[str, Any]]]
    ) -> list[Mapping[str, Any]]:
        """Return metadata for records that ``data_evaluation_call_total`` counts, locking the fill row once."""
        if not records:
            return []
        end, through = self.call_fill_state(connection, lock=True)
        return [metadata for sequence, metadata in records if sequence <= through or sequence > end]

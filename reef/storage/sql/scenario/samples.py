"""The training state of a scenario in its record database, for each SQL backend (RFC #1140).

The consumed record table is in the same database as the commits. The train counts have no table: each training
commit lists the samples that it consumed, and ``SQLTrainingState`` counts them from the commit table. The adapters
build the stage record table with :func:`stage_record_table` and supply their namespace.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from threading import Lock

from sqlalchemy import BigInteger, Column, ForeignKey, Index, Integer, MetaData, String, Table, Text, select

from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.samples import CONSUMED_SAMPLE_PREFIX, TrainingState
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.tables import ScopedTable


def scoped_table(name: str, metadata: MetaData, columns: tuple[Column, ...], foreign_key: str | None) -> Table:
    """The table ``name`` of ``columns``; ``foreign_key`` adds the ``storage_id`` column of a PostgreSQL store
    generation to its primary key."""
    if foreign_key is None:
        return Table(name, metadata, *columns)
    return Table(name, metadata, Column("storage_id", String(32), ForeignKey(foreign_key), primary_key=True), *columns)


def stage_record_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the ``stage_record`` table in ``metadata``: the records that the trainers of an older Reef consumed.

    A row ``(trainer, agent_record_id)`` says that ``trainer`` turned the record into samples, or ended it with them.
    No trainer writes a row now.
    """
    columns = (Column("trainer", Text, primary_key=True), Column("agent_record_id", Text, primary_key=True))
    return scoped_table("stage_record", metadata, columns, foreign_key)


def stage_record_log_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the ``stage_record_log`` side table: the order in which an older Reef wrote the
    rows of ``stage_record``. Nothing reads or writes it now."""
    sequence_type = BigInteger().with_variant(Integer, "sqlite")
    columns: list[Column | Index] = [Column("sequence", sequence_type, primary_key=True, autoincrement=True)]
    if foreign_key is not None:
        columns.append(Column("storage_id", String(32), ForeignKey(foreign_key), nullable=False))
    columns.extend(
        (
            Column("trainer", Text, nullable=False),
            Column("agent_record_id", Text, nullable=False),
        )
    )
    index_columns = ("storage_id", "trainer", "sequence") if foreign_key is not None else ("trainer", "sequence")
    columns.append(Index("ix_stage_record_log_trainer_sequence", *index_columns))
    return Table("stage_record_log", metadata, *columns)


class SQLTrainingState(TrainingState):
    """The training state of one scenario in its record database.

    Values: ``commits`` is the commit table and ``consumed`` the stage record table, both in the namespace of the
    scenario. ``counts`` holds, for each sample ID, the number of commits of each trainer that list the sample
    (``consumed_sample_id``), over the commits up to ``read_commit_number``; the trainer of a commit is its ``component``,
    or ``""`` when it names none.
    Purpose: a SQL scenario database makes it in ``training_state()``; ``SampleStore`` reads it. ``train_counts``
    reads the commits after ``read_commit_number`` first, so the counts follow the commit history with no table of their own.
    """

    def __init__(
        self,
        database: SQLScenarioDatabase,
        commits: ScopedTable,
        consumed: ScopedTable,
    ) -> None:
        self.database = database
        self.commits = commits
        self.consumed = consumed
        self.counts: dict[str, dict[str, int]] = {}
        self.read_commit_number = 0
        self.lock = Lock()

    def train_counts(self, sample_ids: Sequence[str]) -> dict[str, dict[str, int]]:
        if not sample_ids:
            return {}
        table = self.commits.table
        with self.lock:
            with self.database._transaction(write=False) as connection:
                rows = connection.execute(
                    select(table.c.commit_number, table.c.commit_json)
                    .where(self.commits.condition(), table.c.commit_number > self.read_commit_number)
                    .order_by(table.c.commit_number)
                ).all()
            for commit_number, commit_json in rows:
                raw = json.loads(commit_json)
                if (
                    isinstance(raw, dict)
                    and isinstance(raw.get("record_progress"), dict)
                    and isinstance(raw["record_progress"].get("consumed_ids"), list)
                    and all(isinstance(item, str) for item in raw["record_progress"]["consumed_ids"])
                    and (raw.get("component") is None or isinstance(raw.get("component"), str))
                ):
                    trainer = raw.get("component") or ""
                    consumed_ids = raw["record_progress"]["consumed_ids"]
                else:
                    record = CommitRecord.from_dict(raw)
                    trainer = record.component or ""
                    consumed_ids = record.consumed_ids
                for consumed in consumed_ids:
                    if isinstance(consumed, str) and consumed.startswith(CONSUMED_SAMPLE_PREFIX):
                        by_trainer = self.counts.setdefault(consumed.removeprefix(CONSUMED_SAMPLE_PREFIX), {})
                        by_trainer[trainer] = by_trainer.get(trainer, 0) + 1
                self.read_commit_number = commit_number
            return {sample_id: dict(self.counts[sample_id]) for sample_id in sample_ids if sample_id in self.counts}

    def consumed_record_ids(self, trainer: str) -> frozenset[str]:
        table = self.consumed.table
        with self.database._transaction(write=False) as connection:
            return frozenset(
                connection.execute(
                    select(table.c.agent_record_id).where(self.consumed.condition(), table.c.trainer == trainer)
                ).scalars()
            )


__all__ = ["SQLTrainingState", "stage_record_log_table", "stage_record_table"]

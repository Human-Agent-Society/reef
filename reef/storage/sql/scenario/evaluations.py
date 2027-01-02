"""The evaluation store in the record database of a scenario, for each SQL backend.

The artifact evaluation table is in the same database as the commits. Each
database operation uses one transaction of the scenario database. The adapters build
the table with :func:`evaluation_table` and supply their namespace.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Literal

from sqlalchemy import (
    BigInteger,
    Column,
    ColumnElement,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    Select,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    or_,
    select,
    text,
)
from sqlalchemy.engine import RowMapping
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from reef.core.errors import ServiceUnavailableError
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.protocol.base import JsonValue, failure_text
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.evaluations import (
    AcceptedStart,
    EvaluationKey,
    EvaluationPosition,
    EvaluationRecipeCall,
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationState,
    EvaluationStateConflictError,
    KeyedEvaluationStore,
    StoredEvaluation,
)
from reef.storage.sql.scenario.database import SQLScenarioDatabase
from reef.storage.sql.tables import ScopedTable, batches


def active_task_digests(table: Table, digests: Table, *, finished_since: float) -> Select[Any]:
    """Match the work sweeper's inclusive cutoff, including deferred rollouts and retryable ends."""
    return (
        select(digests.c.task_digests_json)
        .join(table, table.c.sequence == digests.c.sequence)
        .where(table.c.finished_at.is_(None) | (table.c.finished_at >= finished_since))
    )


def evaluation_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the ``artifact_evaluation`` table in ``metadata``.

    If ``foreign_key`` names a column, the table also has the column
    ``storage_id``, which refers to it. The adapter then gives ``storage_id``
    in ``ScopedTable.scope``. Evaluation IDs are unique in each namespace.
    """
    columns = (
        Column("evaluation_id", Text, nullable=False),
        Column("owner", Text, nullable=False),
        Column("request_json", Text, nullable=False),
        Column("state", String(16), nullable=False),
        Column("created_at", Float(53), nullable=False),
        Column("finished_at", Float(53)),
        Column("result_json", Text),
        Column("error", Text),
    )
    if foreign_key is None:
        return Table(
            "artifact_evaluation",
            metadata,
            Column("sequence", Integer, primary_key=True),
            *columns,
            UniqueConstraint("evaluation_id"),
            Index("artifact_evaluation_created_seq", "created_at", "sequence"),
            Index("artifact_evaluation_state_created_seq", "state", "created_at", "sequence"),
            sqlite_autoincrement=True,
        )
    return Table(
        "artifact_evaluation",
        metadata,
        Column("sequence", BigInteger, Identity(), primary_key=True),
        Column("storage_id", String(32), ForeignKey(foreign_key), nullable=False),
        *columns,
        UniqueConstraint("storage_id", "evaluation_id"),
        Index("artifact_evaluation_storage_created", "storage_id", "created_at"),
        Index("artifact_evaluation_storage_created_seq", "storage_id", "created_at", "sequence"),
        Index("artifact_evaluation_storage_state_created_seq", "storage_id", "state", "created_at", "sequence"),
    )


def evaluation_detail_table(metadata: MetaData, name: str, *columns: Column[Any]) -> Table:
    """One row per evaluation when present, removed with that evaluation."""
    return Table(
        name,
        metadata,
        Column(
            "sequence", BigInteger, ForeignKey("artifact_evaluation.sequence", ondelete="CASCADE"), primary_key=True
        ),
        *columns,
    )


def evaluation_digest_table(metadata: MetaData) -> Table:
    """The optional task digests of an evaluation, kept outside its list row."""
    return evaluation_detail_table(
        metadata, "artifact_evaluation_digest", Column("task_digests_json", Text, nullable=False)
    )


def evaluation_recipe_call_table(metadata: MetaData) -> Table:
    """The recipe call that started an evaluation, kept outside its list row. An evaluation that a client or the
    automatic evaluation started has no row. A new table needs no new schema version: each open creates it."""
    return evaluation_detail_table(
        metadata,
        "artifact_evaluation_recipe_call",
        Column("trainer", Text, nullable=False),
        Column("call_id", Text, nullable=False),
    )


def evaluation_model_table(metadata: MetaData) -> Table:
    """The artifact whose weights the scenario served when an evaluation of the served model started
    (``StoredEvaluation.served_artifact_id``), kept outside its list row. An evaluation without one has no row. A new
    table needs no new schema version: each open creates it, and an older Reef reads the evaluation without it."""
    return evaluation_detail_table(
        metadata, "artifact_evaluation_model", Column("served_artifact_id", Text, nullable=False)
    )


def evaluation_labels_table(metadata: MetaData) -> Table:
    """The labels that the caller of an evaluation's start gave (``StoredEvaluation.labels``), kept outside its list
    row: ``labels_json`` is a JSON object of strings. An evaluation without labels has no row. A new table needs no new
    schema version: each open creates it, and an older Reef reads the evaluation without its labels."""
    return evaluation_detail_table(metadata, "artifact_evaluation_labels", Column("labels_json", Text, nullable=False))


def evaluation_stop_reason_table(metadata: MetaData) -> Table:
    """Why Reef stopped a failed evaluation (``EVALUATION_STOP_REASONS``), kept outside its list row. An evaluation
    with no such reason has no row. ``finished_at`` and ``error`` identify the end that the reason belongs to: a row
    counts only while the evaluation has both. An older Reef that reopens and ends the evaluation again leaves the
    row. If that end has another error, the row does not count, even at the same time. If it has the same error,
    the error gives the same reason as the row (``evaluation_stop_reason``). So a row that an older Reef left never
    changes what a retry or a resume does. A new table needs no new schema version: each open creates it."""
    return evaluation_detail_table(
        metadata,
        "artifact_evaluation_stop_reason",
        Column("finished_at", Float(53), nullable=False),
        Column("error", Text, nullable=False),
        Column("stop_reason", String(32), nullable=False),
    )


def evaluation_pending_activation_table(metadata: MetaData) -> Table:
    """Finished evaluations whose artifact activation has not completed yet. ``finished_at`` identifies the end
    that asked for activation: a row counts only while the evaluation is still ``finished`` at that time, so a row
    left by an older Reef after a reopen never activates a stale result. A new table needs no new schema version:
    each open creates it."""
    return evaluation_detail_table(
        metadata, "artifact_evaluation_pending_activation", Column("finished_at", Float(53), nullable=False)
    )


def evaluation_progress_table(metadata: MetaData) -> Table:
    """The progress of an ended evaluation, kept outside its list row: ``progress_json`` is the progress that the
    rollouts gave when the evaluation ended at ``finished_at``, or JSON null for an evaluation without rollouts."""
    return evaluation_detail_table(
        metadata,
        "artifact_evaluation_progress",
        Column("finished_at", Float(53), nullable=False),
        Column("progress_json", Text, nullable=False),
    )


def evaluation_start_table(metadata: MetaData, *, foreign_key: str | None = None) -> Table:
    """Define the start IDs of one scenario or of the stores that share the database."""
    scope = (
        () if foreign_key is None else (Column("storage_id", String(32), ForeignKey(foreign_key), primary_key=True),)
    )
    return Table(
        "artifact_evaluation_start",
        metadata,
        *scope,
        Column("start_id", Text, primary_key=True),
        Column("evaluation_id", Text, nullable=False),
        Column("fingerprint", String(64), nullable=False),
        Column("first_work_json", Text),
        Index("artifact_evaluation_start_evaluation", *(column.name for column in scope), "evaluation_id"),
        Index(
            "artifact_evaluation_start_pending",
            *(column.name for column in scope),
            "start_id",
            sqlite_where=text("first_work_json IS NOT NULL"),
            postgresql_where=text("first_work_json IS NOT NULL"),
        ),
    )


def code_point_id(column: ColumnElement[str], dialect: str) -> ColumnElement[str]:
    """``column``, evaluation IDs, in code point order: PostgreSQL otherwise uses the collation of the database."""
    return column.collate("C") if dialect == "postgresql" else column


def newest_keys_query(
    table: Table, *, limit: int, state: EvaluationState | None, before: EvaluationPosition | None, dialect: str
) -> Select[float, str, float | None]:
    """The values of ``evaluation_key`` for ``EvaluationStore.newest_keys``, over every row of ``table`` that the caller
    adds a condition for."""
    created_at, evaluation_id = table.c.created_at, code_point_id(table.c.evaluation_id, dialect)
    query = (
        select(table.c.created_at, table.c.evaluation_id, table.c.finished_at)
        .order_by(created_at.desc(), evaluation_id.desc())
        .limit(limit)
    )
    if state is not None:
        query = query.where(table.c.state == state)
    if before is not None:
        # The first condition alone bounds the range of the index.
        query = query.where(
            created_at <= before.created_at,
            or_(created_at < before.created_at, evaluation_id < before.evaluation_id),
        )
    return query


def evaluation_key(created_at: float, evaluation_id: str, finished_at: float | None) -> EvaluationKey:
    return EvaluationKey(
        EvaluationPosition(float(created_at), evaluation_id), None if finished_at is None else float(finished_at)
    )


class SQLEvaluationStore(KeyedEvaluationStore):
    """The artifact evaluations of one scenario in its record database.

    Values: ``table`` is the ``artifact_evaluation`` table in the scenario's scope, and ``starts`` the start IDs in
    the same scope. ``digests``, ``progress``, ``recipe_calls``, ``stop_reasons``, ``models`` and ``labels`` are the
    tables that ``evaluation_digest_table``, ``evaluation_progress_table``, ``evaluation_recipe_call_table``,
    ``evaluation_stop_reason_table``, ``evaluation_model_table`` and ``evaluation_labels_table`` define on the same
    metadata. Each has at most one row for an evaluation, keyed by the evaluation's ``sequence``. A row of
    ``stop_reasons`` belongs to one end of the evaluation: the store
    writes it with the ``finished_at`` and the ``error`` of a failure, deletes it at each change of state, and reads
    it only while the evaluation has that ``finished_at`` and that ``error``. So an evaluation that is not failed,
    or that failed at another time or with another error, has no stop reason.

    Purpose: ``SQLiteScenarioDatabase`` and the PostgreSQL scenario database make one with their own tables
    (``evaluation_store``); the evaluation service uses it as a ``KeyedEvaluationStore``.
    """

    def __init__(
        self,
        database: SQLScenarioDatabase,
        table: ScopedTable,
        starts: ScopedTable,
        digests: Table,
        progress: Table,
        recipe_calls: Table,
        stop_reasons: Table,
        pending_activations: Table,
        models: Table,
        labels: Table,
        task_files: TaskFileStore | None = None,
    ) -> None:
        self.task_files = task_files
        self.database = database
        self.table = table
        self.starts = starts
        self.digests = digests
        self.progress = progress
        self.recipe_calls = recipe_calls
        self.stop_reasons = stop_reasons
        self.pending_activations_table = pending_activations
        self.models = models
        self.labels = labels

    def selection(self, *, include_task_digests: bool = True) -> Select[Any]:
        """Select evaluations with their recipe calls, their stop reasons, the artifacts that served and, when
        requested, the digests, keyed by their unique sequence."""
        table, calls, reasons = self.table.table, self.recipe_calls, self.stop_reasons
        selected = (
            select(
                table,
                calls.c.trainer.label("recipe_trainer"),
                calls.c.call_id.label("recipe_call_id"),
                reasons.c.stop_reason,
                self.models.c.served_artifact_id,
                self.labels.c.labels_json,
            )
            .outerjoin(self.labels, self.labels.c.sequence == table.c.sequence)
            .outerjoin(self.models, self.models.c.sequence == table.c.sequence)
            .outerjoin(calls, calls.c.sequence == table.c.sequence)
            .outerjoin(
                reasons,
                and_(
                    reasons.c.sequence == table.c.sequence,
                    reasons.c.finished_at == table.c.finished_at,
                    reasons.c.error == table.c.error,
                ),
            )
        )
        if include_task_digests:
            return selected.add_columns(self.digests.c.task_digests_json).outerjoin(
                self.digests, self.digests.c.sequence == table.c.sequence
            )
        return selected

    def create(
        self,
        *,
        evaluation_id: str,
        owner: str,
        request: ArtifactEvaluationRequest,
        created_at: float,
        state: Literal["queued", "running"] = "running",
        recipe_call: EvaluationRecipeCall | None = None,
        served_artifact_id: str | None = None,
        labels: Mapping[str, str] | None = None,
        start: EvaluationStart | None = None,
    ) -> StoredEvaluation:
        if state not in ("queued", "running"):
            raise ValueError(f"an evaluation is created queued or running, not {state!r}")
        stored = StoredEvaluation(
            evaluation_id,
            owner,
            request,
            state,
            created_at,
            recipe_call=recipe_call,
            served_artifact_id=served_artifact_id,
            labels={} if labels is None else labels,
        )
        table = self.table.table
        pin = self.task_files.publication() if self.task_files is not None and request.task_digests else nullcontext()
        with pin, self.database._transaction(write=True) as connection:
            held = connection.execute(
                select(table.c.sequence).where(self.table.condition(), table.c.evaluation_id == evaluation_id)
            ).scalar_one_or_none()
            if held is not None:
                raise ValueError(f"evaluation {evaluation_id!r} is stored already")
            if start is not None and not self.database._write_if_absent(
                connection,
                self.starts.table,
                {
                    **self.starts.scope,
                    "start_id": start.start_id,
                    "evaluation_id": evaluation_id,
                    "fingerprint": start.fingerprint,
                    "first_work_json": start.first_work_json,
                },
            ):
                raise EvaluationStartConflictError("start_id is already stored")
            sequence = connection.execute(
                table.insert()
                .values(
                    **self.table.scope,
                    evaluation_id=evaluation_id,
                    owner=owner,
                    request_json=json.dumps(
                        request.to_json(include_task_digests=False), ensure_ascii=False, sort_keys=True
                    ),
                    state=state,
                    created_at=created_at,
                )
                .returning(table.c.sequence)
            ).scalar_one()
            if request.task_digests is not None:
                connection.execute(
                    self.digests.insert().values(sequence=sequence, task_digests_json=json.dumps(request.task_digests))
                )
            if recipe_call is not None:
                connection.execute(
                    self.recipe_calls.insert().values(
                        sequence=sequence, trainer=recipe_call.trainer, call_id=recipe_call.call_id
                    )
                )
            if served_artifact_id is not None:
                connection.execute(
                    self.models.insert().values(sequence=sequence, served_artifact_id=served_artifact_id)
                )
            if stored.labels:
                connection.execute(
                    self.labels.insert().values(
                        sequence=sequence, labels_json=json.dumps(dict(stored.labels), ensure_ascii=False)
                    )
                )
        return stored

    def read_started(self, start_id: str, fingerprint: str) -> tuple[StoredEvaluation, str | None] | None:
        table, starts = self.table.table, self.starts.table
        with self.database._transaction(write=False) as connection:
            row = (
                connection.execute(
                    self.selection()
                    .add_columns(starts.c.fingerprint, starts.c.first_work_json)
                    .join_from(table, starts, table.c.evaluation_id == starts.c.evaluation_id)
                    .where(self.table.condition(), self.starts.condition(), starts.c.start_id == start_id)
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            return None
        if row["fingerprint"] != fingerprint:
            raise EvaluationStartConflictError("start_id already names a different evaluation request")
        return stored_evaluation(row), row["first_work_json"]

    def find_start(self, start_id: str) -> AcceptedStart | None:
        table, starts = self.table.table, self.starts.table
        with self.database._transaction(write=False) as connection:
            row = connection.execute(
                select(starts.c.evaluation_id, starts.c.first_work_json.is_not(None).label("pending"))
                .join(table, table.c.evaluation_id == starts.c.evaluation_id)
                .where(self.table.condition(), self.starts.condition(), starts.c.start_id == start_id)
            ).one_or_none()
        return None if row is None else AcceptedStart(start_id, row.evaluation_id, bool(row.pending))

    def start_ids(self, evaluation_ids: Sequence[str]) -> dict[str, str]:
        if not evaluation_ids:
            return {}
        starts = self.starts.table
        found: dict[str, str] = {}
        with self.database._transaction(write=False) as connection:
            for batch in batches(dict.fromkeys(evaluation_ids)):
                rows = connection.execute(
                    select(starts.c.evaluation_id, starts.c.start_id).where(
                        self.starts.condition(), starts.c.evaluation_id.in_(batch)
                    )
                ).all()
                for row in rows:
                    found[row.evaluation_id] = row.start_id
        return found

    def pending_starts(self) -> tuple[tuple[str, str], ...]:
        starts = self.starts.table
        with self.database._transaction(write=False) as connection:
            rows = connection.execute(
                select(starts.c.evaluation_id, starts.c.first_work_json).where(
                    self.starts.condition(), starts.c.first_work_json.is_not(None)
                )
            ).all()
        return tuple((evaluation_id, first_work_json) for evaluation_id, first_work_json in rows)

    def pending_start(self, evaluation_id: str) -> str | None:
        starts = self.starts.table
        with self.database._transaction(write=False) as connection:
            return connection.execute(
                select(starts.c.first_work_json).where(
                    self.starts.condition(), starts.c.evaluation_id == evaluation_id
                )
            ).scalar_one_or_none()

    def complete_start(self, evaluation_id: str) -> None:
        starts = self.starts.table
        with self.database._transaction(write=True) as connection:
            connection.execute(
                starts.update()
                .where(self.starts.condition(), starts.c.evaluation_id == evaluation_id)
                .values(first_work_json=None)
            )

    def begin(self, evaluation_id: str) -> StoredEvaluation:
        return self.move(evaluation_id, ("queued",), state="running", finished_at=None, result_json=None, error=None)

    def finish(
        self,
        evaluation_id: str,
        *,
        result: PolicyEvaluation,
        finished_at: float,
        activation_pending: bool = False,
    ) -> StoredEvaluation:
        if not isinstance(result, PolicyEvaluation):
            raise TypeError("an evaluation finishes with a PolicyEvaluation")
        return self.move(
            evaluation_id,
            ("running",),
            state="finished",
            finished_at=finished_at,
            result_json=json.dumps(result.to_json(), ensure_ascii=False, sort_keys=True),
            error=None,
            activation_pending=activation_pending,
        )

    def fail(
        self, evaluation_id: str, *, error: str, finished_at: float, stop_reason: str | None = None
    ) -> StoredEvaluation:
        error = failure_text(error)
        return self.move(
            evaluation_id,
            ("queued", "running"),
            state="failed",
            finished_at=finished_at,
            result_json=None,
            error=error,
            stop_reason=stop_reason,
        )

    def reopen(self, evaluation_id: str) -> StoredEvaluation:
        with self.task_files.publication() if self.task_files is not None else nullcontext():
            return self.move(
                evaluation_id, ("finished", "failed"), state="running", finished_at=None, result_json=None, error=None
            )

    def limit_rollouts(self, evaluation_id: str, max_concurrent_rollouts: int | None) -> StoredEvaluation:
        table = self.table.table
        with self.database._transaction(write=True) as connection:
            row = (
                connection.execute(
                    self.selection().where(self.table.condition(), table.c.evaluation_id == evaluation_id)
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise EvaluationStateConflictError(f"no evaluation {evaluation_id!r}")
            stored = stored_evaluation(row)
            # ``replace`` checks the new limit as a request checks it.
            request = replace(stored.request, max_concurrent_rollouts=max_concurrent_rollouts)
            request_json = json.dumps(request.to_json(include_task_digests=False), ensure_ascii=False, sort_keys=True)
            connection.execute(
                table.update()
                .where(self.table.condition(), table.c.evaluation_id == evaluation_id)
                .values(request_json=request_json)
            )
        return replace(stored, request=request)

    def move(
        self,
        evaluation_id: str,
        sources: tuple[str, ...],
        *,
        state: str,
        finished_at: float | None,
        result_json: str | None,
        error: str | None,
        stop_reason: str | None = None,
        activation_pending: bool = False,
    ) -> StoredEvaluation:
        """Move an evaluation in one of ``sources`` to ``state`` in one transaction, and return it as stored. The
        evaluation has ``stop_reason`` after the move, and no stop reason for None."""
        table = self.table.table
        with self.database._transaction(write=True) as connection:
            row = (
                connection.execute(
                    self.selection().where(self.table.condition(), table.c.evaluation_id == evaluation_id)
                )
                .mappings()
                .one_or_none()
            )
            if row is None or row["state"] not in sources:
                raise EvaluationStateConflictError(f"evaluation {evaluation_id!r} is not {' or '.join(sources)}")
            moved = {"state": state, "finished_at": finished_at, "result_json": result_json, "error": error}
            # Check the moved row before it is written, so the table never holds an invalid evaluation.
            stored = stored_evaluation({**row, **moved, "stop_reason": stop_reason})
            connection.execute(
                table.update().where(self.table.condition(), table.c.evaluation_id == evaluation_id).values(**moved)
            )
            reasons = self.stop_reasons
            connection.execute(reasons.delete().where(reasons.c.sequence == row["sequence"]))
            pending = self.pending_activations_table
            connection.execute(pending.delete().where(pending.c.sequence == row["sequence"]))
            if activation_pending and state == "finished" and finished_at is not None:
                connection.execute(pending.insert().values(sequence=row["sequence"], finished_at=finished_at))
            if stop_reason is not None:
                connection.execute(
                    reasons.insert().values(
                        sequence=row["sequence"], finished_at=finished_at, error=error, stop_reason=stop_reason
                    )
                )
        return stored

    def read(self, evaluation_id: str) -> StoredEvaluation | None:
        table = self.table.table
        with self.database._transaction(write=False) as connection:
            row = (
                connection.execute(
                    self.selection().where(self.table.condition(), table.c.evaluation_id == evaluation_id)
                )
                .mappings()
                .one_or_none()
            )
        return None if row is None else stored_evaluation(row)

    def newest(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        return self.select_newest(limit, include_task_digests=True)

    def newest_for_list(self, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        return self.select_newest(limit, include_task_digests=False)

    def newest_keys(
        self, *, limit: int = 50, state: EvaluationState | None = None, before: EvaluationPosition | None = None
    ) -> tuple[EvaluationKey, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        with self.database._transaction(write=False) as connection:
            query = newest_keys_query(
                self.table.table, limit=limit, state=state, before=before, dialect=connection.dialect.name
            )
            rows = connection.execute(query.where(self.table.condition())).all()
        return tuple(evaluation_key(created_at, name, finished_at) for created_at, name, finished_at in rows)

    def read_for_list(self, evaluation_ids: Sequence[str]) -> tuple[StoredEvaluation, ...]:
        if not evaluation_ids:
            return ()
        table = self.table.table
        rows: list[RowMapping] = []
        with self.database._transaction(write=False) as connection:
            for batch in batches(dict.fromkeys(evaluation_ids)):
                rows.extend(
                    connection.execute(
                        self.selection(include_task_digests=False).where(
                            self.table.condition(), table.c.evaluation_id.in_(batch)
                        )
                    )
                    .mappings()
                    .all()
                )
        return tuple(stored_evaluation(row) for row in rows)

    def active(self) -> tuple[StoredEvaluation, ...]:
        table = self.table.table
        with self.database._transaction(write=False) as connection:
            rows = (
                connection.execute(
                    self.selection(include_task_digests=False)
                    .where(self.table.condition(), table.c.state.in_(("queued", "running")))
                    .order_by(table.c.created_at.desc(), table.c.sequence.desc())
                )
                .mappings()
                .all()
            )
        return tuple(stored_evaluation(row) for row in rows)

    def ended_progress(self, evaluation_ids: Sequence[str]) -> dict[str, tuple[float, dict[str, JsonValue] | None]]:
        if not evaluation_ids:
            return {}
        table = self.table.table
        found: dict[str, tuple[float, dict[str, JsonValue] | None]] = {}
        try:
            with self.database._transaction(write=False) as connection:
                for batch in batches(dict.fromkeys(evaluation_ids)):
                    rows = connection.execute(
                        select(table.c.evaluation_id, self.progress.c.finished_at, self.progress.c.progress_json)
                        .join(self.progress, self.progress.c.sequence == table.c.sequence)
                        .where(
                            self.table.condition(),
                            table.c.evaluation_id.in_(batch),
                            # A retry or a resume gives the evaluation a new end: the progress of the earlier end is stale.
                            self.progress.c.finished_at == table.c.finished_at,
                        )
                    ).all()
                    for evaluation_id, end, progress_json in rows:
                        found[str(evaluation_id)] = (float(end), json.loads(progress_json))
        except (OperationalError, PoolTimeoutError) as exc:
            raise ServiceUnavailableError("evaluation progress storage is unavailable") from exc
        return found

    def keep_ended_progress(
        self,
        evaluation_id: str,
        finished_at: float,
        progress: Mapping[str, JsonValue] | None,
        *,
        only_if_missing: bool = False,
    ) -> bool:
        table = self.table.table
        try:
            with self.database._transaction(write=True) as connection:
                sequence = connection.execute(
                    select(table.c.sequence)
                    .where(
                        self.table.condition(),
                        table.c.evaluation_id == evaluation_id,
                        table.c.finished_at == finished_at,
                    )
                    .with_for_update()
                ).scalar_one_or_none()
                if sequence is None:
                    return False
                if only_if_missing:
                    previous = connection.execute(
                        select(self.progress.c.finished_at).where(self.progress.c.sequence == sequence)
                    ).scalar_one_or_none()
                    if previous == finished_at:
                        return False
                connection.execute(self.progress.delete().where(self.progress.c.sequence == sequence))
                connection.execute(
                    self.progress.insert().values(
                        sequence=sequence,
                        finished_at=finished_at,
                        progress_json=json.dumps(progress, ensure_ascii=False),
                    )
                )
        except (OperationalError, PoolTimeoutError) as exc:
            raise ServiceUnavailableError("evaluation progress storage is unavailable") from exc
        return True

    def clear_activation_pending(self, evaluation_id: str, finished_at: float | None = None) -> bool:
        pending = self.pending_activations_table
        table = self.table.table
        with self.database._transaction(write=True) as connection:
            sequence = connection.execute(
                select(table.c.sequence).where(self.table.condition(), table.c.evaluation_id == evaluation_id)
            ).scalar_one_or_none()
            if sequence is None:
                return False
            condition = pending.c.sequence == sequence
            if finished_at is not None:
                condition = and_(condition, pending.c.finished_at == finished_at)
            deleted = connection.execute(pending.delete().where(condition))
        return deleted.rowcount > 0

    def pending_activations(self) -> tuple[StoredEvaluation, ...]:
        pending = self.pending_activations_table
        table = self.table.table
        with self.database._transaction(write=False) as connection:
            rows = (
                connection.execute(
                    self.selection()
                    .join(
                        pending,
                        and_(
                            pending.c.sequence == table.c.sequence,
                            pending.c.finished_at == table.c.finished_at,
                        ),
                    )
                    .where(self.table.condition(), table.c.state == "finished")
                    .order_by(pending.c.finished_at.asc(), table.c.sequence.asc())
                )
                .mappings()
                .all()
            )
        return tuple(stored_evaluation(row) for row in rows)

    def select_newest(self, limit: int, *, include_task_digests: bool) -> tuple[StoredEvaluation, ...]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        table = self.table.table
        with self.database._transaction(write=False) as connection:
            rows = (
                connection.execute(
                    self.selection(include_task_digests=include_task_digests)
                    .where(self.table.condition())
                    .order_by(table.c.created_at.desc(), table.c.sequence.desc())
                    .limit(limit)
                )
                .mappings()
                .all()
            )
        return tuple(stored_evaluation(row) for row in rows)


def stored_evaluation(row: RowMapping | Mapping[str, Any]) -> StoredEvaluation:
    """Return the stored evaluation of one table row."""
    result_json = row["result_json"]
    request = json.loads(str(row["request_json"]))
    if (task_digests_json := row.get("task_digests_json")) is not None:
        request["task_digests"] = json.loads(task_digests_json)
    return StoredEvaluation(
        evaluation_id=str(row["evaluation_id"]),
        owner=str(row["owner"]),
        request=ArtifactEvaluationRequest.from_json(request),
        state=row["state"],
        created_at=float(row["created_at"]),
        finished_at=None if row["finished_at"] is None else float(row["finished_at"]),
        result=None if result_json is None else PolicyEvaluation.from_json(json.loads(str(result_json))),
        error=None if row["error"] is None else str(row["error"]),
        recipe_call=(
            None
            if row["recipe_call_id"] is None
            else EvaluationRecipeCall(str(row["recipe_trainer"]), str(row["recipe_call_id"]))
        ),
        stop_reason=None if row.get("stop_reason") is None else str(row["stop_reason"]),
        served_artifact_id=None if row.get("served_artifact_id") is None else str(row["served_artifact_id"]),
        labels={} if row.get("labels_json") is None else json.loads(str(row["labels_json"])),
    )


__all__ = [
    "SQLEvaluationStore",
    "evaluation_digest_table",
    "evaluation_key",
    "evaluation_labels_table",
    "evaluation_model_table",
    "evaluation_pending_activation_table",
    "evaluation_progress_table",
    "evaluation_recipe_call_table",
    "evaluation_start_table",
    "evaluation_stop_reason_table",
    "evaluation_table",
    "newest_keys_query",
    "stored_evaluation",
]

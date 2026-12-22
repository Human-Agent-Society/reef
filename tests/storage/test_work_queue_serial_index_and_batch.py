"""Tests for the partial active-serial work_item index and batched rollout appends."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import sqlalchemy
from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.evaluation_progress import rollout_work
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.recipe.base import Recipe
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EvaluationRollout
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase


def _index_names(db: SQLiteCoordinationDatabase) -> set[str]:
    with db.read() as connection:
        inspector = sqlalchemy.inspect(connection)
        return {str(index["name"]) for index in inspector.get_indexes("work_item")}


def test_work_item_active_by_serial_index_exists_on_fresh_and_upgraded_sqlite(tmp_path: Path) -> None:
    with closing(SQLiteCoordinationDatabase(tmp_path)) as db:
        assert "work_item_active_by_serial" in _index_names(db)
        with db.connection(write=True) as connection:
            connection.exec_driver_sql("DROP INDEX work_item_active_by_serial")
        assert "work_item_active_by_serial" not in _index_names(db)
        with db.connection(write=True) as connection:
            db.create(connection, db.tables.work_item.metadata)
        assert "work_item_active_by_serial" in _index_names(db)


def test_settle_batches_multiple_rollout_appends(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = ArtifactEvaluations(dispatcher).results
    request = ArtifactEvaluationRequest(
        "a1",
        "weights",
        harness={"name": "terminus-2"},
        task_names=("t0", "t1", "t2"),
        rollouts_per_task=1,
    )
    with dispatcher.lifecycle.access.locked("s") as current:
        current.store.evaluations.create(evaluation_id="e1", owner="u", request=request, created_at=1.0)
    first = EvaluationRollout(
        scenario="s",
        evaluation_id="e1",
        artifact_id="a1",
        component="weights",
        task_index=0,
        task_name="t0",
        repeat=0,
        model=PolicyModel("m"),
        agent={"name": "terminus-2"},
        sandbox="docker",
        selection={},
    )
    dispatcher.coordination.work_queue.append(rollout_work(first))
    queue = dispatcher.coordination.work_queue
    append_many_calls: list[int] = []
    original_append_many = queue.append_many

    def tracked_append_many(items):
        append_many_calls.append(len(items))
        return original_append_many(items)

    with patch.object(queue, "append_many", side_effect=tracked_append_many):
        results.settle("s", "e1")

    assert append_many_calls == [2]
    items = results.reads.rollouts("e1", "s", payload=False)
    assert len(items) == 3


def test_take_predecessor_subquery_uses_work_item_active_by_serial_index(tmp_path: Path) -> None:
    with closing(SQLiteCoordinationDatabase(tmp_path)) as db:
        item = db.tables.work_item
        earlier = item.alias("earlier")
        blocked = sqlalchemy.exists(
            sqlalchemy.select(earlier.c.item_id).where(
                earlier.c.queue == item.c.queue,
                earlier.c.serial_key == item.c.serial_key,
                earlier.c.serial_key.is_not(None),
                earlier.c.created_sequence < item.c.created_sequence,
                sqlalchemy.literal_column("earlier.state IN ('queued', 'assigned', 'running')"),
            )
        )
        query = (
            sqlalchemy.select(item.c.item_id)
            .where(
                item.c.queue == "jobs",
                item.c.state == "queued",
                sqlalchemy.not_(sqlalchemy.and_(item.c.serial_key.is_not(None), blocked)),
            )
            .limit(1)
        )
        with db.read() as connection:
            compiled = query.compile(dialect=connection.dialect)
            params = tuple(compiled.params[name] for name in (compiled.positiontup or ()))
            plan_rows = connection.exec_driver_sql("EXPLAIN QUERY PLAN " + str(compiled), params).fetchall()
        plan_text = "\n".join(str(row) for row in plan_rows)
        assert "work_item_active_by_serial" in plan_text
        assert "queue=? AND serial_key=? AND created_sequence<?" in plan_text

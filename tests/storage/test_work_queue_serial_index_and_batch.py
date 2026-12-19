"""Tests for the partial active-serial work_item index and batched rollout appends."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import sqlalchemy
from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.operations.evaluation_results import EvaluationResults, rollout_work
from reef.control.recipe import Recipe
from reef.core.evaluation import ArtifactEvaluationRequest, PolicyModel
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


def test_settle_batches_multiple_rollout_appends(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    dispatcher.create_scenario("s")
    results = EvaluationResults(dispatcher)
    request = ArtifactEvaluationRequest(
        "a1",
        "weights",
        harness={"name": "terminus-2"},
        task_names=("t0", "t1", "t2"),
        rollouts_per_task=1,
    )
    with dispatcher.locked_scenario("s") as current:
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
    dispatcher.queue.append(rollout_work(first))
    queue = dispatcher.queue
    append_many_calls: list[int] = []
    original_append_many = queue.append_many

    def tracked_append_many(items):
        append_many_calls.append(len(items))
        return original_append_many(items)

    with patch.object(queue, "append_many", side_effect=tracked_append_many):
        results.settle("s", "e1")

    assert append_many_calls == [2]
    items = results.rollouts("e1", "s", payload=False)
    assert len(items) == 3

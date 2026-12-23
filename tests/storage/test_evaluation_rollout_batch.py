"""Settling an evaluation appends its missing rollouts in one batch."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import assemble_evaluations
from reef.control.evaluation_progress import rollout_work
from reef.control.recipe.base import Recipe
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EvaluationRollout


def test_settle_batches_multiple_rollout_appends(dispatcher_stack, tmp_path: Path) -> None:
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, Recipe(), live=served_weights_live(StubInferenceRuntime()))
    )
    dispatcher.lifecycle.create_scenario("s")
    results = assemble_evaluations(dispatcher).results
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

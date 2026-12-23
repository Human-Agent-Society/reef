"""``ScenarioReads``: a process outside the control service reads the owner and the evaluations of a scenario."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from reef.assembly import ScenarioReads, ServiceSettings, open_coordination
from reef.plugins.data_store import evaluation_call_item
from reef.plugins.evaluation import ArtifactEvaluationRequest, EvaluationReads, PolicyModel
from reef.plugins.work_queue import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationRollout,
)
from reef.storage.data.queries import ItemFilter
from reef.testing.samples import scenario_samples
from reef.testing.scenarios import scenario_session


def settings(tmp_path: Path) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_repository=str(tmp_path / "artifacts.git"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
    )


@pytest.mark.unit
def test_a_scenario_reads_its_owner_and_its_stored_evaluations(tmp_path: Path) -> None:
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest("artifact-1", "weights", {"name": "native"}, task_names=("task",))
    with scenario_session(deployment, "math", owner="acme") as session:
        session.evaluations.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
        session.evaluations.fail("e1", error="failed", finished_at=2)
    reads = ScenarioReads.open(deployment)
    try:
        assert reads.scenario_owner("math") == "acme"
        # A scenario without settings is its own owner.
        assert reads.scenario_owner("other") == "other"
        stored = reads.evaluation("math", "e1")
        assert stored is not None and (stored.state, stored.request.artifact_id) == ("failed", "artifact-1")
        assert reads.evaluation("math", "missing") is None
        # A status query leaves older terminal rows unchanged.
        with closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination:
            reader = EvaluationReads(reads, coordination.work_queue, reads.data)

            assert reader.status_json("math", [stored])[0]["progress"] is None
            assert reader.summaries_json("math")[0]["progress"] is None
            with reads.evaluation_store("math") as evaluations:
                assert evaluations.ended_progress(["e1"]) == {}
            # A later settlement must take precedence over the earlier queue fallback.
            with scenario_session(deployment, "math", owner="acme") as session:
                assert session.evaluations.keep_ended_progress("e1", 2, {"total": 1, "scored": 0, "benchmarks": []})
            assert reader.status_json("math", [stored])[0]["progress"]["total"] == 1
            assert reader.summaries_json("math")[0]["progress"]["total"] == 1
        # The data store keeps the items of the owner; the scenario has none yet.
        assert list(reads.data.query("acme", ItemFilter(kind="record", scenario="math"))) == []
        assert list(scenario_samples(reads.data, "acme", "math").read([])) == []
    finally:
        reads.close()


@pytest.mark.integration
def test_standalone_reader_exports_stored_trajectory_after_reopen(tmp_path: Path) -> None:
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest("a", "weights", {"name": "native"}, task_names=("add",))
    with scenario_session(deployment, "math", owner="acme") as session:
        session.evaluations.create(evaluation_id="eval", request=request, owner="worker", created_at=1)
    rollout = EvaluationRollout(
        "math", "eval", "a", "weights", 0, "add", 0, PolicyModel("m"), {"name": "native"}, "docker", {}
    )
    call = EvaluationCall(
        EvaluationCallSummary(0, 0, 1, 0, "/v1/chat/completions", 200, 2.0, 0.5, None, None, "stop", 0),
        {"model": "m", "messages": [{"role": "user", "content": "Add one"}]},
        {"choices": [{"message": {"role": "assistant", "content": "Two"}, "finish_reason": "stop"}]},
    )
    with closing(ScenarioReads.open(deployment)) as writer:
        writer.data.create("acme", [evaluation_call_item("math", "a", "eval", call)])
    with (
        closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination,
        closing(ScenarioReads.open(deployment)) as source,
    ):
        queue = coordination.work_queue
        kind = EVALUATION_ROLLOUT_KIND_CONTRACT
        queue.append(kind.new_work(EVALUATIONS_QUEUE, rollout.item_id(), "math", kind.kind, rollout))
        reader = EvaluationReads(source, queue, source.data)
        assert reader.trajectories_json("math", "missing", 0, 0) is None
        (trajectory,) = reader.trajectories_json("math", "eval", 0, 0)
        assert trajectory["extra"]["reef"]["records"][0]["agent_record_id"] == "eval:0:0:1:0"


@pytest.mark.unit
def test_status_does_not_mix_progress_from_two_ends_of_an_evaluation(tmp_path: Path) -> None:
    deployment = settings(tmp_path)
    request = ArtifactEvaluationRequest("artifact-1", "weights", {"name": "native"}, task_names=("task",))
    with scenario_session(deployment, "math", owner="acme") as session:
        store = session.evaluations
        store.create(evaluation_id="e1", request=request, owner="worker", created_at=1)
        first = store.fail("e1", error="first", finished_at=2)
        store.reopen("e1")
        second = store.fail("e1", error="second", finished_at=3)
        assert store.keep_ended_progress("e1", 3, {"total": 1, "scored": 0, "benchmarks": []})

    with (
        closing(
            open_coordination("sqlite", agent_record_dir=deployment.agent_record_dir, record_database_url=None)
        ) as coordination,
        closing(ScenarioReads.open(deployment)) as reads,
    ):
        reader = EvaluationReads(reads, coordination.work_queue, reads.data)
        assert reader.status_json("math", [first])[0]["progress"] is None
        assert reader.status_json("math", [second])[0]["progress"]["total"] == 1

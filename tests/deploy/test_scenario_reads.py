"""``ScenarioReads``: a process outside the control service reads the owner and the evaluations of a scenario."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.assembly import ScenarioReads, ServiceSettings
from reef.plugins.evaluation import ArtifactEvaluationRequest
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
        assert reads.owner("math") == "acme"
        # A scenario without settings is its own owner.
        assert reads.owner("other") == "other"
        stored = reads.evaluation("math", "e1")
        assert stored is not None and (stored.state, stored.request.artifact_id) == ("failed", "artifact-1")
        assert reads.evaluation("math", "missing") is None
        # The data store keeps the items of the owner; the scenario has none yet.
        assert list(reads.data.query("acme", kind="record", scenario="math")) == []
        assert list(scenario_samples(reads.data, "acme", "math").read([])) == []
    finally:
        reads.close()

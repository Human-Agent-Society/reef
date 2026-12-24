"""A job plan names the stored samples of one job, with a group and a patch for each."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.support.trajectories import recorded_trajectory

from reef.control.recipe.interface.plan import JobPlan, JobPlanEntry, SamplePatch


@pytest.mark.unit
def test_a_job_plan_names_each_sample_once_and_a_patch_replaces_a_trajectory_alone():
    with pytest.raises(ValueError, match="names each sample once"):
        JobPlan((JobPlanEntry("sample-1"), JobPlanEntry("sample-1")))
    with pytest.raises(ValueError, match="no sample of an entry"):
        JobPlan((JobPlanEntry("sample-1"),), left_out=("sample-1",))
    with pytest.raises(ValueError, match="sets nothing else in it"):
        SamplePatch({"reward": 1.0}, trajectory={"steps": []})


@pytest.mark.unit
def test_a_plan_writes_the_job_data_of_the_stored_samples_with_their_groups_and_patches():
    first = recorded_trajectory("call-1", {}, 1.0)
    second = recorded_trajectory("call-2", {}, 0.0)
    plan = JobPlan(
        (
            JobPlanEntry("b", patch=SamplePatch({"reward": 0.5}, ("call-9",))),
            JobPlanEntry("a", group="job-group"),
        )
    )
    data = plan.job_data({"a": first, "b": second}, {"a": None, "b": "stored-group"}, "demo:data:1")
    assert data.data_id == "demo:data:1"
    assert data.samples[0].metadata["reward"] == 0.5
    assert data.samples[0].source_agent_record_ids == ("call-9",)
    assert data.samples[0].group_id == "stored-group"
    assert data.samples[1] == replace(first, group_id="job-group")

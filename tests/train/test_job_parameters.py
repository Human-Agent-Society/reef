"""The parameters of a job: its request's own ones, over the training component's defaults.

The defaults stay out of the job's ID (``reef.control.trainers.job_loop.JobLoop.submit``).
"""

from __future__ import annotations

from tests.support.job_data import submit_data
from tests.support.runtime_stubs import StubTrainingComponent

from reef.control.trainers.job_loop import JobLoop, JobLoopState
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData

TRAJECTORY = TrajectorySample({"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]})


def test_the_components_defaults_go_under_a_submitted_jobs_parameters() -> None:
    component = StubTrainingComponent(job_defaults={"batch_size": 4, "learning_rate": 0.001})
    state = JobLoopState("w0")
    data = JobData("s:1", (TRAJECTORY,), request=TrainingRequest("fit", "", "", id="r1"))
    requested = {"objective": "sft", "learning_rate": 0.01}
    submit_data(JobLoop(component, scenario="s"), state, data, requested)
    job = component.submitted[0]
    # The request's learning rate wins; the batch size fills what they leave out.
    assert job.parameters == {"objective": "sft", "learning_rate": 0.01, "batch_size": 4}

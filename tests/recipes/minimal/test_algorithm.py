"""An algorithm of one's own, tested without a model: the test gives ``prepare_job`` two scored runs. The page "Write
an algorithm" (``docs/developer-guide/write-an-algorithm.rst``) shows this module."""

from collections.abc import Mapping
from typing import Any

import pytest

from reef.core.trajectory.atif import make_trajectory, trajectory_reward
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.protocol.training import JobData, trajectories
from reef.train.objectives import TrainingSignal
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss


class ScoredRuns(ImportanceSamplingLoss):
    """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

    name = "scored"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        # The state is what the job before returned: here the count of the jobs.
        jobs = int(state.get("jobs", 0)) + 1
        # One advantage for each trajectory of the job, in the order of the job's data.
        advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
        return TrainingSignal(
            action="train", next_algorithm_state={"jobs": jobs}, metrics={"jobs": jobs}, advantages=advantages
        )


def scored_run(question: str, answer: str, score: float) -> TrajectorySample:
    """The trajectory of a run with one model call, whose report gave ``score``."""
    messages = [{"role": "user", "content": question}]
    response = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
    payload = {"messages": messages, "response": response}
    call = AgentRecord.create(scenario="demo", request_type=RequestType.INFERENCE, payload=payload)
    return make_trajectory([call], score)


@pytest.mark.integration
def test_each_run_trains_with_its_score_as_the_advantage():
    data = JobData("demo:request:1", (scored_run("2 + 2?", "5", 0.5), scored_run("3 + 3?", "6", 1.0)))

    first = ScoredRuns().prepare_job(data, {})
    assert first.action == "train"
    assert first.advantages == (0.5, 1.0)

    # The next job gets the state that this one returned.
    second = ScoredRuns().prepare_job(data, first.next_algorithm_state)
    assert second.next_algorithm_state == {"jobs": 2}

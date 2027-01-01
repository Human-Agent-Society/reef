"""An algorithm of one's own, tested without a model: the test gives ``prepare_job`` two scored runs. The page "Write
an algorithm" (``docs/developer-guide/write-an-algorithm.rst``) shows this module."""

from collections.abc import Mapping
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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


@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.integers(-100, 100), min_size=1, max_size=15))
@example([50, 100])
def test_job_advantages_follow_score_order_while_only_the_job_index_advances(points):
    scores = tuple(value / 100 for value in points)
    state = {}
    for index, order in enumerate((scores, scores[::-1], scores), 1):
        data = JobData(
            f"demo:request:{index}",
            tuple(scored_run(f"question {i}", "answer", score) for i, score in enumerate(order)),
        )
        prepared = ScoredRuns().prepare_job(data, state)
        assert prepared.action == "train"
        assert prepared.advantages == order
        assert prepared.next_algorithm_state == {"jobs": index}
        state = prepared.next_algorithm_state

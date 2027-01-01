"""The ``sft`` algorithm on a job of uploaded trajectories: the training signal and Slime's wire payload."""

from __future__ import annotations

import pytest
from tests.support.chat_templates import CharTemplate
from tests.support.request_training import atif

from reef.core.trajectory.rendering import rendered_job_data
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.sft import SftAlgorithm
from reef.train.slime_backend.preparation import prepare_slime_job, to_slime_rollout_data
from reef.train.step_scheduling import StepScheduling


ANSWER = "100 C"


def rendered_job() -> JobData:
    """A job of one uploaded trajectory with one reply, as the training component renders it."""
    document = atif("Boil?")
    document["steps"].append({"step_id": 2, "source": "agent", "message": ANSWER})
    rendered, left_out = rendered_job_data(JobData("s:request:r1", (TrajectorySample(document),)), CharTemplate())
    assert left_out == ()
    return rendered


@pytest.mark.integration
def test_sft_repeats_rendered_targets_but_advances_objective_state_once_per_job():
    family = resolve_loss_family("sft")
    assert isinstance(family, SftAlgorithm) and family.loss_type == "sft_loss"
    assert type(resolve_objective("sft")) is SftAlgorithm
    state = {"steps": 2}
    for epochs in (1, 3, 2):
        scheduling = StepScheduling(epochs=epochs)
        family.validate_scheduling(scheduling)
        job = rendered_job()
        signal = family.prepare_job(job, state)
        next_step = state["steps"] + 1
        assert (signal.action, signal.advantages) == ("train", None)
        assert signal.metrics == {"steps": next_step, "samples": 1}
        prepared = prepare_slime_job(job, "sft", state, scheduling, step_size=1)
        assert prepared.next_algorithm_state == signal.next_algorithm_state == {"steps": next_step}
        state = prepared.next_algorithm_state
        payload = prepared.payload
        assert payload is not None and payload["loss"] == "sft" and "advantages" not in payload
        data = to_slime_rollout_data(payload, family)
        assert data["rollout_ids"] == list(range(epochs))
        assert data["response_lengths"] == [len(ANSWER)] * epochs
        assert data["loss_masks"] == [[1] * len(ANSWER)] * epochs
        assert "rollout_log_probs" not in data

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
def test_algorithm_trains_every_batch_without_advantages_and_allows_several_epochs() -> None:
    signal = SftAlgorithm().prepare_job(rendered_job(), {"steps": 2})

    assert (signal.action, signal.next_algorithm_state, signal.advantages) == ("train", {"steps": 3}, None)
    assert signal.metrics == {"steps": 3, "samples": 1}
    SftAlgorithm().validate_scheduling(StepScheduling(epochs=3))
    # Another recipe selects the algorithm for a job by its name.
    assert type(resolve_objective("sft")) is SftAlgorithm


@pytest.mark.integration
def test_slime_payload_trains_the_target_tokens_without_log_probs() -> None:
    payload = prepare_slime_job(
        rendered_job(),
        "sft",
        {},
        StepScheduling(),
        step_size=1,
    ).payload

    assert payload is not None
    assert payload["loss"] == "sft"
    assert "advantages" not in payload
    data = to_slime_rollout_data(payload, resolve_loss_family("sft"))
    target_length = len(ANSWER)
    assert data["response_lengths"] == [target_length]
    assert data["loss_masks"] == [[1] * target_length]
    assert "rollout_log_probs" not in data
    family = resolve_loss_family("sft")
    assert isinstance(family, SftAlgorithm)
    assert family.loss_type == "sft_loss"

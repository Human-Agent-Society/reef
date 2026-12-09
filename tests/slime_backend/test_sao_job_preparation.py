"""The built-in ``sao`` algorithm on Slime: its resolution by name, and the payload of an SAO job.

Everything here is torch and Ray free. The worker functions are covered by the parity tests, and the runner by
``test_sao_slime_component.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.support.trajectories import policy_trajectory

from reef.train.slime_backend.data_builder import to_slime_rollout_data
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family
from reef.train.slime_backend.objectives.sao.algorithm import SaoAlgorithm
from reef.train.slime_backend.reef_adapters.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling
from reef.train.types import JobData

#: The built-in name of the SAO algorithm on Slime: each job's objective, and the workers' loss family.
SAO = "sao"


def sao_job(**training: Any) -> JobData:
    """Job data of one SAO sample with the tensors that the training component trains; ``training`` replaces some."""
    sample = policy_trajectory("i1", (5, 1, 2, 3), (1, 1, 1), (-0.1, -0.2, -0.3), 1.0, action_mask=(1, 1, 1))
    return JobData("math:data:1", (sample.with_training(**training),))


@pytest.mark.unit
def test_sao_resolves_as_a_built_in_algorithm_of_slime() -> None:
    assert BUILTIN_ALGORITHMS[SAO] == "reef.train.slime_backend.objectives.sao.algorithm:SaoAlgorithm"
    algorithm = resolve_objective(SAO)
    assert type(algorithm) is SaoAlgorithm
    # The driver and the workers name the family by its built-in name, not by a reference.
    assert loss_family_reference(algorithm) == SAO
    assert type(resolve_loss_family(SAO)) is SaoAlgorithm
    worker = "reef.train.slime_backend.objectives.sao.worker"
    assert algorithm.worker_functions() == {
        "token_advantages": f"{worker}:sao_advantages",
        "token_loss": f"{worker}:sao_loss",
    }


@pytest.mark.unit
def test_backend_keeps_an_explicit_observation_boundary_and_defaults_the_action_mask_to_the_loss_mask() -> None:
    # Response tokens: action, observation, action. loss_mask trains only the action tokens.
    explicit = prepare_slime_job(
        sao_job(loss_mask=[1, 0, 1], action_mask=[1, 0, 1]), SAO, {}, StepScheduling(), step_size=1
    )
    assert explicit.payload is not None
    (row,) = explicit.payload["samples"]
    assert (row[2], row[5]) == ([1, 0, 1], [1, 0, 1])
    # A rendered sample has no action mask: its actions are the tokens that it trains.
    rendered = prepare_slime_job(sao_job(loss_mask=[1, 0, 1], action_mask=[]), SAO, {}, StepScheduling(), step_size=1)
    assert rendered.payload is not None
    (row,) = rendered.payload["samples"]
    assert row[5] == [1, 0, 1]
    to_slime_rollout_data(rendered.payload, resolve_loss_family(SAO))


@pytest.mark.unit
@pytest.mark.parametrize(
    "training",
    [
        # loss_mask trains index 1, but the action mask marks it an observation. Skip-observation GAE would give it
        # zero advantage: reject the rollout rather than silently waste gradient on it.
        pytest.param({"action_mask": [1, 0, 1]}, id="trains-a-non-action-token"),
        pytest.param({"rollout_log_probs": [-0.1, -0.2]}, id="log-prob-length-mismatch"),
        pytest.param({"loss_mask": [0, 0, 0]}, id="trains-nothing"),
    ],
)
def test_backend_rejects_malformed_rollout_tensors(training: dict[str, Any]) -> None:
    prepared = prepare_slime_job(sao_job(**training), SAO, {}, StepScheduling(), step_size=1)
    with pytest.raises(ValueError):
        to_slime_rollout_data(prepared.payload, resolve_loss_family(SAO))


@pytest.mark.unit
def test_backend_declares_sao_and_defers_model_dependent_advantages() -> None:
    batch = JobData(
        "math:data:1",
        (policy_trajectory("i1", (5, 1), (1,), (-0.1,), 0.5, action_mask=(1,)),),
    )

    result = prepare_slime_job(batch, SAO, {}, StepScheduling(), step_size=1)

    assert result.payload is not None and result.payload["loss"] == "sao"
    assert "advantages" not in result.payload
    assert result.metrics == {"steps": 1, "rollouts": 1, "optimizer_steps": 1}


@pytest.mark.unit
def test_backend_preparation_advances_step_state() -> None:
    batch = JobData(
        "math:data:1",
        (policy_trajectory("i1", (5, 1), (1,), (-0.1,), 0.5, action_mask=(1,)),),
    )

    first = prepare_slime_job(batch, SAO, {}, StepScheduling(), step_size=1)
    second = prepare_slime_job(batch, SAO, first.next_algorithm_state, StepScheduling(), step_size=1)

    assert first.next_algorithm_state == {"steps": 1}
    assert second.next_algorithm_state == {"steps": 2}

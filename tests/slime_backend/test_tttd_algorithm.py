"""The built-in ``tttd`` algorithm on Slime: its registration, its checks of Slime's arguments, and its worker
functions on CPU torch."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.trajectories import policy_trajectory

from reef.protocol.training.job_data import TrajectorySample
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS, resolve_objective
from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family
from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm

#: The built-in name of the TTT-Discover algorithm on Slime: each job's objective, and the workers' loss family.
TTTD = "tttd"


@pytest.mark.unit
def test_tttd_is_a_builtin_algorithm_with_its_worker_functions() -> None:
    algorithm = resolve_objective(TTTD)

    assert type(algorithm) is TttdAlgorithm
    assert BUILTIN_ALGORITHMS[TTTD] == "reef.train.slime_backend.objectives.tttd.algorithm:TttdAlgorithm"
    # The driver and the workers name the family by its built-in name.
    assert loss_family_reference(algorithm) == TTTD
    assert type(resolve_loss_family(TTTD)) is TttdAlgorithm
    assert TttdAlgorithm.worker_functions() == {
        "token_advantages": "reef.train.slime_backend.objectives.tttd.worker:tttd_advantages",
        "loss": "reef.train.slime_backend.objectives.tttd.worker:tttd_loss",
    }


@pytest.mark.unit
def test_tttd_backend_contract_owns_its_dynamic_function_paths() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.loss_families import resolve_objective_paths

    args = SimpleNamespace(
        loss_family="tttd",
        # The driver stamps the family's reference, which a worker imports.
        loss_family_ref=TTTD,
        compute_advantages_and_returns=True,
        kl_coef=0.1,
    )

    resolve_objective_paths(args)

    assert args.custom_loss_function_path.endswith("reef.train.slime_backend.objectives.tttd.worker.tttd_loss")
    assert args.custom_advantage_function_path.endswith(
        "reef.train.slime_backend.objectives.tttd.worker.tttd_advantages"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"compute_advantages_and_returns": False}, "advantage computation"),
        ({"kl_coef": 0.0}, "kl-coef"),
        ({"kl_coef": -0.1}, "kl-coef"),
        ({"kl_coef": float("nan")}, "kl-coef"),
        ({"kl_coef": float("inf")}, "kl-coef"),
        ({"kl_coef": float("-inf")}, "kl-coef"),
        ({"kl_coef": True}, "kl-coef"),
        ({"kl_coef": None}, "kl-coef"),
    ],
)
def test_tttd_backend_contract_rejects_objective_drift(overrides, message) -> None:
    tttd = resolve_loss_family(TTTD)
    values = {
        "compute_advantages_and_returns": True,
        "kl_coef": 0.1,
    }
    values.update(overrides)

    with pytest.raises(RuntimeError, match=message):
        tttd.validate_specific_args(SimpleNamespace(**values), "reef.recipe=tttd")


@pytest.mark.unit
def test_tttd_accepts_any_positive_kl_coef() -> None:
    # The paper's 0.1 is a default, not an invariant: any positive coefficient
    # keeps the reference-model group alive and scales the KL correction.
    tttd = resolve_loss_family(TTTD)
    tttd.validate_specific_args(
        SimpleNamespace(compute_advantages_and_returns=True, kl_coef=0.2),
        "reef.recipe=tttd",
    )


@pytest.mark.unit
def test_importance_sampling_surrogate_is_unclipped() -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import importance_sampling_surrogate

    current = torch.tensor([0.0, math.log(4.0)], requires_grad=True)
    rollout = torch.zeros(2)
    advantages = torch.tensor([2.0, -3.0])

    loss = importance_sampling_surrogate(current, rollout, advantages)

    assert loss.tolist() == pytest.approx([-2.0, 12.0])
    loss.sum().backward()
    assert current.grad is not None
    assert current.grad.tolist() == pytest.approx([-2.0, 12.0])


@pytest.mark.unit
def test_tttd_custom_loss_uses_rollout_log_probs_without_clipping(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_loss

    module_name = "slime.backends.megatron_utils.loss"
    fake_loss_module = ModuleType(module_name)
    fake_loss_module.get_log_probs_and_entropy = lambda logits, **_: (
        torch.empty(0),
        {"log_probs": [logits.reshape(-1)]},
    )
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake_loss_module)

    logits = torch.tensor([0.0, math.log(4.0)], requires_grad=True)
    batch = {
        "log_probs": [torch.zeros(2)],
        "advantages": [torch.tensor([2.0, -3.0])],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
        "total_lengths": [3],
        "response_lengths": [2],
        # The reference removes this mask before applying policy loss. A
        # forced two-phase prefill token therefore still contributes.
        "loss_masks": [torch.tensor([1.0, 0.0])],
        "step_global_batch_size": 1,
    }

    loss, metrics = tttd_loss(
        SimpleNamespace(use_rollout_logprobs=False),
        batch,
        logits,
        torch.mean,
    )

    # Tinker's built-in importance_sampling primitive sum-reduces tokens.
    assert loss.item() == pytest.approx(10.0)
    assert metrics["importance_ratio"].item() == pytest.approx(2.5)
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.tolist() == pytest.approx([-2.0, 12.0])


@pytest.mark.unit
def test_tttd_custom_loss_cancels_slime_dynamic_batch_normalization(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_loss

    module_name = "slime.backends.megatron_utils.loss"
    fake_loss_module = ModuleType(module_name)
    fake_loss_module.get_log_probs_and_entropy = lambda logits, **_: (
        torch.empty(0),
        {"log_probs": [logits.reshape(-1)]},
    )
    fake_loss_module.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake_loss_module)

    logits = torch.zeros(2, requires_grad=True)
    batch = {
        "log_probs": [torch.zeros(2)],
        "advantages": [torch.tensor([1.0, 1.0])],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
        "total_lengths": [3],
        "response_lengths": [2],
        "step_global_batch_size": 7,
    }

    scaled_loss, _ = tttd_loss(
        SimpleNamespace(use_rollout_logprobs=False),
        batch,
        logits,
        torch.mean,
    )

    # Slime's outer adapter divides by this dynamic value. The quotient is the
    # exact Tinker token sum (-2), independent of configured/sampled batch size.
    assert (scaled_loss / batch["step_global_batch_size"]).item() == pytest.approx(-2.0)


@pytest.mark.unit
def test_tttd_frozen_base_kl_executes_and_centers_masked_tokens(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from reef.train.slime_backend.objectives.tttd.worker import tttd_advantages

    core = ModuleType("megatron.core")
    core.mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 1,
        is_pipeline_last_stage=lambda: True,
        get_data_parallel_group=lambda: None,
    )
    megatron = ModuleType("megatron")
    megatron.core = core
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)

    rollout_data = {
        "advantages": [torch.tensor([1.0, 2.0]), torch.tensor([3.0])],
        "log_probs": [torch.tensor([-0.2, -0.5]), torch.tensor([-0.3])],
        "ref_log_probs": [torch.tensor([-0.4, -0.1]), torch.tensor([-0.2])],
        "loss_masks": [torch.tensor([1.0, 0.0]), torch.tensor([1.0])],
    }

    tttd_advantages(SimpleNamespace(kl_coef=0.1), rollout_data)

    # Masked differences are [0.2, -0.1], whose distributed mean is 0.05.
    assert rollout_data["advantages"][0].tolist() == pytest.approx([0.985, 2.0])
    assert rollout_data["advantages"][1].tolist() == pytest.approx([3.015])
    assert rollout_data["returns"][0].tolist() == pytest.approx([0.985, 2.0])
    assert rollout_data["tttd_base_logp_diff"][0].tolist() == pytest.approx([0.05, 0.05])


def test_tttd_objective_flags_a_batch_of_constant_groups() -> None:
    # The processor keeps one constant-reward group when every group is
    # constant; the objective reports that batch, whose advantages carry no
    # signal, through constant_groups_retained.
    from reef.protocol.training.job_data import JobData

    def sample(record_id: str, reward: float) -> TrajectorySample:
        return policy_trajectory(record_id, (5, 1), (1,), (-0.1,), reward)

    algorithm = resolve_objective(TTTD)
    constant = JobData(
        "b",
        tuple(
            replace(sample, group_id=str(index))
            for index, group in enumerate(((sample("a", 1.0), sample("b", 1.0), sample("c", 1.0)),))
            for sample in group
        ),
    )
    mixed = JobData(
        "b",
        tuple(
            replace(sample, group_id=str(index))
            for index, group in enumerate(((sample("a", 1.0), sample("b", 0.0), sample("c", 0.0)),))
            for sample in group
        ),
    )

    assert algorithm.prepare_job(constant, {}).metrics["constant_groups_retained"] == 1
    assert algorithm.prepare_job(mixed, {}).metrics["constant_groups_retained"] == 0

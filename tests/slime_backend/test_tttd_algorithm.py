"""The built-in ``tttd`` algorithm on Slime: its registration, its checks of Slime's arguments, and its worker
functions on CPU torch."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from itertools import product
from types import ModuleType, SimpleNamespace

import pytest
from tests.support.trajectories import policy_trajectory

from reef.protocol.training.job_data import JobData
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.preparation import prepare_slime_job
from reef.train.step_scheduling import StepScheduling

#: The built-in name of the TTT-Discover algorithm on Slime: each job's objective, and the workers' loss family.
TTTD = "tttd"


@pytest.mark.property
def test_tttd_requires_advantages_and_a_finite_positive_kl_coefficient() -> None:
    tttd = resolve_loss_family(TTTD)
    # Include the smallest positive float and large finite coefficients as well as the paper default.
    coefficients = [None, True, -math.inf, -0.1, 0.0, math.nextafter(0.0, 1.0), 0.1, 0.2, 1e100, math.inf, math.nan]
    for coefficient in coefficients:
        args = SimpleNamespace(compute_advantages_and_returns=True, kl_coef=coefficient)
        if type(coefficient) is float and 0 < coefficient < math.inf:
            tttd.validate_specific_args(args, "reef.recipe=tttd")
            args.compute_advantages_and_returns = False
            with pytest.raises(RuntimeError, match="advantage computation"):
                tttd.validate_specific_args(args, "reef.recipe=tttd")
        else:
            with pytest.raises(RuntimeError, match="kl-coef"):
                tttd.validate_specific_args(args, "reef.recipe=tttd")


@pytest.mark.property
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

    # All tokens contribute to policy loss, even a masked forced prefill.
    ratios = [0.125, 1.0, 4.0, 32.0]
    advantages = [1.0, 2.0, -3.0, -0.5]
    expected = [-ratio * value for ratio, value in zip(ratios, advantages, strict=True)]
    for denominator, mask in product((1, 7, 128), product((0, 1), repeat=4)):
        logits = torch.tensor([math.log(ratio) - 5 for ratio in ratios], requires_grad=True)
        batch = {
            "log_probs": [torch.full((4,), -5.0)],
            "advantages": [torch.tensor(advantages)],
            "unconcat_tokens": [torch.arange(5)],
            "total_lengths": [5],
            "response_lengths": [4],
            "loss_masks": [torch.tensor(mask)],
            "step_global_batch_size": denominator,
        }
        loss, metrics = tttd_loss(SimpleNamespace(use_rollout_logprobs=False), batch, logits, torch.mean)
        assert loss.item() / denominator == pytest.approx(sum(expected))
        assert metrics["importance_ratio"].item() == pytest.approx(sum(ratios) / len(ratios))
        loss.backward()
        assert (logits.grad / denominator).tolist() == pytest.approx(expected)


@pytest.mark.property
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

    for mask in product((0, 1), repeat=3):
        data = {
            "advantages": [torch.tensor([1.0, 2.0]), torch.tensor([3.0])],
            "log_probs": [torch.tensor([-0.2, -0.5]), torch.tensor([-0.3])],
            "ref_log_probs": [torch.tensor([-0.4, -0.1]), torch.tensor([-0.2])],
            "loss_masks": [torch.tensor(mask[:2]), torch.tensor(mask[2:])],
        }
        args = SimpleNamespace(kl_coef=0.1)
        if not any(mask):
            with pytest.raises(ValueError, match="empty loss mask"):
                tttd_advantages(args, data)
            continue
        tttd_advantages(args, data)
        differences = (0.2, -0.4, -0.1)
        mean = sum(d for d, active in zip(differences, mask, strict=True) if active) / sum(mask)
        expected = [i + 1 + 0.1 * mask[i] * (mean - d) for i, d in enumerate(differences)]
        assert torch.cat(data["advantages"]).tolist() == pytest.approx(expected)
        assert torch.cat(data["returns"]).tolist() == pytest.approx(expected)
        assert torch.cat(data["tttd_base_logp_diff"]).tolist() == pytest.approx([mean] * 3, abs=1e-7)
        data["returns"][0].zero_()
        assert torch.cat(data["advantages"]).tolist() == pytest.approx(expected)


@pytest.mark.integration
def test_slime_tttd_rejects_malformed_segments_and_mismatched_rewards() -> None:
    seg0 = replace(policy_trajectory("a", (5, 1), (1,), (-0.1,), 1.0), group_id="g").with_training(
        segment={"index": 0, "count": 2}
    )
    seg1_wrong_reward = replace(policy_trajectory("a", (5, 1), (1,), (-0.1,), 0.0), group_id="g").with_training(
        segment={"index": 1, "count": 2}
    )
    other = replace(policy_trajectory("b", (5, 1), (1,), (-0.1,), 0.0), group_id="g")
    third = replace(policy_trajectory("c", (5, 1), (1,), (-0.1,), 0.0), group_id="g")
    with pytest.raises(ValueError, match="share the same reward"):
        prepare_slime_job(
            JobData("bad-reward", (seg0, seg1_wrong_reward, other, third)), TTTD, {}, StepScheduling(), step_size=8
        )
    with pytest.raises(ValueError, match="expected segment 1 of 2"):
        prepare_slime_job(JobData("bad-run", (seg0, other, third)), TTTD, {}, StepScheduling(), step_size=8)

"""The ``importance_sampling`` loss family on Slime: its spec, and its loss on CPU torch."""

from __future__ import annotations

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.support.slime_launch import sao_args

from reef.train.slime_backend.objectives.base import PolicyGradientWeight
from reef.train.slime_backend.objectives.importance_sampling import ImportanceSamplingAlgorithm
from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.objectives.score_centering import ROLLOUT_KEYS


@pytest.fixture
def slime_loss(monkeypatch):
    """Slime's log-prob helpers, where a row's log-probs are its logits."""
    torch = pytest.importorskip("torch")
    module_name = "slime.backends.megatron_utils.loss"
    fake = ModuleType(module_name)
    fake.get_log_probs_and_entropy = lambda logits, **_: (torch.empty(0), {"log_probs": [logits.reshape(-1)]})
    fake.get_rollout_top_p_logprob_kwargs = lambda *_: {}
    monkeypatch.setitem(sys.modules, module_name, fake)
    return torch


def batch(torch, **overrides):
    values = {
        "rollout_log_probs": [torch.zeros(2)],
        "advantages": [torch.tensor([2.0, -3.0])],
        "unconcat_tokens": [torch.tensor([1, 2, 3])],
        "total_lengths": [3],
        "response_lengths": [2],
    }
    values.update(overrides)
    return values


@pytest.mark.property
def test_the_loss_truncates_the_ratio_at_tis_clip_on_reefs_advantages(slime_loss) -> None:
    torch = slime_loss
    from reef.train.slime_backend.objectives.importance_sampling.objective import importance_sampling_loss

    # Check both sides of the cap as well as equality. A detached ratio contributes no extra gradient.
    for exponent in range(-3, 4):
        ratio = 2.0**exponent
        logits = torch.tensor([0.0, math.log(ratio)], requires_grad=True)
        loss, metrics = importance_sampling_loss(SimpleNamespace(tis_clip=2.0), batch(torch), logits, torch.mean)
        weight = min(ratio, 2.0)
        assert loss.item() == pytest.approx(1.5 * weight * math.log(ratio))
        assert metrics["importance_ratio"].item() == pytest.approx((1 + ratio) / 2)
        assert metrics["truncated_fraction"].item() == (0.5 if ratio > 2 else 0)
        loss.backward()
        assert logits.grad.tolist() == pytest.approx([-1.0, 1.5 * weight])


@pytest.mark.property
def test_the_loss_trains_only_rows_with_the_samplers_log_probs(slime_loss):
    from itertools import product
    from reef.train.slime_backend.objectives.importance_sampling.objective import importance_sampling_loss

    torch = slime_loss
    for sampler, advantage in product((False, True), repeat=2):
        logits = torch.zeros(2, requires_grad=True)
        data = batch(torch)
        if not sampler:
            data["rollout_log_probs"] = None
        if not advantage:
            data["advantages"] = None
        args = SimpleNamespace(tis_clip=2.0)
        if sampler and advantage:
            loss, _ = importance_sampling_loss(args, data, logits, torch.mean)
            loss.backward()
            assert logits.grad.tolist() == [-1.0, 1.5]
        else:
            with pytest.raises(ValueError, match="recorded rollout log-probs and Reef's advantages"):
                importance_sampling_loss(args, data, logits, torch.mean)
            assert logits.grad is None


@pytest.mark.integration
def test_the_family_declares_its_truncation_so_score_centering_can_correct_it() -> None:
    pytest.importorskip("torch")
    from reef.train.slime_backend.reef_adapters.slime_arguments import configure_reef_loss_args

    spec = resolve_loss_family("importance_sampling")
    assert isinstance(spec, ImportanceSamplingAlgorithm)
    assert (spec.loss_type, spec.advantages, spec.allows_slime_advantage_computation) == (
        "custom_loss",
        "required",
        False,
    )
    assert spec.policy_gradient_weight(SimpleNamespace(tis_clip=1.5)) == PolicyGradientWeight("truncated", upper=1.5)
    for cap in (math.inf, 0.0, math.nan):
        with pytest.raises(RuntimeError, match="--tis-clip, which must be finite and > 0"):
            spec.validate_specific_args(SimpleNamespace(tis_clip=cap), "the recipe")

    # The driver stamps a built-in family's reference too.
    args = sao_args(
        loss_family="importance_sampling",
        loss_family_ref="reef.train.slime_backend.objectives.importance_sampling:ImportanceSamplingAlgorithm",
        tis_clip=2.0,
    )
    configure_reef_loss_args(args)
    assert set(ROLLOUT_KEYS) <= set(args.custom_rollout_data_keys)

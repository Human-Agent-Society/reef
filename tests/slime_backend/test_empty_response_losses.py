"""A context rank can own prompt logits and no response rows."""

from __future__ import annotations

import importlib
import sys
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import install_cpu_batch_adapters

from reef.train.slime_backend.objectives.distill.objective import sum_of_weighted_sample_means
from reef.train.slime_backend.objectives.importance_sampling.objective import importance_sampling_loss
from reef.train.slime_backend.objectives.tttd.worker import tttd_loss


def empty_responses(logits, **kwargs):
    # Return an empty shard without a gradient edge. The objective must supply that edge.
    rows = logits.new_empty(0)
    return None, {"log_probs": [rows], "entropy": [rows]}


def empty_loss(name, logits, monkeypatch):
    rows = logits.new_empty(0)
    if name == "distill":
        return sum_of_weighted_sample_means([rows], None, [1.0], torch.sum, logits)

    install_cpu_batch_adapters(monkeypatch)
    adapter = sys.modules["slime.backends.megatron_utils.loss"]
    monkeypatch.setattr(adapter, "get_log_probs_and_entropy", empty_responses)
    monkeypatch.setattr(adapter, "get_rollout_top_p_logprob_kwargs", lambda *args: {}, raising=False)
    batch = {
        "step_global_batch_size": 1,
        "total_lengths": [4],
        "response_lengths": [1],
        "unconcat_tokens": [torch.zeros(4, dtype=torch.long)],
        "log_probs": [rows],
        "rollout_log_probs": [rows],
        "advantages": [rows],
    }
    if name == "tttd":
        return tttd_loss(Namespace(), batch, logits, torch.sum)[0]
    if name == "importance_sampling":
        return importance_sampling_loss(Namespace(tis_clip=2.0), batch, logits, torch.sum)[0]

    pytest.importorskip("slime.utils.ppo_utils")
    args = Namespace(
        openclawrl_hint_selection="shortest",
        openclawrl_subset_mode="student",
        openclawrl_w_rl=1.0,
        openclawrl_w_opd=0.0,
        openclawrl_adv_diff_clip=0.0,
        eps_clip=0.2,
        eps_clip_high=0.2,
        use_kl_loss=False,
        entropy_coef=0.01,
    )
    module = "reef.train.slime_backend.objectives.openclawrl.worker"
    previous = sys.modules.pop(module, None)
    try:
        worker = importlib.import_module(module)
        return worker.openclawrl_loss(args, batch, logits, torch.sum)[0]
    finally:
        sys.modules.pop(module, None)
        if previous is not None:
            sys.modules[module] = previous


@pytest.mark.property
@pytest.mark.usefixtures("without_torch_compile")
@pytest.mark.parametrize("name", ["distill", "importance_sampling", "tttd", "openclawrl"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_empty_response_loss_keeps_a_zero_gradient_for_any_finite_prompt(name, dtype, monkeypatch):
    for value in (0.0, 4.0, torch.finfo(dtype).max / 2):
        # All four values are finite. Their sum can overflow before multiplication by zero.
        logits = torch.full((1, 2, 2), value, dtype=dtype, requires_grad=True)
        with monkeypatch.context() as patch:
            loss = empty_loss(name, logits, patch)
            loss.backward()
        assert loss.item() == 0.0
        assert logits.grad is not None
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

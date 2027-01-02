"""A context rank can own prompt logits and no response rows."""

from __future__ import annotations

import importlib
import sys
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.importance_sampling.objective import importance_sampling_loss
from reef.train.slime_backend.objectives.tttd.worker import tttd_loss
from tests.support.distill_cpu import install_cpu_batch_adapters


def empty_responses(logits, **kwargs):
    # Return an empty shard without a gradient edge. The objective must supply that edge.
    rows = logits.new_empty(0)
    return None, {"log_probs": [rows], "entropy": [rows]}


def empty_loss(name, logits, monkeypatch):
    rows = logits.new_empty(0)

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
        "loss_masks": [rows],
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
@pytest.mark.parametrize("name", ["importance_sampling", "tttd", "openclawrl"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_empty_response_loss_keeps_a_zero_gradient_for_any_finite_prompt(name, dtype, monkeypatch):
    for value in (0.0, 4.0, torch.finfo(dtype).max / 2, -torch.finfo(dtype).max / 2):
        # The values are finite, but a reduction can overflow before multiplication by zero.
        for prompt in ([value] * 4, [0.0, value, -value, 4.0]):
            logits = torch.tensor(prompt, dtype=dtype).view(1, 2, 2).transpose(1, 2).requires_grad_()
            with monkeypatch.context() as patch:
                loss = empty_loss(name, logits, patch)
                assert loss.item() == 0.0
                (gradient,) = torch.autograd.grad(loss, logits, retain_graph=True)
                torch.testing.assert_close(gradient, torch.zeros_like(logits), rtol=0, atol=0)
                # Sharing a graph with a non-empty objective must leave its gradient intact.
                (loss + 0.5 * logits[0, 1, 0]).backward()
                expected = torch.zeros_like(logits)
                expected[0, 1, 0] = 0.5
                torch.testing.assert_close(logits.grad, expected, rtol=0, atol=0)

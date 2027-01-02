"""CPU tests for response-only LM head row selection (#3115) and schedule-ordered OpenClaw-RL teacher lookup."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")

import torch

from reef.train.slime_backend.reef_adapters.megatron import response_logits


class FakeMpu:
    """Minimal ``megatron.core.mpu`` stand-in for single-process CPU tests."""

    def __init__(self, *, cp_size: int = 1, cp_rank: int = 0, tp_size: int = 1, tp_rank: int = 0) -> None:
        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.tp_size = tp_size
        self.tp_rank = tp_rank

    def get_context_parallel_world_size(self) -> int:
        return self.cp_size

    def get_context_parallel_rank(self) -> int:
        return self.cp_rank

    def get_context_parallel_group(self) -> None:
        return None

    def get_tensor_model_parallel_world_size(self) -> int:
        return self.tp_size

    def get_tensor_model_parallel_rank(self) -> int:
        return self.tp_rank

    def get_tensor_model_parallel_group(self) -> None:
        return None

    def get_data_parallel_world_size(self, with_context_parallel: bool = False) -> int:
        return self.cp_size if with_context_parallel else 1

    def get_data_parallel_rank(self, with_context_parallel: bool = False) -> int:
        return self.cp_rank if with_context_parallel else 0

    def get_virtual_pipeline_model_parallel_world_size(self) -> int | None:
        return None


class LinearHead(torch.nn.Module):
    """Minimal LM head matching Megatron's ``(logits, bias)`` output contract."""

    def __init__(self, hidden_size: int, vocab_size: int, *, sequence_parallel: bool = False) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, hidden_size) * 0.05)
        self.sequence_parallel = sequence_parallel
        self.seen_rows: list[int] = []

    def forward(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor | None = None,
        runtime_gather_output: bool | None = None,
        output_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, None]:
        del runtime_gather_output
        self.seen_rows.append(input_.size(0))
        proj_weight = self.weight if weight is None else weight
        output = torch.nn.functional.linear(input_, proj_weight)
        if output_dtype is not None:
            output = output.to(output_dtype)
        return output, None


class HeadOwner(torch.nn.Module):
    mtp_process: bool


class WrappedChunk(torch.nn.Module):
    """Nested wrapper mimicking ``DDP(Float16Module(GPTModel))`` or a VLM wrapper."""

    def __init__(self, head: torch.nn.Module, *, config: Any = None, vlm: bool = False, mtp_process: bool = False):
        super().__init__()
        inner = torch.nn.Module()
        owner = HeadOwner()
        owner.output_layer = head
        owner.config = config
        owner.mtp_process = mtp_process
        if vlm:
            inner.language_model = owner
        else:
            inner = owner
        float16 = torch.nn.Module()
        float16.module = inner
        self.module = float16


def load_real_slime_loss(monkeypatch: pytest.MonkeyPatch, mpu: FakeMpu) -> tuple[types.ModuleType, types.ModuleType]:
    """Import Slime's real ``cp_utils.py`` and ``loss.py`` on CPU with a ``megatron.core.mpu`` stub."""
    slime_spec = importlib.util.find_spec("slime")
    if slime_spec is None or slime_spec.origin is None:
        pytest.skip("Slime is not installed")
    pkg_dir = Path(slime_spec.origin).parent / "backends" / "megatron_utils"
    megatron_core = SimpleNamespace(mpu=mpu)
    megatron_mod = SimpleNamespace(core=megatron_core)
    monkeypatch.setitem(sys.modules, "megatron", megatron_mod)
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)

    parent_pkg_name = "slime.backends.megatron_utils"
    parent_pkg = sys.modules.get(parent_pkg_name)
    if parent_pkg is None:
        parent_pkg = types.ModuleType(parent_pkg_name)
        parent_pkg.__path__ = [str(pkg_dir)]
        monkeypatch.setitem(sys.modules, parent_pkg_name, parent_pkg)

    cp_spec = importlib.util.spec_from_file_location(f"{parent_pkg_name}.cp_utils", pkg_dir / "cp_utils.py")
    assert cp_spec is not None and cp_spec.loader is not None
    cp_utils = importlib.util.module_from_spec(cp_spec)
    monkeypatch.setitem(sys.modules, f"{parent_pkg_name}.cp_utils", cp_utils)
    monkeypatch.setattr(parent_pkg, "cp_utils", cp_utils, raising=False)
    cp_spec.loader.exec_module(cp_utils)

    loss_spec = importlib.util.spec_from_file_location(f"{parent_pkg_name}.loss", pkg_dir / "loss.py")
    assert loss_spec is not None and loss_spec.loader is not None
    loss_mod = importlib.util.module_from_spec(loss_spec)
    monkeypatch.setitem(sys.modules, f"{parent_pkg_name}.loss", loss_mod)
    monkeypatch.setattr(parent_pkg, "loss", loss_mod, raising=False)
    loss_spec.loader.exec_module(loss_mod)
    return cp_utils, loss_mod


def base_args(**overrides: object) -> Namespace:
    defaults: dict[str, object] = {
        "enable_mtp_training": False,
        "mtp_num_layers": None,
        "allgather_cp": False,
        "defer_embedding_wgrad_compute": False,
        "overlap_moe_expert_parallel_comm": False,
        "rollout_temperature": 1.0,
        "rollout_top_p": 1.0,
        "log_probs_chunk_size": 4,
        "entropy_coef": 0.01,
        "kl_loss_coef": 0.0,
        "use_kl_loss": False,
        "use_rollout_logprobs": False,
        "get_mismatch_metrics": False,
        "use_tis": False,
        "use_opsm": False,
        "use_score_centering": False,
        "advantage_estimator": "grpo",
        "eps_clip": 0.2,
        "eps_clip_high": 0.2,
        "eps_clip_c": None,
        "calculate_per_token_loss": False,
        "recompute_loss_function": False,
        "loss_type": "policy_loss",
        "pg_loss_type": "ppo",
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def pack_cp1(
    tokens_list: list[torch.Tensor],
    response_lengths: list[int],
    pad_tokens: int = 0,
) -> dict[str, Any]:
    packed = torch.cat([*tokens_list, torch.zeros(pad_tokens, dtype=torch.long)]).unsqueeze(0)
    return {
        "tokens": packed,
        "unconcat_tokens": list(tokens_list),
        "total_lengths": [int(t.numel()) for t in tokens_list],
        "response_lengths": list(response_lengths),
        "loss_masks": [torch.ones(r, dtype=torch.int) for r in response_lengths],
        "rollout_mask_sums": torch.tensor([float(max(r, 1)) for r in response_lengths], dtype=torch.float32),
    }


def pack_zigzag_cp(
    cp_utils: types.ModuleType,
    tokens_list: list[torch.Tensor],
    response_lengths: list[int],
    pad_tokens: int = 0,
) -> dict[str, Any]:
    sliced_tokens = [cp_utils.slice_with_cp(tokens, 0) for tokens in tokens_list]
    packed = torch.cat([*sliced_tokens, torch.zeros(pad_tokens, dtype=torch.long)]).unsqueeze(0)
    # Slime keeps full response-length loss_masks in the micro-batch; get_sum_of_sample_mean slices them by CP.
    loss_masks = [torch.ones(response_length, dtype=torch.int) for response_length in response_lengths]
    return {
        "tokens": packed,
        "unconcat_tokens": list(tokens_list),
        "total_lengths": [int(t.numel()) for t in tokens_list],
        "response_lengths": list(response_lengths),
        "loss_masks": loss_masks,
        "rollout_mask_sums": torch.tensor([float(max(r, 1)) for r in response_lengths], dtype=torch.float32),
    }


def run_step(
    head: LinearHead,
    hidden: torch.Tensor,
    model_mod: SimpleNamespace,
    loss_mod: types.ModuleType,
    batch_data: dict[str, Any],
    args: Namespace,
    *,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any], torch.Tensor, torch.Tensor]:
    model_mod.get_batch = lambda _iter, _keys, *_a, **_kw: dict(batch_data)
    # Re-install hook around the fresh test get_batch.
    response_logits.install_get_batch_hook(model_mod, args)
    batch = model_mod.get_batch(None, ["tokens", "rollout_mask_sums"])
    logits, _ = head(hidden, weight=weight)
    logits = logits.transpose(0, 1).contiguous().float()
    loss, _, log_dict = loss_mod.loss_function(args, batch, 1, len(batch["total_lengths"]), logits)
    loss.backward()
    assert hidden.grad is not None
    grad_weight = weight.grad if weight is not None else head.weight.grad
    assert grad_weight is not None
    return loss.detach(), log_dict, hidden.grad.detach().clone(), grad_weight.detach().clone()


@pytest.mark.property
@pytest.mark.usefixtures("without_torch_compile")
@pytest.mark.parametrize("loss_type", ["sft_loss", "policy_loss"])
@given(
    mode=st.tuples(st.booleans(), st.booleans(), st.sampled_from([0.7, 1.0, 1.25])),
    prompt=st.integers(2, 16),
    mask=st.lists(st.booleans(), min_size=1, max_size=12),
    padding=st.integers(0, 8),
)
@example(mode=(False, False, 1.0), prompt=9, mask=[True, False, True], padding=5)
@example(mode=(False, True, 0.7), prompt=2, mask=[False], padding=0)
@example(mode=(True, False, 0.7), prompt=4, mask=[True, False, False], padding=2)
@example(mode=(True, True, 1.0), prompt=3, mask=[False, True, False], padding=1)
@example(
    mode=(False, False, 1.0), prompt=2, mask=[True, False, False, False, True, False, True, True, False], padding=0
)
@settings(max_examples=10, deadline=None)
def test_cp1_response_only_logits_match_full_values_and_gradients(
    loss_type: str,
    mode: tuple[bool, bool, float],
    prompt: int,
    mask: list[bool],
    padding: int,
) -> None:
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        check_cp1_step(patch, loss_type, mode, prompt, mask, padding)


def check_cp1_step(
    monkeypatch: pytest.MonkeyPatch,
    loss_type: str,
    mode: tuple[bool, bool, float],
    prompt: int,
    mask: list[bool],
    padding: int,
) -> None:
    vlm, tied_weight, temperature = mode
    torch.manual_seed(7)
    mpu = FakeMpu(cp_size=1, cp_rank=0)
    _, loss_mod = load_real_slime_loss(monkeypatch, mpu)
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    hidden_size, vocab_size = 16, 23
    tokens_list = [
        torch.randint(0, vocab_size, (prompt + len(mask),)),
        torch.randint(0, vocab_size, (4,)),  # prompt_length == 1
        torch.randint(0, vocab_size, (9,)),  # response_length == 0
    ]
    response_lengths = [len(mask), 3, 0]
    raw_batch = pack_cp1(tokens_list, response_lengths, pad_tokens=padding)
    raw_batch["advantages"] = [torch.randn(r) for r in response_lengths]
    raw_batch["log_probs"] = [torch.randn(r) for r in response_lengths]
    raw_batch["loss_masks"][0] = torch.tensor(mask, dtype=torch.int)
    packed_len = raw_batch["tokens"].size(1)

    args = base_args(loss_type=loss_type, rollout_temperature=temperature)
    head_ref = LinearHead(hidden_size, vocab_size)
    head_opt = LinearHead(hidden_size, vocab_size)
    shared_ref = torch.nn.Parameter(torch.randn(vocab_size, hidden_size) * 0.05) if tied_weight else None
    hidden_ref = torch.randn(packed_len, 1, hidden_size, requires_grad=True)

    # The second sample always trains its first target. Give that token a logit of +2 at its
    # predictor and -2 one row earlier, with every competing logit zero on both rows.
    second_start = len(tokens_list[0])
    weight = shared_ref if shared_ref is not None else head_ref.weight
    with torch.no_grad():
        weight[:, 0] = 0
        weight[tokens_list[1][1], 0] = 2
        hidden_ref[second_start - 1 : second_start + 1] = 0
        hidden_ref[second_start - 1, 0, 0] = -1
        hidden_ref[second_start, 0, 0] = 1

    head_opt.load_state_dict(head_ref.state_dict())
    param_names_before = [name for name, _ in head_opt.named_parameters()]
    shared_opt = torch.nn.Parameter(shared_ref.detach().clone()) if shared_ref is not None else None
    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)

    model_mod = types.SimpleNamespace(
        get_batch=lambda _it, _keys: dict(raw_batch), loss_function=loss_mod.loss_function
    )
    loss_ref, logs_ref, d_hidden_ref, d_weight_ref = run_step(
        head_ref, hidden_ref, model_mod, loss_mod, raw_batch, args, weight=shared_ref
    )

    chunk = WrappedChunk(head_opt, vlm=vlm)
    assert response_logits.install_response_only_logits([chunk], args) == 1
    assert [name for name, _ in head_opt.named_parameters()] == param_names_before
    # Re-installing is idempotent.
    first_forward = head_opt.forward
    assert response_logits.install_response_only_logits([chunk], args) == 1
    assert head_opt.forward is first_forward

    head_opt.seen_rows.clear()
    loss_opt, logs_opt, d_hidden_opt, d_weight_opt = run_step(
        head_opt, hidden_opt, model_mod, loss_mod, raw_batch, args, weight=shared_opt
    )

    # Every sample contributes its final hidden row, even when no response target is trained.
    assert head_ref.seen_rows == [packed_len]
    assert head_opt.seen_rows == [sum(mask) + 3 + len(tokens_list)]
    torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logs_opt["values"], logs_ref["values"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(d_hidden_opt, d_hidden_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(d_weight_opt, d_weight_ref, rtol=1e-5, atol=1e-6)

    # Shift just that predictor. Shifting every row lets differences cancel in the reduced loss.
    head_bad = LinearHead(hidden_size, vocab_size)
    head_bad.load_state_dict(head_ref.state_dict())
    hidden_bad = hidden_ref.detach().clone().requires_grad_(True)
    response_logits.install_response_only_logits([WrappedChunk(head_bad)], args)
    bad_batch = dict(raw_batch)
    selection = response_logits.select_response_rows_cp1(
        raw_batch["total_lengths"],
        raw_batch["response_lengths"],
        raw_batch["unconcat_tokens"],
        packed_len,
        torch.device("cpu"),
    )
    assert selection is not None
    rows, new_totals, new_tokens = selection
    bad_batch["total_lengths"] = new_totals
    bad_batch["unconcat_tokens"] = new_tokens
    assert rows[new_totals[0]] == second_start
    rows[new_totals[0]] -= 1
    response_logits.STATE.pending = (rows, None)
    logits_bad, _ = head_bad(hidden_bad, weight=shared_ref)
    _, _, logs_bad = loss_mod.loss_function(
        args, bad_batch, 1, len(bad_batch["total_lengths"]), logits_bad.transpose(0, 1).contiguous().float()
    )
    assert head_bad.seen_rows == [sum(response_lengths) + len(tokens_list)]
    assert not torch.allclose(logs_bad["values"], logs_ref["values"], rtol=1e-4, atol=1e-5)


ZIGZAG_MASK = [False, True, True, False, True, True, False, True, False, True]


@pytest.mark.property
@pytest.mark.usefixtures("without_torch_compile")
@settings(max_examples=14, deadline=None)
@given(
    mask=st.lists(st.booleans(), min_size=1, max_size=12),
    prompt=st.integers(2, 10),
    padding=st.integers(0, 5),
    recompute=st.booleans(),
    top_p=st.booleans(),
)
@example(mask=ZIGZAG_MASK, prompt=2, padding=3, recompute=False, top_p=False)
@example(mask=ZIGZAG_MASK, prompt=2, padding=3, recompute=False, top_p=True)
@example(mask=ZIGZAG_MASK, prompt=2, padding=3, recompute=True, top_p=False)
@example(mask=ZIGZAG_MASK, prompt=2, padding=3, recompute=True, top_p=True)
@example(mask=[], prompt=1, padding=2, recompute=False, top_p=False)
def test_zigzag_projection_matches_dense_gradients_on_both_ranks(mask, prompt, padding, recompute, top_p):
    # One rank only sees the prompt of the first sample, even when the second is omitted.
    for rank in (0, 1):
        with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
            check_zigzag_step(patch, rank, recompute, top_p, mask, prompt, padding)


def check_zigzag_step(monkeypatch, cp_rank, recompute, with_top_p, mask, prompt, padding):
    torch.manual_seed(11 + cp_rank if mask else 17)
    mpu = FakeMpu(cp_size=2, cp_rank=cp_rank)
    cp_utils, loss_mod = load_real_slime_loss(monkeypatch, mpu)
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    hidden_size, vocab_size = 12, 19
    tokens_list = [torch.randint(0, vocab_size, (20,))]
    response_lengths = [2]
    if mask:
        tokens_list.append(torch.randint(0, vocab_size, (prompt + len(mask),)))
        response_lengths.append(len(mask))
    raw_batch = pack_zigzag_cp(cp_utils, tokens_list, response_lengths, pad_tokens=padding)
    if mask:
        raw_batch["loss_masks"][1] = torch.tensor(mask, dtype=torch.int)
    raw_batch["advantages"] = [
        cp_utils.slice_log_prob_with_cp(torch.randn(r), int(t.numel()), r)
        for t, r in zip(tokens_list, response_lengths, strict=True)
    ]
    raw_batch["log_probs"] = [
        cp_utils.slice_log_prob_with_cp(torch.randn(r), int(t.numel()), r)
        for t, r in zip(tokens_list, response_lengths, strict=True)
    ]
    if with_top_p:
        raw_batch["rollout_top_p_token_ids"] = [
            torch.tensor([i % vocab_size for i in range(r * 2)], dtype=torch.long) for r in response_lengths
        ]
        raw_batch["rollout_top_p_token_offsets"] = [
            torch.arange(0, (r + 1) * 2, 2, dtype=torch.long) for r in response_lengths
        ]
    packed_len = raw_batch["tokens"].size(1)

    args = base_args(recompute_loss_function=recompute)
    head_ref = LinearHead(hidden_size, vocab_size)
    head_opt = LinearHead(hidden_size, vocab_size)
    head_opt.load_state_dict(head_ref.state_dict())
    hidden_ref = torch.randn(packed_len, 1, hidden_size, requires_grad=True)
    hidden_opt = hidden_ref.detach().clone().requires_grad_(True)

    # Full-row reference run.
    logits_ref, _ = head_ref(hidden_ref)
    loss_ref, _, logs_ref = loss_mod.loss_function(
        args, raw_batch, 1, len(tokens_list), logits_ref.transpose(0, 1).contiguous().float()
    )
    loss_ref.backward()
    assert hidden_ref.grad is not None and head_ref.weight.grad is not None
    d_hidden_ref = hidden_ref.grad.detach().clone()
    d_weight_ref = head_ref.weight.grad.detach().clone()

    # Compact response-only run through the real loss hooks.
    model_mod = types.SimpleNamespace(
        get_batch=lambda _it, _keys: dict(raw_batch),
        loss_function=loss_mod.loss_function,
    )
    response_logits.install_get_batch_hook(model_mod, args)
    response_logits.install_compact_cp_loss_hooks(loss_mod, model_mod)
    response_logits.install_response_only_logits([WrappedChunk(head_opt)], args)
    head_opt.seen_rows.clear()
    compact_batch = model_mod.get_batch(None, ["tokens", "rollout_mask_sums"])
    if mask:
        # Zigzag compaction can only discard an equal count from each of four chunks.
        width = (prompt + len(mask) + 3) // 4
        predictors = [False] * (prompt - 1) + mask
        drop = 0 if with_top_p else min(predictors[i : i + width].count(False) for i in range(0, 4 * width, width))
        dropped_prompt = sum(min(drop, prompt - 1 - i) for i in range(0, prompt - 1, width))
        assert compact_batch["response_lengths"][1] == len(mask) - 4 * drop + dropped_prompt
        assert compact_batch["loss_masks"][1].sum().item() == sum(mask)
    logits_opt, _ = head_opt(hidden_opt)
    loss_opt, _, logs_opt = loss_mod.loss_function(
        args, compact_batch, 1, len(tokens_list), logits_opt.transpose(0, 1).contiguous().float()
    )
    loss_opt.backward()
    assert hidden_opt.grad is not None and head_opt.weight.grad is not None

    assert head_opt.seen_rows[0] < head_ref.seen_rows[0]
    torch.testing.assert_close(loss_opt.detach(), loss_ref.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logs_opt["values"], logs_ref["values"], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(hidden_opt.grad, d_hidden_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(head_opt.weight.grad, d_weight_ref, rtol=1e-5, atol=1e-6)
    if not mask and cp_rank == 1:
        assert head_opt.seen_rows == [1] and loss_opt.item() == 0.0
        assert not hidden_opt.grad.any() and not head_opt.weight.grad.any()


@pytest.mark.integration
def test_interleaved_forward_releases_compact_rows_on_failure_before_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(23)
    mpu = FakeMpu(cp_size=2, cp_rank=0)
    cp_utils, loss_mod = load_real_slime_loss(monkeypatch, mpu)
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    hidden_size, vocab_size = 8, 15
    tokens_list = [torch.randint(0, vocab_size, (16,)), torch.randint(0, vocab_size, (12,))]
    response_lengths = [3, 6]
    raw_batch = pack_zigzag_cp(cp_utils, tokens_list, response_lengths, pad_tokens=2)
    packed_len = raw_batch["tokens"].size(1)
    args = base_args()
    head_ref = LinearHead(hidden_size, vocab_size)
    head_opt = LinearHead(hidden_size, vocab_size)
    head_opt.load_state_dict(head_ref.state_dict())
    hidden = torch.randn(packed_len, 1, hidden_size)

    _, ref_out = loss_mod.get_log_probs_and_entropy(
        head_ref(hidden)[0].transpose(0, 1).contiguous().float(),
        args=args,
        unconcat_tokens=raw_batch["unconcat_tokens"],
        total_lengths=raw_batch["total_lengths"],
        response_lengths=raw_batch["response_lengths"],
        with_entropy=True,
    )

    non_last_chunk = torch.nn.Module()
    last_chunk = WrappedChunk(head_opt)
    model_chunks = [non_last_chunk, last_chunk]
    response_logits.install_response_only_logits(model_chunks, args)

    def fake_forward_only(
        f: Callable[..., Any],
        call_args: Namespace,
        model: list[torch.nn.Module],
        _iterators: list[Any],
        _num_mbs: list[int],
    ) -> dict[str, list[torch.Tensor]]:
        del call_args
        # Simulate VP>1: non-last stage calls get_batch without invoking output_layer.
        model_mod.get_batch(None, ["tokens"])
        # Last stage calls get_batch, then output_layer, then immediately runs callback f.
        batch = model_mod.get_batch(None, ["tokens"])
        assert model is model_chunks
        logits, _ = head_opt(hidden)
        if fail:
            raise RuntimeError("stage failed")
        _, result = f(
            logits.transpose(0, 1).contiguous().float(),
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            with_entropy=True,
        )
        return result

    model_mod = types.SimpleNamespace(
        get_batch=lambda _it, _keys: dict(raw_batch),
        forward_only=fake_forward_only,
        loss_function=loss_mod.loss_function,
    )
    response_logits.install_get_batch_hook(model_mod, args)
    response_logits.install_forward_only_hook(model_mod)
    response_logits.install_compact_cp_loss_hooks(loss_mod, model_mod)

    fail = True
    with pytest.raises(RuntimeError, match="stage failed"):
        model_mod.forward_only(loss_mod.get_log_probs_and_entropy, args, model_chunks, [], [1])
    assert not response_logits.STATE.forward_only_compact_queue
    assert response_logits.STATE.forward_only_depth == 0
    fail = False
    opt_out = model_mod.forward_only(loss_mod.get_log_probs_and_entropy, args, model_chunks, [], [1])

    assert head_opt.seen_rows[0] == head_opt.seen_rows[1] < head_ref.seen_rows[0]
    for key in ("log_probs", "entropy"):
        for got, expected in zip(opt_out[key], ref_out[key], strict=True):
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    assert not response_logits.STATE.forward_only_compact_queue
    assert response_logits.STATE.forward_only_depth == 0


@pytest.mark.integration
def test_sequence_parallel_head_gathers_without_double_reduction_and_restores_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(3)
    mpu = FakeMpu(cp_size=1, cp_rank=0)
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    seen_flags: list[tuple[bool, bool]] = []
    gathered_grad_flags: list[bool] = []

    class SpHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sequence_parallel = True
            self.weight = torch.nn.Parameter(torch.randn(11, 6))

        def forward(self, input_: torch.Tensor) -> tuple[torch.Tensor, None]:
            seen_flags.append((self.sequence_parallel, input_.size(0) == 3))
            if input_.size(0) == 99:
                raise RuntimeError("boom")
            return torch.nn.functional.linear(input_, self.weight), None

    def fake_gather(input_: torch.Tensor, tensor_parallel_output_grad: bool = True) -> torch.Tensor:
        gathered_grad_flags.append(tensor_parallel_output_grad)
        return input_.repeat(2, 1, 1)

    mappings = SimpleNamespace(gather_from_sequence_parallel_region=fake_gather)
    tp_mod = SimpleNamespace(mappings=mappings)
    megatron_core = SimpleNamespace(mpu=mpu, tensor_parallel=tp_mod)
    monkeypatch.setitem(sys.modules, "megatron", types.SimpleNamespace(core=megatron_core))
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", tp_mod)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.mappings", mappings)

    head = SpHead()
    assert response_logits.install_response_only_logits([WrappedChunk(head)], base_args()) == 1
    hidden = torch.randn(4, 1, 6, requires_grad=True)
    response_logits.STATE.pending = (torch.tensor([1, 5, 7], dtype=torch.long), None)
    logits, _ = head(hidden)

    assert logits.shape == (3, 1, 11)
    assert gathered_grad_flags == [False]
    assert seen_flags == [(False, True)]
    assert head.sequence_parallel is True

    # Gather repeats the hidden states, so selected rows 1 and 5 both contribute to input 1.
    expected = torch.nn.functional.linear(hidden[[1, 1, 3]], head.weight)
    torch.testing.assert_close(logits, expected)
    logits.sum().backward()
    counts = torch.tensor([0, 2, 0, 1])[:, None, None]
    torch.testing.assert_close(hidden.grad, counts * head.weight.detach().sum(0))

    # Flag is still restored if the underlying head raises.
    response_logits.STATE.pending = (torch.arange(99, dtype=torch.long) % 8, None)
    with pytest.raises(RuntimeError, match="boom"):
        head(hidden)
    assert head.sequence_parallel is True


@pytest.mark.integration
@pytest.mark.parametrize(
    ("args_overrides", "config_overrides", "mtp_process", "head_cls_name", "head_attrs", "expected_reason"),
    [
        ({"enable_mtp_training": True}, {}, False, "LinearHead", {}, "mtp"),
        ({"mtp_num_layers": 1}, {}, False, "LinearHead", {}, "mtp"),
        ({}, {"mtp_num_layers": 2}, False, "LinearHead", {}, "mtp"),
        ({}, {}, True, "LinearHead", {}, "mtp"),
        ({"allgather_cp": True}, {}, False, "LinearHead", {}, "allgather_cp"),
        ({"defer_embedding_wgrad_compute": True}, {}, False, "LinearHead", {}, "defer_embedding_wgrad_compute"),
        ({}, {"defer_embedding_wgrad_compute": True}, False, "LinearHead", {}, "defer_embedding_wgrad_compute"),
        ({"overlap_moe_expert_parallel_comm": True}, {}, False, "LinearHead", {}, "combined_1f1b"),
        ({}, {"overlap_moe_expert_parallel_comm": True}, False, "LinearHead", {}, "combined_1f1b"),
        ({}, {}, False, "LinearForLastLayer", {}, "value_head"),
        (
            {},
            {},
            False,
            "TELMHeadColumnParallelLinear",
            {"sequence_parallel": False},
            "te_head",
        ),
        (
            {},
            {},
            False,
            "TELMHeadColumnParallelLinear",
            {"sequence_parallel": True},
            "te_head",
        ),
        (
            {},
            {},
            False,
            "ColumnParallelLinear",
            {"sequence_parallel": True, "explicit_expert_comm": True},
            "sequence_parallel_no_grad_reduce",
        ),
        (
            {},
            {},
            False,
            "ColumnParallelLinear",
            {"sequence_parallel": True, "disable_grad_reduce": True},
            "sequence_parallel_no_grad_reduce",
        ),
    ],
)
def test_response_only_logits_disables_unsupported_modes(
    monkeypatch: pytest.MonkeyPatch,
    args_overrides: dict[str, object],
    config_overrides: dict[str, object],
    mtp_process: bool,
    head_cls_name: str,
    head_attrs: dict[str, object],
    expected_reason: str,
) -> None:
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    head_cls = type(head_cls_name, (LinearHead,), {})
    head = head_cls(4, 8)
    for attr, value in head_attrs.items():
        setattr(head, attr, value)
    chunk = WrappedChunk(head, config=SimpleNamespace(**config_overrides), mtp_process=mtp_process)
    args = base_args(**args_overrides)

    assert (
        response_logits.response_only_logits_disabled_reason(args, head_owner=response_logits.model_head_owner(chunk))
        == expected_reason
    )
    assert response_logits.install_response_only_logits([chunk], args) == 0
    assert not response_logits.STATE.wrapped_head_ids

    if args_overrides:
        # Enable a real head first so a subsequent flag change cannot pass via an empty registry.
        monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=FakeMpu()))
        live_args = base_args()
        assert response_logits.install_response_only_logits([chunk], live_args) == 1
        raw_batch = pack_cp1([torch.arange(10)], [3])
        model_mod = types.SimpleNamespace(get_batch=lambda _it, _keys: dict(raw_batch))
        response_logits.install_get_batch_hook(model_mod, live_args)
        assert model_mod.get_batch(None, ["tokens"])["total_lengths"] == [4]
        vars(live_args).update(args_overrides)
        result = model_mod.get_batch(None, ["tokens"])
        assert result["total_lengths"] == [10]
        assert result["unconcat_tokens"] == raw_batch["unconcat_tokens"]
        assert response_logits.STATE.pending is None


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.permutations([0, 1, 2, 3]), st.integers(1, 3), st.sampled_from([0.5, 0.8, 1.0, 1.5]))
@example([2, 0, 3, 1], 2, 0.8)
def test_teacher_schedule_preserves_full_vocab_scores_across_sliced_and_reordered_batches(order, split, temperature):
    with pytest.MonkeyPatch.context() as patch:
        check_teacher_schedule(patch, [order[:split], order[split:]], temperature)


def check_teacher_schedule(monkeypatch, schedule, temperature):
    vocab_size = 16
    mpu = FakeMpu(cp_size=1, cp_rank=0)

    class FakeIterator:
        def __init__(self, data: dict[str, Any], indices: list[list[int]]) -> None:
            self.data = data
            self.indices = indices

    candidates = [
        [[5, 6, 1, 2, 3]],
        [[7, 2, 3, 4, 5], [8, 9, 2, 3, 4, 5]],
        [[10, 3, 4, 5, 6]],
    ]

    def make_logits(tokens_list: list[torch.Tensor]) -> torch.Tensor:
        # Distinct hints must change the next-token scores even for identical response suffixes.
        packed = torch.cat([tokens.cumsum(0) for tokens in tokens_list]).float()
        return torch.outer(packed, torch.arange(1, vocab_size + 1).float()).sin()[None]

    def run_teacher(slice_tokens: bool, schedule: list[list[int]]) -> dict[str, list]:
        def fake_forward(callback, args, _model, iterators, _num_mbs):
            collected: dict[str, list[torch.Tensor]] = {}
            data = iterators[0].data
            for sample_indices in iterators[0].indices:
                orig_tokens = [data["tokens"][i] for i in sample_indices]
                orig_responses = [data["response_lengths"][i] for i in sample_indices]
                logits = make_logits(orig_tokens)
                if slice_tokens:
                    # Simulate response-only logits: select rows and hand callback brand-new token tensor slices.
                    segments = []
                    new_tokens = []
                    new_totals = []
                    offset = 0
                    for tokens, response_length in zip(orig_tokens, orig_responses, strict=True):
                        total_length = int(tokens.numel())
                        rel_start = total_length - response_length - 1
                        segments.append(torch.arange(offset + rel_start, offset + total_length))
                        new_tokens.append(tokens[rel_start:total_length].clone())
                        new_totals.append(response_length + 1)
                        offset += total_length
                    logits = logits.index_select(1, torch.cat(segments))
                    call_tokens = new_tokens
                    call_totals = new_totals
                else:
                    call_tokens = orig_tokens
                    call_totals = [int(t.numel()) for t in orig_tokens]
                _, output = callback(
                    logits,
                    args=args,
                    unconcat_tokens=call_tokens,
                    total_lengths=call_totals,
                    response_lengths=orig_responses,
                )
                for key, rows in output.items():
                    collected.setdefault(key, []).extend(rows)
            # Mirror Slime's dynamic-batch unpermutation back to sample order.
            order = [index for group in schedule for index in group]
            unpermuted: dict[str, list[torch.Tensor]] = {}
            for key, values in collected.items():
                restored: list[Any] = [None] * len(values)
                for value, origin in zip(values, order, strict=True):
                    restored[origin] = value
                unpermuted[key] = restored
            return unpermuted

        monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
        monkeypatch.setitem(
            sys.modules, "slime.backends.megatron_utils.data", SimpleNamespace(DataIterator=FakeIterator)
        )
        monkeypatch.setitem(
            sys.modules, "slime.backends.megatron_utils.model", SimpleNamespace(forward_only=fake_forward)
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

        module_name = "reef.train.slime_backend.objectives.openclawrl.teacher"
        monkeypatch.delitem(sys.modules, module_name, raising=False)
        teacher_mod = importlib.import_module(module_name)
        monkeypatch.setattr(teacher_mod, "pack_forward_schedule", lambda _lengths, _budget: schedule)

        actor = SimpleNamespace(
            args=Namespace(
                seq_length=32,
                max_tokens_per_gpu=64,
                rollout_temperature=temperature,
                openclawrl_subset_mode="student",
            ),
            model=None,
            weights_backuper=SimpleNamespace(backup=lambda _tag: None),
            _switch_model=lambda _tag: None,
        )

        rollout_data: dict[str, list] = {
            "tokens": [torch.tensor([1, 2, 3]), torch.tensor([2, 3, 4, 5]), torch.tensor([3, 4, 5, 6])],
            "response_lengths": [1, 2, 2],
            "loss_masks": [torch.ones(1), torch.ones(2), torch.ones(2)],
            "topk_indices": [
                torch.tensor([[0, 1]]),
                torch.tensor([[2, 3], [4, 5]]),
                torch.tensor([[6, 7], [8, 9]]),
            ],
            "teacher_tokens_cand": candidates,
        }
        try:
            teacher_mod.compute_openclaw_teacher_cands(actor, rollout_data)
            # A malformed microbatch consumes its slot. Once exhausted, the schedule cannot be reused.
            if slice_tokens:
                callback = teacher_mod.TeacherRowsAtSelectedIds(
                    [schedule[0]], [rollout_data["topk_indices"][i] for i in [0, 1, 1, 2]]
                )

                def submit(n):
                    callback(
                        torch.zeros(1, 2 * n, 4),
                        args=actor.args,
                        unconcat_tokens=[torch.tensor([1, 2])] * n,
                        total_lengths=[2] * n,
                        response_lengths=[1] * n,
                    )

                with pytest.raises(ValueError, match="packing schedule"):
                    submit(len(schedule[0]) + 1)
                with pytest.raises(RuntimeError, match="more microbatches"):
                    submit(1)
        finally:
            sys.modules.pop(module_name, None)
        return rollout_data

    full = run_teacher(slice_tokens=False, schedule=schedule)
    compact = run_teacher(slice_tokens=True, schedule=schedule)

    for key in (
        "prm_teacher_topk_log_probs_cand",
        "prm_teacher_native_topk_indices_cand",
        "prm_teacher_topk_indices_cand",
    ):
        for got, expected in zip(compact[key], full[key], strict=True):
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    # Both callback paths could share an offset or temperature error. Use unbatched dense logits as an oracle.
    for i, (hints, width, ids) in enumerate(
        zip(candidates, full["response_lengths"], full["topk_indices"], strict=True)
    ):
        # Score one prefix at a time without packing or slicing any concatenated logits.
        prefixes = torch.tensor(
            [[sum(tokens[:end]) for end in range(len(tokens) - width, len(tokens))] for tokens in hints]
        )
        scores = (prefixes[..., None] * torch.arange(1, vocab_size + 1)).float().sin() / temperature
        selected = ids.expand(len(hints), -1, -1)
        expected = scores.log_softmax(-1).gather(-1, selected)
        torch.testing.assert_close(full["prm_teacher_topk_log_probs_cand"][i], expected)
        torch.testing.assert_close(full["prm_teacher_native_topk_indices_cand"][i], scores.topk(ids.size(-1)).indices)
        torch.testing.assert_close(full["prm_teacher_topk_indices_cand"][i], selected)


@given(prompt=st.integers(1, 48), mask=st.lists(st.booleans(), min_size=1, max_size=80), cp_size=st.integers(1, 8))
@example(prompt=2, mask=[False, True, True, False, True, False, True, True], cp_size=2)
@settings(deadline=None)
def test_compaction_keeps_every_trained_target_on_its_original_chunk(
    prompt: int, mask: list[bool], cp_size: int
) -> None:
    new_prompt, keep = response_logits.trained_positions(torch.tensor(mask), prompt, cp_size)
    kept = keep.nonzero().flatten().tolist()
    assert new_prompt >= 1
    assert sum(mask) == sum(mask[i] for i in kept)
    chunks = 1 if cp_size == 1 else 2 * cp_size
    old_width = (prompt + len(mask) + chunks - 1) // chunks
    # A no-op keeps every target on its original chunk too. Count how many prompt or
    # masked predictors each chunk can actually discard without moving its final row.
    removable = [0] * chunks
    for index, trained in enumerate([False] * (prompt - 1) + mask):
        if not trained:
            removable[index // old_width] += 1
    assert new_prompt + len(kept) == prompt + len(mask) - chunks * min(removable)
    new_width = (new_prompt + len(kept) + chunks - 1) // chunks
    for new, old in enumerate(kept):
        assert (prompt + old - 1) // old_width == (new_prompt + new - 1) // new_width


@pytest.mark.parametrize(
    "options",
    [
        {"loss_type": "custom_loss"},
        {"use_opsm": True},
        {"save_debug_train_data": "save"},
        {"custom_pg_loss_reducer_function_path": "reducer"},
        {"skip_response_tokens": 1},
        {"custom_tis_function_path": "tis"},
        {"score_centering": True},
        {"use_score_centering": True},
        {"reef_external_batch_keys": ["aux"]},
        {"custom_pg_loss_function_path": "custom_pg"},
    ],
)
def test_mask_compaction_excludes_position_sensitive_losses_and_scoring(
    options: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=FakeMpu()))
    monkeypatch.setattr(response_logits, "STATE", response_logits.ResponseLogitState())
    raw = pack_cp1([torch.arange(8)], [5])
    raw["loss_masks"] = [torch.tensor([1, 0, 1, 0, 1])]
    raw["advantages"] = [torch.arange(5)]
    model = SimpleNamespace(get_batch=lambda _it, _keys: dict(raw))
    args = base_args()
    head = LinearHead(2, 3)
    hidden = torch.arange(16, dtype=torch.float32).reshape(8, 1, 2)
    response_logits.install_response_only_logits([WrappedChunk(head)], args)
    response_logits.install_get_batch_hook(model, args)

    def projected(keys: list[str], positions: list[int]) -> None:
        batch = model.get_batch(None, keys)
        logits, _ = head(hidden)
        rows = [2 + i for i in positions] + [7]
        torch.testing.assert_close(logits, torch.nn.functional.linear(hidden[rows], head.weight))
        assert batch["advantages"][0].tolist() == positions
        assert batch["unconcat_tokens"][0].tolist() == [2, *(3 + i for i in positions)]
        assert batch["response_lengths"] == [len(positions)]

    training = ["tokens", "rollout_mask_sums"]
    projected(training, [0, 2, 4])
    projected(["tokens", "loss_masks"], list(range(5)))
    vars(args).update(options)
    projected(training, list(range(5)))

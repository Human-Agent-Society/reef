"""Operations over logit rows whose vocabulary is split across the tensor-parallel ranks.

Megatron hands a loss ``[R, V_local]`` logit rows: each tensor-parallel rank
holds one contiguous shard of the vocabulary. Anything that needs the full
distribution (its log-sum-exp, the log-probs at ids that may live on any
shard, the top-K ids) has to reduce across the shards, and its gradient has to
land on the shard that owns each id. These functions take the
tensor-parallel group explicitly and are the identity at world size one, so
CPU tests run them without Megatron. Worker side, torch; the distillation
losses, score centering and the OpenClaw-RL teacher share them.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist


class SumAcrossVocabShards(torch.autograd.Function):
    """Sum per-row partials over the tensor-parallel vocab shards.

    Every rank computes the same total, so the gradient of a replicated loss
    passes through to each rank's partial unchanged.
    """

    @staticmethod
    def forward(ctx: Any, partial: torch.Tensor, tp_group: Any) -> torch.Tensor:
        total = partial.clone()
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=tp_group)
        return total

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


def sum_across_vocab_shards(partial: torch.Tensor, tp_group: Any, tp_world: int) -> torch.Tensor:
    """``partial`` summed over the vocab shards, differentiable; the identity at world size one."""
    if tp_world <= 1:
        return partial
    return SumAcrossVocabShards.apply(partial, tp_group)


def global_log_sum_exp(
    logits: torch.Tensor, tp_group: Any, tp_world: int, *, keep_shift: bool = False
) -> torch.Tensor:
    """log-sum-exp over the full vocabulary of ``[R, V_local]`` logit rows, differentiable.

    With keep_shift, return two columns (maximum, shifted log denominator) for reuse in log-probs.
    """
    row_max, log_sum = log_sum_exp_parts(logits, tp_group, tp_world)
    if keep_shift:
        return torch.stack((row_max, log_sum), dim=1)
    return row_max + log_sum


def subtract_log_normalizer(raw: torch.Tensor, normalizer: torch.Tensor) -> torch.Tensor:
    """Accept the two-column cache or the original scalar log-sum-exp per row."""
    if normalizer.ndim == 1:
        return raw - normalizer[:, None]
    if normalizer.shape[1] == 2:
        return (raw - normalizer[:, :1]) - normalizer[:, 1:]
    return raw - normalizer


def log_sum_exp_parts(
    logits: torch.Tensor, tp_group: dist.ProcessGroup | None, tp_world: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the shift separate so that a large common offset cannot round away the log denominator."""
    row_max = logits.detach().max(dim=-1).values
    if tp_world > 1:
        dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)
    shard_sum = (logits - row_max[:, None]).exp().sum(dim=-1)
    return row_max, sum_across_vocab_shards(shard_sum, tp_group, tp_world).log()


class GatherAcrossVocabShards(torch.autograd.Function):
    """Rows' values at global vocab ids that may live on any shard.

    Forward: every rank gathers the ids it holds, zeroes the rest, and the
    all-reduce assembles the full rows on every rank. Backward: the gradient
    of the replicated result lands on the owning shard's positions.
    """

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, ids: torch.Tensor, tp_group: Any, tp_world: int, tp_rank: int) -> Any:
        v_local = rows.size(-1)
        shard_start = tp_rank * v_local
        in_shard = (ids >= shard_start) & (ids < shard_start + v_local)
        local_ids = (ids - shard_start).clamp(min=0, max=v_local - 1)
        gathered = torch.gather(rows, dim=-1, index=local_ids)
        gathered = torch.where(in_shard, gathered, torch.zeros_like(gathered))
        if tp_world > 1:
            dist.all_reduce(gathered, op=dist.ReduceOp.SUM, group=tp_group)
        ctx.save_for_backward(in_shard, local_ids)
        ctx.rows_shape = rows.shape
        ctx.rows_dtype = rows.dtype
        ctx.rows_device = rows.device
        return gathered

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        in_shard, local_ids = ctx.saved_tensors
        masked_grad = torch.where(in_shard, grad_output, torch.zeros_like(grad_output))
        grad_rows = torch.zeros(ctx.rows_shape, dtype=ctx.rows_dtype, device=ctx.rows_device)
        grad_rows.scatter_add_(-1, local_ids, masked_grad.to(ctx.rows_dtype))
        return grad_rows, None, None, None, None


class VocabParallelGlobalLSE(torch.autograd.Function):
    """Numerically-stable global LSE over the FULL vocab dim, TP-aware.

    Values: ``logits`` is ``[R, V_local]`` (vocab dim is TP-sharded); returns float32 ``[R, 1]`` where
    ``lse[r] = log sum_{v=0..V-1} exp(logits_global[r, v])``.
    Purpose: shared global LSE autograd kernel for OpenClaw-RL and batched log-prob computation.
    """

    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, tp_group: Any, tp_world: int, keep_shift: bool = False
    ) -> torch.Tensor:
        logits_f = logits.float()
        row_max = logits_f.max(dim=-1, keepdim=True).values
        if tp_world > 1:
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)
        shifted = logits_f - row_max
        sum_exp = shifted.exp().sum(dim=-1, keepdim=True)
        if tp_world > 1:
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)
        log_sum = sum_exp.clamp_min(1e-30).log()
        ctx.save_for_backward(logits, row_max, log_sum)
        if keep_shift:
            return torch.cat((row_max, log_sum), dim=1)
        return row_max + log_sum

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        logits, row_max, log_sum = ctx.saved_tensors
        softmax_local = (logits.float() - row_max - log_sum).exp()
        # The first column, when present, is a detached shift. Only the log denominator carries a gradient.
        grad_in = grad_out[:, -1:] * softmax_local
        return (grad_in.to(logits.dtype),) + (None,) * (len(ctx.needs_input_grad) - 1)


def vocab_parallel_global_lse(logits_chunk: torch.Tensor, tp_group: Any, *, keep_shift: bool = False) -> torch.Tensor:
    """Global LSE over the full vocab, TP-aware (autograd-connected), returning FP32 ``[R, 1]`` or two columns with keep_shift."""
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    return VocabParallelGlobalLSE.apply(logits_chunk, tp_group, tp_world, keep_shift)


def gather_raw_logits_at_ids(
    logits: torch.Tensor, ids: torch.Tensor, tp_group: Any, tp_world: int, tp_rank: int
) -> torch.Tensor:
    """Gather raw global logits at ``ids`` (``[R, K]``) from ``[R, V_local]`` vocab shards."""
    return GatherAcrossVocabShards.apply(logits, ids, tp_group, tp_world, tp_rank)


def gather_log_probs_at_ids(
    logits: torch.Tensor,
    ids: torch.Tensor,
    tp_group: Any,
    tp_world: int,
    tp_rank: int,
    *,
    log_sum_exp: torch.Tensor | None = None,
) -> torch.Tensor:
    """Log-probs over the full vocabulary at global ``ids`` (``[R, K]``) of ``[R, V_local]`` logit rows.

    Differentiable and replicated: every rank returns the same values, so a
    loss built on them must be computed identically on every rank. When
    ``log_sum_exp`` (``[R]`` or a two-column cache) is supplied, it is reused instead of running a
    second full-vocabulary reduction.
    """
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    raw = gather_raw_logits_at_ids(logits, ids, tp_group, tp_world, tp_rank)
    if log_sum_exp is not None:
        return subtract_log_normalizer(raw, log_sum_exp)
    row_max, log_sum = log_sum_exp_parts(logits, tp_group, tp_world)
    return (raw - row_max[:, None]) - log_sum[:, None]


def merge_topk_shards(
    local_values: torch.Tensor, local_ids: torch.Tensor, k: int, tp_group: Any, tp_world: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global top-``k`` values and ids merged across tensor-parallel vocab shards."""
    if tp_world > 1:
        values_per_rank = [torch.empty_like(local_values) for _ in range(tp_world)]
        ids_per_rank = [torch.empty_like(local_ids) for _ in range(tp_world)]
        dist.all_gather(values_per_rank, local_values.contiguous(), group=tp_group)
        dist.all_gather(ids_per_rank, local_ids.contiguous(), group=tp_group)
        values = torch.cat(values_per_rank, dim=-1)
        ids = torch.cat(ids_per_rank, dim=-1)
    else:
        values, ids = local_values, local_ids
    top_values, best = torch.topk(values, k=k, dim=-1)
    return top_values, torch.gather(ids, dim=-1, index=best)


def native_topk_ids(rows: torch.Tensor, k: int, tp_group: Any, tp_world: int, tp_rank: int) -> torch.Tensor:
    """The global ids of the ``k`` largest values per row of ``[R, V_local]`` rows."""
    v_local = rows.size(-1)
    local_values, local_index = torch.topk(rows, k=min(k, v_local), dim=-1)
    local_ids = local_index + tp_rank * v_local
    return merge_topk_shards(local_values, local_ids, k, tp_group, tp_world)[1]


def split_response_rows(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    apply_temperature: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per sample, ``(rows, tokens)`` cut from packed ``[1, T, V]`` logits in one ``torch.split``.

    Taking one slice ``logits[start - 1 : end - 1]`` per sample makes autograd allocate and sum a full ``[T, V]``
    gradient tensor for every sample in backward. Cutting all non-overlapping response spans of a context-parallel=1
    packed micro-batch in one ``torch.split`` (and using one slice at a single sample) yields identical forward views
    whose backward concatenates into one ``[T, V]`` gradient. Delegates to Slime's ``get_responses`` when context
    parallelism is active or when CPU batch adapters pass 2D pre-sliced logits.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_responses

    cp_world_fn = getattr(mpu, "get_context_parallel_world_size", None)
    cp_size = cp_world_fn() if cp_world_fn is not None else 1
    if cp_size != 1 or logits.dim() != 3 or logits.size(0) != 1:
        return list(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=list(unconcat_tokens),
                total_lengths=list(total_lengths),
                response_lengths=list(response_lengths),
                apply_temperature=apply_temperature,
            )
        )

    samples = list(zip(unconcat_tokens, total_lengths, response_lengths, strict=False))
    if not samples:
        return []

    logits_2d = logits.squeeze(0)
    rollout_temperature = getattr(args, "rollout_temperature", 1.0)
    if apply_temperature and rollout_temperature not in (None, 1.0):
        logits_2d = logits_2d.div(rollout_temperature)

    total_rows = logits_2d.size(0)
    if len(samples) == 1:
        tokens, total_length, response_length = samples[0]
        row_end = total_length - 1
        row_start = row_end - response_length
        if 0 <= row_start <= row_end <= total_rows:
            token_slice = tokens[-response_length:] if response_length > 0 else tokens[:0]
            return [(logits_2d[row_start:row_end], token_slice)]
        return list(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=list(unconcat_tokens),
                total_lengths=list(total_lengths),
                response_lengths=list(response_lengths),
                apply_temperature=apply_temperature,
            )
        )

    split_sizes: list[int] = []
    response_part_indices: list[int] = []
    token_slices: list[torch.Tensor] = []
    cursor = 0
    seq_end = 0
    for tokens, total_length, response_length in samples:
        seq_end += total_length
        row_end = seq_end - 1
        row_start = row_end - response_length
        if row_start < cursor or row_end < row_start or row_end > total_rows:
            return list(
                get_responses(
                    logits,
                    args=args,
                    unconcat_tokens=list(unconcat_tokens),
                    total_lengths=list(total_lengths),
                    response_lengths=list(response_lengths),
                    apply_temperature=apply_temperature,
                )
            )
        split_sizes.append(row_start - cursor)
        response_part_indices.append(len(split_sizes))
        split_sizes.append(row_end - row_start)
        token_slices.append(tokens[-response_length:] if response_length > 0 else tokens[:0])
        cursor = row_end
    split_sizes.append(total_rows - cursor)
    parts = logits_2d.split(split_sizes, dim=0)
    return [
        (parts[part_index], token_slice)
        for part_index, token_slice in zip(response_part_indices, token_slices, strict=True)
    ]


__all__ = [
    "GatherAcrossVocabShards",
    "VocabParallelGlobalLSE",
    "gather_log_probs_at_ids",
    "gather_raw_logits_at_ids",
    "global_log_sum_exp",
    "merge_topk_shards",
    "native_topk_ids",
    "split_response_rows",
    "subtract_log_normalizer",
    "sum_across_vocab_shards",
    "vocab_parallel_global_lse",
]

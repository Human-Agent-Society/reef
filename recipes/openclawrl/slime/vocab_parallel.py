"""GPU workers: the student's log-probabilities at chosen vocabulary ids, when tensor parallelism splits the vocabulary.

With tensor parallelism each rank holds one shard of the vocabulary dimension of the logits. The distillation term
(``distillation.py``) needs the student's log-probability at K ids of the whole vocabulary:
``log pi(v) = logits[v] - log sum_u exp(logits[u])``. This module gives the two halves, each connected to autograd:
``gather_student_raw_logits_at_indices`` (the raw logits at the ids) and ``vocab_parallel_global_lse`` (the
log-sum-exp over the whole vocabulary). Both come from upstream's ``hint_opd_loss.py``, with the tensor arithmetic
unchanged.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class VocabParallelGatherRawLogits(torch.autograd.Function):
    """Single-pass raw-logit gather at K global vocab indices, TP-sharded.

    Forward:
        logits:     ``[R, V_local]`` (vocab dim is TP-sharded).
        idx_global: ``[R, K]`` global vocab ids in ``[0, V)``.

        Returns ``raw ∈ [R, K]`` where ``raw[r,k] = logits_global[r, idx[r,k]]``,
        reconstructed across TP via a single all_reduce(SUM) on the masked
        per-rank gather (off-shard entries contribute 0).

    Backward:
        ``∂L/∂logits[r,v] = sum_k g[r,k] · 1{v == idx[r,k] && in_shard}``
        Implemented via scatter_add on the rank's local logits region.

    Memory: saves only ``[R, K]`` index data + the ``in_shard`` mask; the
    raw-logit slice itself is rederived from the saved ``logits`` ref via
    a tiny gather. For training-time use the activation cost is O(R*K)
    instead of O(R*V_local).
    """

    @staticmethod
    def forward(ctx, logits, idx_global, tp_group, tp_world, tp_rank):
        V_local = logits.size(-1)
        shard_lo = tp_rank * V_local

        in_shard = (idx_global >= shard_lo) & (idx_global < shard_lo + V_local)
        idx_local = (idx_global - shard_lo).clamp(min=0, max=V_local - 1)
        gathered = torch.gather(logits, dim=-1, index=idx_local)  # [R, K]
        gathered_masked = torch.where(in_shard, gathered, torch.zeros_like(gathered))
        if tp_world > 1:
            dist.all_reduce(gathered_masked, op=dist.ReduceOp.SUM, group=tp_group)

        ctx.save_for_backward(idx_local, in_shard)
        ctx.logits_shape = logits.shape
        ctx.logits_dtype = logits.dtype
        ctx.logits_device = logits.device
        ctx.tp_world = tp_world
        return gathered_masked  # [R, K]

    @staticmethod
    def backward(ctx, grad_out):
        idx_local, in_shard = ctx.saved_tensors
        # Mask the incoming grad to only this rank's shard, then scatter into the
        # rank-local logits gradient. Off-shard contributions are zeroed.
        masked_grad = torch.where(in_shard, grad_out, torch.zeros_like(grad_out))
        grad_input = torch.zeros(ctx.logits_shape, dtype=ctx.logits_dtype, device=ctx.logits_device)
        grad_input.scatter_add_(dim=-1, index=idx_local, src=masked_grad.to(ctx.logits_dtype))
        return grad_input, None, None, None, None


def gather_student_raw_logits_at_indices(
    logits_chunk: torch.Tensor,
    indices: torch.Tensor,
    tp_group,
) -> torch.Tensor:
    """Gather raw global logits at ``indices`` (autograd-connected)."""
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    return VocabParallelGatherRawLogits.apply(logits_chunk, indices, tp_group, tp_world, tp_rank)


class VocabParallelGlobalLSE(torch.autograd.Function):
    """Numerically-stable global LSE over the FULL vocab dim, TP-aware.

    Forward:
        logits:    ``[R, V_local]``  (vocab dim is TP-sharded).
        Returns ``lse ∈ [R, 1]`` where
            ``lse[r] = log sum_{v=0..V-1} exp(logits_global[r, v])``.

    Backward:
        ``∂L/∂logits[r, v] = grad_out[r, 0] * softmax_global(r, v)``.
        Locally, ``softmax_global(r, v) = exp(logits[r, v] - lse[r])`` for
        v in this rank's shard. Each TP rank scatters its own local-shard
        softmax, which together reconstruct the global softmax gradient.

    Memory: backward materializes ``[R, V_local]`` softmax probabilities.
    This is unavoidable for a faithful global ratio.
    """

    @staticmethod
    def forward(ctx, logits, tp_group, tp_world):
        logits_f = logits.float()
        row_max = logits_f.max(dim=-1, keepdim=True).values  # [R, 1]
        if tp_world > 1:
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)
        shifted = logits_f - row_max
        sum_exp = shifted.exp().sum(dim=-1, keepdim=True)  # [R, 1] local
        if tp_world > 1:
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)
        lse = row_max + sum_exp.clamp_min(1e-30).log()  # [R, 1]

        ctx.save_for_backward(logits, lse)
        return lse

    @staticmethod
    def backward(ctx, grad_out):
        # grad_out: [R, 1].   d(lse)/d(logits[v]) = global softmax(v).
        # Local-shard softmax = exp(logits - global_lse). Multiplying by
        # grad_out broadcasts [R, 1] across the local vocab dim.
        logits, lse = ctx.saved_tensors
        softmax_local = (logits.float() - lse).exp()  # [R, V_local]
        grad_in = grad_out * softmax_local
        return grad_in.to(logits.dtype), None, None


def vocab_parallel_global_lse(
    logits_chunk: torch.Tensor,
    tp_group,
) -> torch.Tensor:
    """Global LSE over the full vocab, TP-aware (autograd-connected).

    Returns ``[R, 1]`` in float32. Use to convert raw logits to global
    log-probabilities: ``log pi(v) = logits[v] - global_lse``.
    """
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    return VocabParallelGlobalLSE.apply(logits_chunk, tp_group, tp_world)

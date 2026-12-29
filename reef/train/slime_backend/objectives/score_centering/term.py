"""The worker side of score centering: the correction term and the wrapper that adds it to a family's loss.

:func:`centering_term` computes the per-token term on replicated log-probs;
:func:`score_centering_term` gathers the trainer's log-probs at the sampler's
head ids across the tensor-parallel vocab shards
(:func:`~reef.train.slime_backend.vocab_parallel.gather_log_probs_at_ids`)
and reduces the term with the same per-sample mean the
family's loss uses. :func:`add_score_centering` adds it to that loss; the
worker hook installs it around Slime's ``policy_loss_function`` or, for a
custom loss, through :func:`score_centered_custom_loss`. The kernel takes
plain tensors, so the CPU tests check it against a full-vocabulary reference.
Megatron and Slime are imported where the term runs.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from reef.train.slime_backend.objectives.base import PolicyGradientWeight
from reef.train.slime_backend.objectives.loss_families import resolve_args_loss_family
from reef.train.slime_backend.objectives.score_centering import (
    TOPK_INDICES_KEY,
    TOPK_LOG_PROBS_KEY,
    ScoreCentering,
    settings_from_args,
)
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids


@dataclass(frozen=True)
class CenteringTerm:
    """The per-token term and the per-token quantities the step reports, all ``[R]``.

    ``correction`` is the L1 norm of the centering coefficients
    ``q_v f(p_v / q_v) - alpha p_v``; ``tail_clipped`` marks positions where
    either tail mass fell below ``min_tail_mass``.
    """

    term: torch.Tensor
    correction: torch.Tensor
    sampler_head_mass: torch.Tensor
    trainer_head_mass: torch.Tensor
    tail_ratio: torch.Tensor
    tail_clipped: torch.Tensor


def importance_weight(ratio: torch.Tensor, weight: PolicyGradientWeight) -> torch.Tensor:
    """``f(r)`` of a declared policy-gradient weight, elementwise."""
    if weight.kind == "truncated":
        return ratio.clamp(max=weight.upper)
    if weight.kind == "masked":
        inside = (ratio > weight.lower) & (ratio < weight.upper)
        return torch.where(inside, ratio, torch.zeros_like(ratio))
    return torch.ones_like(ratio)


def tail_mass(log_probs: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    """Subtract the other candidates from the complement of the largest log probability.

    Even float64 exp can round the largest probability to one before we take its complement.
    """
    if log_probs.size(-1) == 1:
        return -log_probs[:, 0].expm1()
    largest, index = log_probs.max(dim=-1, keepdim=True)
    others = probabilities.scatter(-1, index, 0.0)
    return -largest[:, 0].expm1() - others.sum(dim=-1)


def centering_term(
    trainer_head_log_probs: torch.Tensor,
    sampler_head_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    weight: PolicyGradientWeight,
    min_tail_mass: float,
) -> CenteringTerm:
    """``A * sum_head sg[q_v f(p_v / q_v) - alpha p_v] * log p_v`` per position.

    ``trainer_head_log_probs`` (``[R, K]``, differentiable) are the trainer's
    full-vocabulary log-probs at the sampler's head ids, and
    ``sampler_head_log_probs`` the recorded ones. Every coefficient is
    detached. Added to a loss whose gradient is ``-A f(r_y) grad log p_y``,
    the sum has the gradient ``-A (f(r_y) s_y - sum_head (q_v f(r_v) -
    alpha p_v) s_v)``: the loss's weighted score, centered under the sampler.
    """
    dtype = torch.promote_types(trainer_head_log_probs.dtype, torch.float32)
    trainer_head = trainer_head_log_probs.to(dtype)
    # Every coefficient below is detached, so widening the arithmetic changes no gradient semantics, only
    # how much precision survives to reach the graph. It has to be widened: a head that covers nearly all
    # of the distribution, which is the ordinary case and the one the correction is most useful in, makes
    # ``1 - head_mass`` cancel catastrophically in float32, and the tail ratio and the coefficients then
    # carry that error. On already-rounded float32 log-probs with a tail near the floor the term drifts by
    # 5e-3 and its gradient by 1.6% against the same formula in float64.
    accumulate = torch.promote_types(dtype, torch.float64)
    with torch.no_grad():
        sampler_log_probs = sampler_head_log_probs.to(accumulate)
        sampler_head_probs = sampler_log_probs.exp()
        trainer_log_probs = trainer_head.detach().to(accumulate)
        trainer_head_probs = trainer_log_probs.exp()
        sampler_head_mass = sampler_head_probs.sum(dim=-1)
        trainer_head_mass = trainer_head_probs.sum(dim=-1)
        # If the floor exceeds sqrt(eps), rounding a mass near one costs at most sqrt(eps)
        # in relative precision at the floor. Keep the usual reduction on that path.
        if min_tail_mass >= torch.finfo(accumulate).eps ** 0.5:
            sampler_tail = 1.0 - sampler_head_mass
            trainer_tail = 1.0 - trainer_head_mass
        else:
            sampler_tail = tail_mass(sampler_log_probs, sampler_head_probs)
            trainer_tail = tail_mass(trainer_log_probs, trainer_head_probs)
        tail_clipped = (sampler_tail < min_tail_mass) | (trainer_tail < min_tail_mass)
        tail_ratio = sampler_tail.clamp(min=min_tail_mass) / trainer_tail.clamp(min=min_tail_mass)
        # A tail token's ratio p / q is 1 / rho under the q = rho p approximation.
        alpha = tail_ratio * importance_weight(1.0 / tail_ratio, weight)
        head_weight = importance_weight((trainer_log_probs - sampler_log_probs).exp(), weight)
        coefficients = (sampler_head_probs * head_weight - alpha[:, None] * trainer_head_probs).to(dtype)
    return CenteringTerm(
        term=advantages.to(dtype) * (coefficients * trainer_head).sum(dim=-1),
        correction=coefficients.abs().sum(dim=-1),
        sampler_head_mass=sampler_head_mass.to(dtype),
        trainer_head_mass=trainer_head_mass.to(dtype),
        tail_ratio=tail_ratio.to(dtype),
        tail_clipped=tail_clipped.to(dtype),
    )


def score_centering_term(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    weight: PolicyGradientWeight,
    settings: ScoreCentering,
    *,
    responses: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    global_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The reduced term of one micro-batch and its metrics, as sums of per-sample means.

    When ``responses`` is supplied it is reused instead of calling ``get_responses``. When ``global_lse`` (``[sum(R)]``)
    is supplied it is reused by ``gather_log_probs_at_ids`` instead of running another full-vocabulary reduction.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_responses

    if mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("score centering supports context parallel = 1 only")
    for key in ("advantages", TOPK_INDICES_KEY, TOPK_LOG_PROBS_KEY):
        if batch.get(key) is None:
            raise ValueError(f"score centering needs {key} in the batch")
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0

    response_rows = (
        responses
        if responses is not None
        else list(
            get_responses(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
            )
        )
    )
    row_chunks: list[torch.Tensor] = []
    head_id_chunks: list[torch.Tensor] = []
    head_lp_chunks: list[torch.Tensor] = []
    advantage_chunks: list[torch.Tensor] = []
    for index, ((rows, _), head_ids, head_log_probs, advantages) in enumerate(
        zip(response_rows, batch[TOPK_INDICES_KEY], batch[TOPK_LOG_PROBS_KEY], batch["advantages"], strict=True)
    ):
        if head_ids.dim() != 2 or head_ids.size(0) != rows.size(0) or head_ids.size(-1) != settings.top_k:
            raise ValueError(
                f"score centering sample {index} has a {tuple(head_ids.shape)} head for a {rows.size(0)}-token "
                f"response and top_k={settings.top_k}"
            )
        vocab_size = rows.size(-1) * tp_world
        # Check bounds on CPU before transfer so GPU tensors do not trigger a per-sample D2H sync.
        if head_ids.device.type == "cpu" and head_ids.numel() and int(head_ids.max()) >= vocab_size:
            raise ValueError(f"score centering sample {index} names a token id outside the {vocab_size}-token vocab")
        device = rows.device
        row_chunks.append(rows)
        head_id_chunks.append(head_ids.to(device=device, dtype=torch.long))
        head_lp_chunks.append(head_log_probs.to(device=device))
        advantage_chunks.append(advantages.to(device=device))
    if not row_chunks or sum(chunk.size(0) for chunk in row_chunks) == 0:
        zero = sum_of_sample_mean(logits.new_zeros((0,), dtype=torch.float32))
        metrics = {
            "score_centering_term": zero.detach().clone(),
            "score_centering_correction_l1": zero.detach().clone(),
            "score_centering_sampler_head_mass": zero.detach().clone(),
            "score_centering_trainer_head_mass": zero.detach().clone(),
            "score_centering_tail_ratio": zero.detach().clone(),
            "score_centering_tail_clipped": zero.detach().clone(),
        }
        return zero, metrics
    all_rows = torch.cat(row_chunks, dim=0)
    all_head_ids = torch.cat(head_id_chunks, dim=0)
    all_head_log_probs = torch.cat(head_lp_chunks, dim=0)
    all_advantages = torch.cat(advantage_chunks, dim=0)
    batched = centering_term(
        gather_log_probs_at_ids(all_rows, all_head_ids, tp_group, tp_world, tp_rank, log_sum_exp=global_lse),
        all_head_log_probs,
        all_advantages,
        weight,
        settings.min_tail_mass,
    )
    term = sum_of_sample_mean(batched.term)
    metrics = {
        "score_centering_term": term.detach().clone(),
        "score_centering_correction_l1": sum_of_sample_mean(batched.correction),
        "score_centering_sampler_head_mass": sum_of_sample_mean(batched.sampler_head_mass),
        "score_centering_trainer_head_mass": sum_of_sample_mean(batched.trainer_head_mass),
        "score_centering_tail_ratio": sum_of_sample_mean(batched.tail_ratio),
        "score_centering_tail_clipped": sum_of_sample_mean(batched.tail_clipped),
    }
    return term, metrics


def add_score_centering(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    loss: torch.Tensor,
    log: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The family's micro-batch ``loss`` and ``log`` with the term added, reduced like the loss."""
    settings = settings_from_args(args)
    if settings is None:
        raise RuntimeError("score centering was installed but --score-centering is off")
    weight = resolve_args_loss_family(args).policy_gradient_weight(args)
    if weight is None:
        raise RuntimeError(f"loss family {args.loss_family!r} declares no policy-gradient weight to center")
    term, metrics = score_centering_term(args, batch, logits, sum_of_sample_mean, weight, settings)
    total = loss + term
    combined = {**log, **metrics}
    if "loss" in log:
        combined["loss"] = total.detach().clone()
    return total, combined


def score_centered_custom_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``--custom-loss-function-path`` of a custom-loss family with score centering: its loss plus the term."""
    from slime.utils.misc import load_function

    loss, log = load_function(args.reef_score_centering_base_loss_path)(args, batch, logits, sum_of_sample_mean)
    return add_score_centering(args, batch, logits, sum_of_sample_mean, loss, log)


__all__ = [
    "CenteringTerm",
    "add_score_centering",
    "centering_term",
    "importance_weight",
    "score_centered_custom_loss",
    "score_centering_term",
]

"""Reduce response-token divergences to a distillation loss and its metrics.

Each distillation worker supplies its own divergences. These helpers choose
the active tokens, correct for differences between sampling and training
probabilities, and weight the samples. Slime supplies the reduction over
the active tokens and divides the result by the global batch size.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import Any

import torch


def token_importance_weights(
    student_log_probs: torch.Tensor, rollout_log_probs: torch.Tensor, cap: float
) -> torch.Tensor:
    """Detached, capped per-token correction from the sampling engine to the current policy."""
    log_ratio = (student_log_probs - rollout_log_probs).detach().clamp(min=-20.0, max=20.0)
    return log_ratio.to(torch.promote_types(log_ratio.dtype, torch.float32)).exp().clamp(max=cap)


def sequence_importance_weight(
    student_log_probs: torch.Tensor,
    rollout_log_probs: torch.Tensor,
    loss_mask: torch.Tensor,
    cap: float,
) -> torch.Tensor:
    """The truncated importance-sampling weight of one sample.

    Per token, ``min(pi_theta(y_t) / pi_rollout(y_t), cap)``; the weight is
    its mean over the trained response tokens. It corrects the mismatch
    between the rollout engine and the trainer (and, on Reef, any admitted
    staleness), the way TRL's ``vllm_importance_sampling_correction`` and the
    SDFT reference do.
    """
    log_ratio = student_log_probs - rollout_log_probs
    ratio = log_ratio.to(torch.promote_types(log_ratio.dtype, torch.float32)).exp().clamp(max=cap)
    mask = loss_mask.to(ratio.dtype)
    return (ratio * mask).sum() / mask.sum().clamp(min=1.0)


def leave_out_first_response_tokens(
    args: Namespace,
    batch: dict[str, Any],
    token_count: int,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[list[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
    """The loss masks and the per-sample mean that leave the first ``token_count`` response tokens out.

    Returns ``(loss_masks, sum_of_sample_mean)``. With ``token_count`` 0 they are the batch's masks and the
    given reduction. Else the masks are copies whose first ``token_count`` entries are 0, and the reduction is
    Slime's over those masks: the tokens leave the loss and the denominator of each sample's mean, as in the
    SDFT reference. The batch's own masks stay as they are.
    """
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    loss_masks = batch["loss_masks"]
    if token_count > 0:
        loss_masks = [mask.clone() for mask in loss_masks]
        for mask in loss_masks:
            mask[:token_count] = 0
        sum_of_sample_mean = get_sum_of_sample_mean(
            batch["total_lengths"], batch["response_lengths"], loss_masks, None, args.calculate_per_token_loss
        )
    return loss_masks, sum_of_sample_mean


def batch_sample_weights(batch: dict[str, Any]) -> Sequence[float]:
    """The weight of each sample's mean in the loss, from the wire row: 1 for an ordinary sample.

    ``RuntimeError``: the batch holds no weights, so the driver did not build it from the family's wire row.
    """
    sample_weights = batch.get("distill_sample_weights")
    if sample_weights is None:
        raise RuntimeError("distill_sample_weights is missing: the driver did not build this batch from the wire row")
    return sample_weights


def truncated_importance_weights(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    loss_masks: list[torch.Tensor],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    *,
    cap: float,
    level: str,
    student_log_probs: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor] | None, dict[str, torch.Tensor]]:
    """Per sample, the truncated importance weight ``min(p / q, cap)`` of its response, and the weights' metrics.

    ``p`` is the probability that the current weights give a sampled token, read from ``student_log_probs`` when
    supplied so the loss avoids a second full-vocabulary log-softmax pass. ``q`` is the probability of the
    sampler that generated the token, from the shared column for a complete batch or the distillation
    columns for recorded rows of a mixed batch. Only an unrecorded row uses the probability under the
    weights of the job's start: ``batch["log_probs"]`` when the actor computed it, else this step's own
    values, which give a weight of 1. When ``student_log_probs`` is supplied,
    those detached values are reused instead of calling ``get_log_probs_and_entropy``.
    At the ``token`` level a sample's weight is ``[R]``, one value for each token
    (:func:`token_importance_weights`). At the ``sequence`` level it is one number, the mean over the tokens
    that ``loss_masks`` keeps (:func:`sequence_importance_weight`). The weights carry no gradient.

    Returns ``(weights, metrics)``. A ``cap`` of 0 turns the correction off: the value is ``(None, {})``.
    Each metric is a sum of per-sample means, as ``sum_of_sample_mean`` gives it: the weight, the log-probability
    of the sampled tokens now and under ``q``, and the absolute difference of the two. A sequence weight counts
    at each token of its sample, so a per-token reduction weights it by the sample's token count.
    """
    if not cap > 0:
        return None, {}
    with torch.no_grad():
        if student_log_probs is not None:
            per_sample_log_probs = [values.detach() for values in student_log_probs]
        else:
            from slime.backends.megatron_utils.loss import get_log_probs_and_entropy

            _, outputs = get_log_probs_and_entropy(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
                with_entropy=False,
            )
            per_sample_log_probs = outputs["log_probs"]
        sampler_log_probs = batch.get("rollout_log_probs")
        if sampler_log_probs:
            # The sampler's own log-probabilities: the weight corrects the difference between sampler and trainer.
            rollout_log_probs = sampler_log_probs
        else:
            # The weights of the job's start: the actor's values when it computed them, else this step's own,
            # which are the same, as a distill family trains one optimizer step per rollout.
            rollout_log_probs = batch.get("log_probs") or per_sample_log_probs
            recorded = batch.get("distill_sampler_log_probs")
            present = batch.get("distill_sampler_present")
            if recorded is not None or present is not None:
                if recorded is None or present is None:
                    raise ValueError("mixed sampler probabilities and row availability must travel together")
                rollout_log_probs = [
                    sampler if available else trainer
                    for sampler, available, trainer in zip(recorded, present, rollout_log_probs, strict=True)
                ]
        if level == "token":
            # This is the correction's own f(p / q) = min(p / q, cap); the clamp on the log ratio only
            # moves ratios below about 2e-9, where the weight is negligible and exp would underflow.
            weights = [
                token_importance_weights(student, rollout, cap)
                for student, rollout in zip(per_sample_log_probs, rollout_log_probs, strict=True)
            ]
        else:
            weights = [
                sequence_importance_weight(student, rollout, mask, cap)
                for student, rollout, mask in zip(per_sample_log_probs, rollout_log_probs, loss_masks, strict=True)
            ]
        student_log_probs_cat = torch.cat(per_sample_log_probs, dim=0).float()
        engine_log_probs = torch.cat(rollout_log_probs, dim=0).float()
    # Slime sums a micro-batch's metrics over its samples and divides the
    # step's total by the global batch size, so every value here is a sum
    # of per-sample means, as ``sum_of_sample_mean`` produces.
    metrics: dict[str, torch.Tensor] = {}
    if level == "token":
        metrics["distill_is_weight"] = sum_of_sample_mean(torch.cat(weights))
    else:
        metrics["distill_is_weight"] = sum_of_sample_mean(
            torch.cat(
                [weight.expand_as(student) for weight, student in zip(weights, per_sample_log_probs, strict=True)]
            )
        )
    # How far the trainer's probabilities are from ``q`` on the trained tokens.
    metrics["distill_student_log_prob"] = sum_of_sample_mean(student_log_probs_cat)
    metrics["distill_rollout_log_prob"] = sum_of_sample_mean(engine_log_probs)
    metrics["distill_log_prob_abs_diff"] = sum_of_sample_mean((student_log_probs_cat - engine_log_probs).abs())
    return weights, metrics


def sum_of_weighted_sample_means(
    divergences: list[torch.Tensor],
    importance_weights: list[torch.Tensor] | None,
    sample_weights: Sequence[float],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    logits: torch.Tensor,
) -> torch.Tensor:
    """The loss of the micro-batch: the sum over its samples of each sample's weighted mean token divergence.

    A sample's ``[R]`` divergences are multiplied by its importance weight, unless ``importance_weights`` is
    None, and by its sample weight. ``sum_of_sample_mean`` then takes each sample's mean over its trained tokens
    and adds the means. Slime's outer loss function divides the sum by the step's global batch size. A
    micro-batch without response tokens gives a zero that still depends on ``logits``, so its backward pass runs.
    """
    if importance_weights is None:
        scaled = divergences
    else:
        scaled = [sample * weight for sample, weight in zip(divergences, importance_weights, strict=True)]
    weighted = torch.cat(
        [sample * float(sample_weight) for sample, sample_weight in zip(scaled, sample_weights, strict=True)], dim=0
    )
    loss = sum_of_sample_mean(weighted)
    if weighted.numel() == 0:
        loss = loss + logits[..., :0].sum()
    return loss


def loss_metrics(
    loss: torch.Tensor,
    divergences: list[torch.Tensor],
    sample_weights: Sequence[float],
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The metrics of every distillation step: ``loss``, ``distill_divergence`` and ``distill_sample_weight``.

    ``distill_divergence`` is the sum of the per-sample mean divergences without any weight, so it describes
    every sample that the step saw. ``distill_sample_weight`` is the sum of the sample weights, reduced as the
    divergence is: a per-token reduction weights each sample by its token count.
    """
    divergence = torch.cat(divergences, dim=0)
    sample_weight_rows = [
        torch.full_like(sample, float(value), dtype=torch.float32)
        for sample, value in zip(divergences, sample_weights, strict=True)
    ]
    return {
        "loss": loss.detach().clone(),
        "distill_divergence": sum_of_sample_mean(divergence.detach()),
        "distill_sample_weight": sum_of_sample_mean(torch.cat(sample_weight_rows, dim=0)),
    }


__all__ = [
    "batch_sample_weights",
    "leave_out_first_response_tokens",
    "loss_metrics",
    "sequence_importance_weight",
    "sum_of_weighted_sample_means",
    "token_importance_weights",
    "truncated_importance_weights",
]

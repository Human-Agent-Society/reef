"""The worker side of a distillation family: the divergences over the vocabulary shards, the loss and the teacher hook.

A recipe's worker module holds the two worker functions of its algorithm: its
class names them in ``loss`` and ``before_train``. A function
either forwards to :func:`distill_loss` and :func:`distill_actor_pre_train`,
which cover every setting of a distillation family, or it writes the steps of
its own method with the step functions that :func:`distill_loss` is made of:
:func:`student_response_rows`, :func:`full_vocabulary_divergences` or
:func:`top_k_divergences`, :func:`leave_out_first_response_tokens`,
:func:`truncated_importance_weights`, :func:`sum_of_weighted_sample_means`,
:func:`score_centering_correction` and :func:`loss_metrics`. The
loss follows ``distil_trainer.py`` of the SDFT reference
(idanshen/Self-Distillation at ``d77573212fa0``): at every response
position of the student's on-policy sample, the divergence between the
teacher's next-token distribution and the student's; the per-sample mean
over the trained response tokens, weighted by the truncated
importance-sampling ratio against the rollout engine's log-probs (averaged
over the response, or applied per token as the SDPO reference does) and by
the sample's own weight from the wire row.

Two representations of the teacher meet the student here. In the exact
representation the teacher's whole next-token distribution is known at every
response position, as ``[R, V_local]`` rows of this rank's shard normalized
over the full vocabulary, and :func:`token_divergence` puts the student's
logit rows against them. In the top-K representation the teacher kept its
log-probs at K ids per position (its own top-K, or the current student's)
and at the sampled token; the student's log-probs at those ids are gathered
across the shards (:func:`~reef.train.slime_backend.vocab_parallel.gather_log_probs_at_ids`) and
:func:`restricted_divergence` compares the two distributions on them, either
renormalized over the K ids, the reverse KL then estimated at the sampled
token (:func:`sampled_reverse_kl`), or with one bucket for the rest of the
vocabulary (:func:`append_tail_log_probability`).

A divergence is a sum of per-shard terms that all depend on the student's
global log-sum-exp. Letting autograd differentiate a shard's term alone
drops the other shards' dependence on that log-sum-exp, so the kernels
either assemble the divergence from shard sums whose gradient autograd
gets right (the forward KL, linear in the logits) or write the gradient
out (:class:`_ExplicitGradientDivergence`). Every kernel takes the
tensor-parallel group explicitly and reduces across the vocab shards with
:mod:`reef.train.slime_backend.vocab_parallel`, so the CPU parity tests run
it at world size one against the pure-Python oracle in
``tests/support/reference_algorithms/distill.py``.
Megatron and Slime are imported where a hook runs.
"""

from __future__ import annotations

import math
from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from reef.train.slime_backend.objectives.distill.algorithm import (
    DIVERGENCES,
    DistillAlgorithmSettings,
    settings_from_args,
)
from reef.train.slime_backend.objectives.distill.teacher_engine import ENGINE_TEACHER_BATCH_KEYS
from reef.train.slime_backend.objectives.score_centering import ScoreCentering
from reef.train.slime_backend.objectives.score_centering import settings_from_args as centering_settings_from_args
from reef.train.slime_backend.objectives.score_centering.term import score_centering_term
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, global_log_sum_exp


def row_chunk_spans(lengths: Sequence[int], step: int) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Partition ``lengths`` into chunks of at most ``step`` rows without copying full-vocabulary tensors."""
    chunks: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    current: list[tuple[int, int, int]] = []
    room = step
    global_start = 0
    cursor = 0
    for sample_index, length in enumerate(lengths):
        local_start = 0
        while local_start < length:
            taken = min(room, length - local_start)
            current.append((sample_index, local_start, local_start + taken))
            local_start += taken
            cursor += taken
            room -= taken
            if room == 0:
                chunks.append((global_start, cursor, current))
                global_start = cursor
                current = []
                room = step
    if current:
        chunks.append((global_start, cursor, current))
    return chunks


def chunk_slice(
    samples: Sequence[torch.Tensor], spans: Sequence[tuple[int, int, int]], work_dtype: torch.dtype
) -> torch.Tensor:
    """Materialize one bounded chunk of rows in ``work_dtype`` from original per-sample views."""
    if len(spans) == 1:
        sample_index, start, end = spans[0]
        return samples[sample_index][start:end].to(work_dtype)
    return torch.cat([samples[sample_index][start:end] for sample_index, start, end in spans], dim=0).to(work_dtype)


def reverse_kl_shard_sums(student_lp: torch.Tensor, teacher_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row of one chunk, the reverse-KL sum and the probability sum of a student normalized over its shard.

    ``student_lp`` is ``[rows, V_local]``: the student's logits minus the shard's rounded log-sum-exp. The rounding
    makes the probabilities ``exp(student_lp)`` sum to a value near 1, not to 1, so the caller needs their sum too.
    Returns ``(sum(p * (student_lp - teacher_chunk)), sum(p))``. The chunk-sized temporaries end with the call.
    """
    probs = student_lp.exp()
    prob_sum = probs.sum(dim=-1)
    return probs.mul_(student_lp - teacher_chunk).sum(dim=-1), prob_sum


class ChunkedTokenDivergence(torch.autograd.Function):
    """Per-position full-vocabulary divergence and optional sampled log-prob, chunked with 0 backward collectives.

    Values: ``sample_count`` is a positive int naming how many student tensors precede the matching teacher tensors
    in ``sample_tensors``; each student/teacher pair has shape ``[R_i, V_local]`` on one vocab shard;
    ``sampled_tokens`` is ``[sum(R_i)]`` global token ids or ``None``; ``divergence`` is one of ``DIVERGENCES``;
    ``jsd_beta`` is the teacher mixture weight in ``(0, 1)``; ``chunk_size`` is the row count per chunk (``<= 0``
    uses the row count of the longest sample); ``tp_group``, ``tp_world``, and ``tp_rank`` describe the vocab shard split.
    Returns ``(values, sampled_log_probs)`` of length ``sum(R_i)`` in ``promote_types(student_dtype, teacher_dtype,
    float32)``. ``sampled_log_probs`` is non-differentiable and empty when ``sampled_tokens`` is ``None``.
    Purpose: ``token_divergence``, ``chunked_token_divergence``, ``full_vocabulary_divergences``, and
    ``full_vocabulary_divergences_with_sampled`` call it. Forward retains only the original per-sample views and
    builds bounded ``<= chunk_size`` slices inside each loop. It goes over the vocabulary once for ``forward`` and
    ``reverse`` KL and twice for ``jsd``, and runs 2 coalesced ``all_reduce`` collectives for the KLs and 3 for
    ``jsd`` regardless of chunk count; backward goes over it once and runs 0 collectives.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        sample_count: int,
        sampled_tokens: torch.Tensor | None,
        divergence: str,
        jsd_beta: float,
        chunk_size: int,
        tp_group: Any,
        tp_world: int,
        tp_rank: int,
        *sample_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if divergence not in DIVERGENCES:
            raise ValueError(f"distill divergence must be one of {', '.join(DIVERGENCES)}, got {divergence!r}")
        student_samples = sample_tensors[:sample_count]
        teacher_samples = sample_tensors[sample_count:]
        first_student = student_samples[0]
        first_teacher = teacher_samples[0]
        lengths = tuple(sample.size(0) for sample in student_samples)
        rows = sum(lengths)
        v_local = first_student.size(-1)
        device = first_student.device
        work_dtype = torch.promote_types(torch.promote_types(first_student.dtype, first_teacher.dtype), torch.float32)
        if rows == 0:
            ctx.save_for_backward(*student_samples)
            ctx.empty = True
            ctx.sample_count = sample_count
            values = first_student.new_zeros(0, dtype=work_dtype)
            sampled_empty = first_student.new_zeros(0, dtype=work_dtype)
            ctx.mark_non_differentiable(sampled_empty)
            return values, sampled_empty

        # Without a row limit, a chunk holds at most the rows of the longest sample, as one sample did before.
        step = max(lengths) if chunk_size <= 0 else chunk_size
        spans_list = row_chunk_spans(lengths, step)
        want_sampled = sampled_tokens is not None
        if sampled_tokens is not None:
            shard_start = tp_rank * v_local
            sampled_ids = sampled_tokens.to(device=device, dtype=torch.long)
            in_shard = (sampled_ids >= shard_start) & (sampled_ids < shard_start + v_local)
            local_sampled = (sampled_ids - shard_start).clamp(min=0, max=v_local - 1)
        else:
            in_shard = first_student.new_empty(0, dtype=torch.bool)
            local_sampled = first_student.new_empty(0, dtype=torch.long)

        # One pass over the vocabulary takes the log-sum-exp ``shard_lse`` of this shard for each row, and the sums
        # of ``accum``. Scalars of each row then give the values over all shards.
        shard_lse = torch.empty(rows, dtype=work_dtype, device=device)
        # Rows: 0=the shard's share of the softmax, then the sums of the divergence, and last the raw sampled logit.
        sum_count = {"forward": 3, "reverse": 2, "jsd": 0}[divergence]
        accum = torch.zeros((1 + sum_count + int(want_sampled), rows), dtype=work_dtype, device=device)
        for global_start, global_end, spans in spans_list:
            pos = slice(global_start, global_end)
            student_chunk = chunk_slice(student_samples, spans, work_dtype)
            shard_lse[pos] = torch.logsumexp(student_chunk, dim=-1)
            if want_sampled:
                gathered = torch.gather(student_chunk, dim=-1, index=local_sampled[pos, None]).squeeze(-1)
                accum[-1, pos] = torch.where(in_shard[pos], gathered, torch.zeros_like(gathered))
            if divergence == "jsd":
                continue
            # The student normalized over the shard alone: small terms, which keep the precision of float32.
            student_lp = student_chunk - shard_lse[pos, None]
            if divergence == "forward":
                teacher_chunk = chunk_slice(teacher_samples, spans, work_dtype)
                teacher_probs = teacher_chunk.exp()
                accum[1, pos] = teacher_probs.sum(dim=-1)
                accum[2, pos] = (teacher_probs * student_lp).sum(dim=-1)
                accum[3, pos] = (teacher_probs * teacher_chunk).sum(dim=-1)
            else:
                accum[1, pos], accum[2, pos] = reverse_kl_shard_sums(
                    student_lp, chunk_slice(teacher_samples, spans, work_dtype)
                )
        lse_max = shard_lse.clone()
        if tp_world > 1:
            dist.all_reduce(lse_max, op=dist.ReduceOp.MAX, group=tp_group)
        shard_log_share = shard_lse - lse_max
        accum[0] = shard_log_share.exp()
        if divergence == "forward":
            accum[2] += accum[1] * shard_log_share
        elif divergence == "reverse":
            accum[2] *= accum[0]
            accum[1] = accum[0] * accum[1] + shard_log_share * accum[2]
        if tp_world > 1:
            dist.all_reduce(accum, op=dist.ReduceOp.SUM, group=tp_group)
        log_share_sum = accum[0].log()
        lse = lse_max + log_share_sum
        sampled_lp = (accum[-1] - lse).detach() if want_sampled else first_student.new_zeros(0, dtype=work_dtype)
        if divergence == "forward":
            row_scale = accum[1]
            values = accum[3] - accum[2] + row_scale * log_share_sum
        elif divergence == "reverse":
            # The backward pass takes the student's log-probabilities from the rounded ``lse``, and ``values`` is the
            # scale of its gradient. So ``values`` moves each shard's sums to that same ``lse``. With the unrounded
            # ``log_share_sum`` the gradient has an error of the rounding of ``lse``, which grows with the logits.
            lse_over_max = lse - lse_max
            values = (-lse_over_max).exp() * (accum[1] - lse_over_max * accum[2])
            row_scale = values
        else:
            # The mixture needs the student's probabilities over all shards, so it takes a second pass.
            totals = torch.empty((2, rows), dtype=work_dtype, device=device)
            for global_start, global_end, spans in spans_list:
                pos = slice(global_start, global_end)
                teacher_chunk = chunk_slice(teacher_samples, spans, work_dtype)
                student_lp = chunk_slice(student_samples, spans, work_dtype) - lse[pos, None]
                mixture = torch.logaddexp(teacher_chunk + math.log(jsd_beta), student_lp + math.log1p(-jsd_beta))
                student_total = (1.0 - jsd_beta) * (student_lp.exp() * (student_lp - mixture)).sum(dim=-1)
                totals[0, pos] = (
                    jsd_beta * (teacher_chunk.exp() * (teacher_chunk - mixture)).sum(dim=-1) + student_total
                )
                totals[1, pos] = student_total
            if tp_world > 1:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=tp_group)
            values, row_scale = totals[0], totals[1]

        ctx.save_for_backward(lse, row_scale, *student_samples, *teacher_samples)
        ctx.empty = False
        ctx.sample_count = sample_count
        ctx.spans_list = spans_list
        ctx.divergence = divergence
        ctx.jsd_beta = jsd_beta
        ctx.work_dtype = work_dtype
        ctx.mark_non_differentiable(sampled_lp)
        return values, sampled_lp

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_output: torch.Tensor, _grad_sampled: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        prefix: tuple[torch.Tensor | None, ...] = (None,) * 8
        none_teachers: tuple[torch.Tensor | None, ...] = (None,) * ctx.sample_count
        if ctx.empty:
            return prefix + tuple(torch.zeros_like(sample) for sample in ctx.saved_tensors) + none_teachers

        lse, row_scale = ctx.saved_tensors[:2]
        student_samples = ctx.saved_tensors[2 : 2 + ctx.sample_count]
        teacher_samples = ctx.saved_tensors[2 + ctx.sample_count :]
        grads = [torch.empty_like(sample) for sample in student_samples]
        for global_start, global_end, spans in ctx.spans_list:
            pos = slice(global_start, global_end)
            student_chunk = chunk_slice(student_samples, spans, ctx.work_dtype)
            teacher_chunk = chunk_slice(teacher_samples, spans, ctx.work_dtype)
            student_lp = student_chunk - lse[pos, None]
            probs = student_lp.exp()
            if ctx.divergence == "forward":
                chunk_grad = grad_output[pos, None] * (row_scale[pos, None] * probs - teacher_chunk.exp())
            elif ctx.divergence == "reverse":
                factor = student_lp - teacher_chunk
                chunk_grad = grad_output[pos, None] * probs * (factor - row_scale[pos, None])
            else:
                mixture = torch.logaddexp(
                    teacher_chunk + math.log(ctx.jsd_beta), student_lp + math.log1p(-ctx.jsd_beta)
                )
                factor = (1.0 - ctx.jsd_beta) * (student_lp - mixture)
                chunk_grad = grad_output[pos, None] * probs * (factor - row_scale[pos, None])
            offset = 0
            for sample_index, start, end in spans:
                count = end - start
                grads[sample_index][start:end] = chunk_grad[offset : offset + count].to(
                    student_samples[sample_index].dtype
                )
                offset += count
        return prefix + tuple(grads) + none_teachers


def token_divergence(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    *,
    divergence: str,
    jsd_beta: float = 0.5,
    tp_group: Any,
    tp_world: int,
) -> torch.Tensor:
    """Per-position divergence over the full vocabulary between the teacher and the student.

    ``student_logits`` and ``teacher_log_probs`` are ``[R, V_local]`` rows of
    one vocab shard at the same response positions; the teacher rows are
    already normalized over the full vocabulary. ``forward`` is
    KL(teacher || student), ``reverse`` is KL(student || teacher) and ``jsd``
    the generalized Jensen-Shannon divergence with ``jsd_beta`` the teacher's
    weight in the mixture. Returns one value per row.
    """
    values, _ = ChunkedTokenDivergence.apply(
        1, None, divergence, jsd_beta, 0, tp_group, tp_world, 0, student_logits, teacher_log_probs
    )
    return values


def chunked_token_divergence(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    *,
    divergence: str,
    jsd_beta: float = 0.5,
    chunk_size: int,
    tp_group: Any,
    tp_world: int,
) -> torch.Tensor:
    """:func:`token_divergence` over row chunks with coalesced forward collectives and 0 backward collectives.

    ``chunk_size <= 0`` computes the rows in one piece.
    """
    if chunk_size <= 0 or student_logits.size(0) <= chunk_size:
        return token_divergence(
            student_logits,
            teacher_log_probs,
            divergence=divergence,
            jsd_beta=jsd_beta,
            tp_group=tp_group,
            tp_world=tp_world,
        )
    values, _ = ChunkedTokenDivergence.apply(
        1, None, divergence, jsd_beta, chunk_size, tp_group, tp_world, 0, student_logits, teacher_log_probs
    )
    return values


def restricted_divergence(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    *,
    divergence: str,
    jsd_beta: float = 0.5,
    distribution: str = "renormalized",
) -> torch.Tensor:
    """Per-position divergence at the same selected vocabulary ids.

    ``student_log_probs`` and ``teacher_log_probs`` are ``[R, K]`` log-probs
    over the full vocabulary at the same K ids. ``renormalized`` conditions
    each distribution on those ids; ``tail`` keeps their original mass and
    appends one bucket for the rest of the vocabulary. Both inputs are replicated across the
    tensor-parallel ranks, so autograd's gradient is the right one.
    """
    if divergence not in DIVERGENCES:
        raise ValueError(f"distill divergence must be one of {', '.join(DIVERGENCES)}, got {divergence!r}")
    student = student_log_probs.to(torch.promote_types(student_log_probs.dtype, torch.float32))
    teacher = teacher_log_probs.to(torch.promote_types(teacher_log_probs.dtype, torch.float32))
    if distribution == "tail":
        student, teacher = append_tail_log_probability(student), append_tail_log_probability(teacher)
    elif distribution == "renormalized":
        student, teacher = torch.log_softmax(student, -1), torch.log_softmax(teacher, -1)
    else:
        raise ValueError("top-K distribution must be renormalized or tail")
    if divergence == "forward":
        return (teacher.exp() * (teacher - student)).sum(dim=-1)
    if divergence == "reverse":
        return (student.exp() * (student - teacher)).sum(dim=-1)
    mixture = torch.logaddexp(teacher + math.log(jsd_beta), student + math.log1p(-jsd_beta))
    return jsd_beta * (teacher.exp() * (teacher - mixture)).sum(dim=-1) + (1.0 - jsd_beta) * (
        student.exp() * (student - mixture)
    ).sum(dim=-1)


def append_tail_log_probability(log_probs: torch.Tensor) -> torch.Tensor:
    """Add the probability outside selected vocabulary ids, as in SDPO at 7c457fc1b1f6.

    The clamp prevents log(0) when the selected entries exhaust the vocabulary;
    expm1 retains precision when their mass is close to one.
    """
    log_mass = torch.logsumexp(log_probs, dim=-1, keepdim=True).clamp(max=-1e-7)
    tail = torch.log(-torch.expm1(log_mass))
    return torch.cat((log_probs, tail), dim=-1)


def token_importance_weights(
    student_log_probs: torch.Tensor, rollout_log_probs: torch.Tensor, cap: float
) -> torch.Tensor:
    """Detached, capped per-token correction from the sampling engine to the current policy."""
    log_ratio = (student_log_probs - rollout_log_probs).detach().clamp(min=-20.0, max=20.0)
    return log_ratio.to(torch.promote_types(log_ratio.dtype, torch.float32)).exp().clamp(max=cap)


def sampled_reverse_kl(
    student_log_prob: torch.Tensor, teacher_log_prob: torch.Tensor, *, advantage_clip: float = 0.0
) -> torch.Tensor:
    """KL(student || teacher) estimated at the sampled token, with the score-function gradient.

    ``student_log_prob`` and ``teacher_log_prob`` are ``[R]`` log-probs of the
    tokens the student sampled. The estimate is ``log p(y) - log t(y)``.
    Without clipping, its gradient is that gap, held fixed, times the gradient
    of ``log p(y)``: the unbiased estimator of the expected loss gradient
    (the on-policy distillation loss of tinker-cookbook).
    A positive ``advantage_clip`` bounds the gradient's log-prob difference
    symmetrically. The returned value retains the unclipped KL estimate.
    """
    gap = (student_log_prob - teacher_log_prob).detach()
    gradient_gap = gap.clamp(min=-advantage_clip, max=advantage_clip) if advantage_clip > 0 else gap
    return gap + gradient_gap * (student_log_prob - student_log_prob.detach())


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


# --- the steps of the loss, in the order that ``distill_loss`` runs them ---


def student_response_rows(
    args: Namespace, batch: dict[str, Any], logits: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per sample, the student's logit rows at the positions of its response, and the tokens of the response.

    ``logits`` is the training forward over the student's own sequences. An entry is ``(rows, tokens)``: ``rows``
    is ``[R, V_local]``, the rows of this rank's vocab shard that predict the ``R`` response tokens, divided by
    the rollout temperature; ``tokens`` is ``[R]``, the ids that the student sampled.
    ``NotImplementedError``: the context parallel size is above 1.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_responses

    if mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("the distill loss supports context parallel = 1 only")
    return list(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
        )
    )


def full_vocabulary_divergences_with_sampled(
    args: Namespace,
    batch: dict[str, Any],
    student_rows: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    divergence: str,
    jsd_beta: float = 0.5,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per sample, the full-vocabulary divergence and detached sampled log-prob, each ``[R]``.

    ``batch["distill_teacher_log_probs"]`` holds the rows that the teacher pass kept: per sample ``[R, V_local]``
    log-probabilities, normalized over the whole vocabulary. ``student_rows`` is the value of
    :func:`student_response_rows`. ``divergence`` and ``jsd_beta`` are as in :func:`token_divergence`.
    ``RuntimeError``: the teacher pass did not score the batch. ``ValueError``: a sample's teacher rows and its
    response differ in length.
    """
    from megatron.core import mpu

    teacher_rows = batch.get("distill_teacher_log_probs")
    if teacher_rows is None:
        raise RuntimeError("distill_teacher_log_probs is missing: the pre-train hook did not score this batch")
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    chunk_size = int(args.log_probs_chunk_size)
    lengths: list[int] = []
    student_samples: list[torch.Tensor] = []
    teacher_samples: list[torch.Tensor] = []
    sampled_samples: list[torch.Tensor] = []
    for index, ((rows, sampled_tokens), teacher) in enumerate(zip(student_rows, teacher_rows, strict=True)):
        if teacher.size(0) != rows.size(0):
            raise ValueError(
                f"distill sample {index} has {teacher.size(0)} teacher rows for a {rows.size(0)}-token response"
            )
        lengths.append(rows.size(0))
        student_samples.append(rows)
        teacher_samples.append(teacher.to(device=rows.device, non_blocking=True))
        sampled_samples.append(sampled_tokens.to(device=rows.device, non_blocking=True))
    if not student_samples:
        return [], []
    values, sampled_lp = ChunkedTokenDivergence.apply(
        len(student_samples),
        torch.cat(sampled_samples, dim=0),
        divergence,
        jsd_beta,
        chunk_size,
        tp_group,
        tp_world,
        tp_rank,
        *student_samples,
        *teacher_samples,
    )
    return list(values.split(lengths, dim=0)), list(sampled_lp.split(lengths, dim=0))


def full_vocabulary_divergences(
    args: Namespace,
    batch: dict[str, Any],
    student_rows: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    divergence: str,
    jsd_beta: float = 0.5,
) -> list[torch.Tensor]:
    """Per sample, the divergence between the teacher's whole next-token distribution and the student's, ``[R]``.

    ``batch["distill_teacher_log_probs"]`` holds the rows that the teacher pass kept: per sample ``[R, V_local]``
    log-probabilities, normalized over the whole vocabulary. ``student_rows`` is the value of
    :func:`student_response_rows`. ``divergence`` and ``jsd_beta`` are as in :func:`token_divergence`.
    ``RuntimeError``: the teacher pass did not score the batch. ``ValueError``: a sample's teacher rows and its
    response differ in length.
    """
    from megatron.core import mpu

    teacher_rows = batch.get("distill_teacher_log_probs")
    if teacher_rows is None:
        raise RuntimeError("distill_teacher_log_probs is missing: the pre-train hook did not score this batch")
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    chunk_size = int(args.log_probs_chunk_size)
    lengths: list[int] = []
    student_samples: list[torch.Tensor] = []
    teacher_samples: list[torch.Tensor] = []
    for index, ((rows, _), teacher) in enumerate(zip(student_rows, teacher_rows, strict=True)):
        if teacher.size(0) != rows.size(0):
            raise ValueError(
                f"distill sample {index} has {teacher.size(0)} teacher rows for a {rows.size(0)}-token response"
            )
        lengths.append(rows.size(0))
        student_samples.append(rows)
        teacher_samples.append(teacher.to(device=rows.device, non_blocking=True))
    if not student_samples:
        return []
    if len(student_samples) == 1:
        return [
            chunked_token_divergence(
                student_samples[0],
                teacher_samples[0],
                divergence=divergence,
                jsd_beta=jsd_beta,
                chunk_size=chunk_size,
                tp_group=tp_group,
                tp_world=tp_world,
            )
        ]
    values, _ = ChunkedTokenDivergence.apply(
        len(student_samples),
        None,
        divergence,
        jsd_beta,
        chunk_size,
        tp_group,
        tp_world,
        0,
        *student_samples,
        *teacher_samples,
    )
    return list(values.split(lengths, dim=0))


def top_k_divergences_with_stats(
    settings: DistillAlgorithmSettings, batch: dict[str, Any], student_rows: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """Batched top-K divergences alongside sampled-token log-probs and shared global LSE.

    Returns ``(divergences, sampled_log_probs, global_lse)`` where ``divergences`` and ``sampled_log_probs`` hold
    one ``[R]`` tensor per sample and ``global_lse`` holds the concatenated ``[sum(R)]`` float32-promoted
    log-sum-exp over the full vocabulary. Running one batched gather and one LSE reduction keeps tensor-parallel
    collectives constant with respect to micro-batch size.
    """
    from megatron.core import mpu

    for key in ("distill_teacher_topk_ids", "distill_teacher_topk_log_probs", "distill_teacher_sampled_log_probs"):
        if batch.get(key) is None:
            raise RuntimeError(f"{key} is missing: the pre-train hook did not score this batch")
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    lengths: list[int] = []
    row_chunks: list[torch.Tensor] = []
    id_chunks: list[torch.Tensor] = []
    sampled_chunks: list[torch.Tensor] = []
    teacher_id_chunks: list[torch.Tensor] = []
    teacher_sampled_chunks: list[torch.Tensor] = []
    rows_and_teacher = zip(
        student_rows,
        batch["distill_teacher_topk_ids"],
        batch["distill_teacher_topk_log_probs"],
        batch["distill_teacher_sampled_log_probs"],
        strict=True,
    )
    sampled_only = settings.divergence == "reverse" and settings.top_k_distribution == "renormalized"
    for index, ((rows, sampled_tokens), ids, teacher_at_ids, teacher_at_sampled) in enumerate(rows_and_teacher):
        if ids.size(0) != rows.size(0):
            raise ValueError(
                f"distill sample {index} has {ids.size(0)} teacher rows for a {rows.size(0)}-token response"
            )
        device = rows.device
        lengths.append(rows.size(0))
        row_chunks.append(rows)
        sampled_chunks.append(sampled_tokens.to(device=device, dtype=torch.long)[:, None])
        teacher_sampled_chunks.append(teacher_at_sampled.to(device=device).float())
        if not sampled_only:
            id_chunks.append(ids.to(device=device, dtype=torch.long))
            teacher_id_chunks.append(teacher_at_ids.to(device=device))
    if not row_chunks:
        return [], [], torch.empty((0,), dtype=torch.float32)
    total_rows = sum(lengths)
    if total_rows == 0:
        sample_dtype = torch.promote_types(row_chunks[0].dtype, torch.float32)
        empty = [rows.new_zeros((0,), dtype=sample_dtype) for rows in row_chunks]
        return (
            empty,
            [rows.new_zeros((0,), dtype=sample_dtype) for rows in row_chunks],
            row_chunks[0].new_zeros((0,), dtype=sample_dtype),
        )
    all_rows = torch.cat(row_chunks, dim=0)
    all_rows_promoted = all_rows.to(torch.promote_types(all_rows.dtype, torch.float32))
    all_sampled = torch.cat(sampled_chunks, dim=0)
    all_lse = global_log_sum_exp(all_rows_promoted, tp_group, tp_world)
    if sampled_only:
        all_student_at = gather_log_probs_at_ids(
            all_rows_promoted, all_sampled, tp_group, tp_world, tp_rank, log_sum_exp=all_lse
        )
        all_sampled_lp = all_student_at[:, -1]
        all_divergences = sampled_reverse_kl(
            all_sampled_lp,
            torch.cat(teacher_sampled_chunks, dim=0),
            advantage_clip=settings.advantage_clip,
        )
    else:
        all_ids = torch.cat(id_chunks, dim=0)
        all_student_at = gather_log_probs_at_ids(
            all_rows_promoted,
            torch.cat([all_ids, all_sampled], dim=-1),
            tp_group,
            tp_world,
            tp_rank,
            log_sum_exp=all_lse,
        )
        all_sampled_lp = all_student_at[:, -1]
        all_divergences = restricted_divergence(
            all_student_at[:, :-1],
            torch.cat(teacher_id_chunks, dim=0),
            divergence=settings.divergence,
            jsd_beta=settings.jsd_beta,
            distribution=settings.top_k_distribution,
        )
    return list(all_divergences.split(lengths, dim=0)), list(all_sampled_lp.split(lengths, dim=0)), all_lse


def top_k_divergences(
    settings: DistillAlgorithmSettings, batch: dict[str, Any], student_rows: list[tuple[torch.Tensor, torch.Tensor]]
) -> list[torch.Tensor]:
    """Per sample, the divergence on the K ids that the teacher pass kept, ``[R]``.

    The batch holds the ids, the teacher's log-probabilities at them, and its log-probability of each sampled
    token. With the ``reverse`` divergence on the ``renormalized`` distribution the value is the reverse KL
    estimated at the sampled token (:func:`sampled_reverse_kl`); else it is :func:`restricted_divergence` on the
    K ids. ``RuntimeError``: the teacher pass did not score the batch. ``ValueError``: a sample's teacher rows
    and its response differ in length.
    """
    return top_k_divergences_with_stats(settings, batch, student_rows)[0]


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
    sampler that generated the token: ``batch["rollout_log_probs"]`` when every sample of the batch records it.
    Otherwise ``q`` is the probability under the weights of the job's start: ``batch["log_probs"]`` when the actor
    computed it, else this step's own values, which give a weight of 1. When ``student_log_probs`` is supplied,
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
            rollout_log_probs = batch.get("log_probs") or [values.detach() for values in per_sample_log_probs]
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
        loss = loss + 0 * logits.sum()
    return loss


def score_centering_correction(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
    divergences: list[torch.Tensor],
    sample_weights: Sequence[float],
    settings: DistillAlgorithmSettings,
    centering_settings: ScoreCentering,
    *,
    student_rows: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    global_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The score-centering term of the sampled reverse KL, and its metrics.

    ``divergences`` are the values of :func:`sampled_reverse_kl`, ``log p(y) - log teacher(y)`` per token, before
    the importance weights. A token's advantage is the negated value, bounded by ``settings.advantage_clip`` as
    the loss's gradient is, times the sample's weight. ``RuntimeError``: the settings give another loss than the
    sampled reverse KL (``DistillAlgorithmSettings.score_centering_weight``).
    """
    # sampled_reverse_kl's value is log p(y) - log teacher(y). Negate
    # and apply the gradient's bound before IS weighting for the same advantage.
    centering_advantages = [-sample.detach() for sample in divergences]
    if settings.advantage_clip > 0:
        centering_advantages = [
            advantage.clamp(min=-settings.advantage_clip, max=settings.advantage_clip)
            for advantage in centering_advantages
        ]
    centering_batch = {
        **batch,
        "advantages": [
            advantage * float(sample_weight)
            for advantage, sample_weight in zip(centering_advantages, sample_weights, strict=True)
        ],
    }
    return score_centering_term(
        args,
        centering_batch,
        logits,
        sum_of_sample_mean,
        settings.score_centering_weight,
        centering_settings,
        responses=student_rows,
        global_lse=global_lse,
    )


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


def distill_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``--custom-loss-function-path`` entry point: the per-sample mean token divergence to the teacher.

    ``batch`` carries the ``distill_teacher_*`` keys the pre-train hook
    filled and the wire row's ``distill_sample_weights``; ``logits`` is the
    training forward over the plain request. Slime's outer ``loss_function``
    divides the returned sum of weighted per-sample means by the step's
    global batch size, which yields the batch mean. The metrics stay
    unweighted: they describe every sample the step saw.

    The loss is the sequence of the step functions above, for every setting of a distillation family. A recipe
    whose method uses a part of the settings can write the same steps in its own hook.
    """
    student_rows = student_response_rows(args, batch, logits)
    settings = settings_from_args(args)
    centering_settings = centering_settings_from_args(args)
    if centering_settings is not None and settings.importance_sampling_cap > 0 and not batch.get("rollout_log_probs"):
        # Score centering reads the sampler's distribution, so the importance weight must use the same sampler.
        raise ValueError("score centering with importance sampling requires the sampler's log-probabilities")
    sampled_log_probs: list[torch.Tensor] | None = None
    global_lse: torch.Tensor | None = None
    if settings.exact:
        if settings.importance_sampling_cap > 0:
            divergences, sampled_log_probs = full_vocabulary_divergences_with_sampled(
                args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
            )
        else:
            divergences = full_vocabulary_divergences(
                args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
            )
    elif settings.importance_sampling_cap > 0 or centering_settings is not None:
        divergences, sampled_log_probs, global_lse = top_k_divergences_with_stats(settings, batch, student_rows)
    else:
        divergences = top_k_divergences(settings, batch, student_rows)
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )
    sample_weights = batch_sample_weights(batch)
    importance_weights, metrics = truncated_importance_weights(
        args,
        batch,
        logits,
        loss_masks,
        sum_of_sample_mean,
        cap=settings.importance_sampling_cap,
        level=settings.importance_sampling_level,
        student_log_probs=sampled_log_probs,
    )
    loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
    if centering_settings is not None:
        correction, centering_metrics = score_centering_correction(
            args,
            batch,
            logits,
            sum_of_sample_mean,
            divergences,
            sample_weights,
            settings,
            centering_settings,
            student_rows=student_rows,
            global_lse=global_lse,
        )
        loss = loss + correction
        metrics.update(centering_metrics)
    metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
    return loss, metrics


def check_teacher_engine_columns(rollout_data: dict[str, Any]) -> None:
    """Check the batch of a step whose teacher is a teacher engine, which scored it in the training component.

    ``ValueError``: the batch holds no teacher sequences, or a column of the engine
    (``ENGINE_TEACHER_BATCH_KEYS``) does not hold one entry for each sample.
    """
    if not rollout_data.get("teacher_tokens"):
        raise ValueError("every distill sample must carry teacher_tokens")
    if any(len(rollout_data.get(key, ())) != len(rollout_data["teacher_tokens"]) for key in ENGINE_TEACHER_BATCH_KEYS):
        raise ValueError("the teacher engine's columns must be filled by the training component before training")


def distill_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """The ``before_train`` function of a distillation family: score every teacher sequence before the workers train.

    A teacher engine scored the batch in the training component already: the hook only checks its columns
    (``check_teacher_engine_columns``). Else the teacher is the one of this worker process
    (``process_teacher_weights``), and one forward pass on its weights fills the batch's ``distill_teacher_*``
    keys (``compute_teacher_rows``).
    """
    if not rollout_data.get("teacher_tokens"):
        raise ValueError("every distill sample must carry teacher_tokens")
    if actor.args.distill_teacher_url:
        check_teacher_engine_columns(rollout_data)
        return
    from slime.observability.timer import timer

    from reef.train.slime_backend.objectives.distill.teacher import compute_teacher_rows, process_teacher_weights

    settings = settings_from_args(actor.args)
    with timer("distill_teacher"):
        compute_teacher_rows(actor, rollout_data, process_teacher_weights(settings), settings)


__all__ = [
    "batch_sample_weights",
    "check_teacher_engine_columns",
    "chunked_token_divergence",
    "distill_actor_pre_train",
    "distill_loss",
    "full_vocabulary_divergences",
    "full_vocabulary_divergences_with_sampled",
    "leave_out_first_response_tokens",
    "loss_metrics",
    "restricted_divergence",
    "sampled_reverse_kl",
    "score_centering_correction",
    "sequence_importance_weight",
    "student_response_rows",
    "sum_of_weighted_sample_means",
    "token_divergence",
    "token_importance_weights",
    "top_k_divergences",
    "top_k_divergences_with_stats",
    "truncated_importance_weights",
]

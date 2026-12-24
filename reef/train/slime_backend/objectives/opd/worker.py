"""GPU workers: OPD's two worker functions, the teacher's scores and the loss.

``OpdAlgorithm`` names the two functions, in ``before_train`` and ``loss``, and each Megatron worker imports them
when it starts. Before a worker trains the samples of a job, it calls ``opd_actor_pre_train`` once, with those
samples. It then calls ``opd_loss`` for each micro-batch of each optimizer step, with the logits of the training
forward pass.

A sample holds one token sequence: the request, then the student's reply (``reef.samples.distill``). The teacher is
a separate, frozen model with the student's token ids. It reads that same sequence, so the teacher and the student
each give a probability to each token of the reply that the student sampled. The loss lowers the student's
probability of a token that the teacher finds less likely than the student does, and raises it in the other
case: an estimate of the reverse KL, KL(student || teacher), at the sampled tokens.

Each step below is a function of ``reef.train.slime_backend.objectives.distill``, which holds the tensor-parallel details.
The hooks write out OPD's method: a separate teacher, and the reverse KL at the sampled token. For a deployment
that sets an option outside the method, they call the library's hooks, which train every setting of a
distillation algorithm.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings, settings_from_args
from reef.train.slime_backend.objectives.distill.objective import (
    batch_sample_weights,
    check_teacher_engine_columns,
    distill_actor_pre_train,
    distill_loss,
    leave_out_first_response_tokens,
    loss_metrics,
    student_response_rows,
    sum_of_weighted_sample_means,
    top_k_divergences,
    top_k_divergences_with_sampled,
    truncated_importance_weights,
)
from reef.train.slime_backend.objectives.distill.teacher import compute_teacher_rows, process_teacher_weights


def outside_opd_method(args: Namespace, settings: DistillAlgorithmSettings) -> bool:
    """Whether the deployment set an option outside OPD's method, which the library's hooks train.

    The options are the student as its own teacher (``teacher: self``), another divergence than ``reverse``,
    the teacher's whole distribution in place of its value at the sampled token (``top-k`` 0), the bucket for the
    rest of the vocabulary (``top-k-distribution: tail``), and score centering.
    """
    return (
        settings.teacher != "separate"
        or settings.divergence != "reverse"
        or settings.exact
        or settings.top_k_distribution != "renormalized"
        or bool(args.score_centering)
    )


def opd_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """Before the worker trains the samples of a job: the teacher's log-probability of each token of every reply.

    ``OpdAlgorithm.before_train`` names this function. ``rollout_data`` holds the worker's samples. After the
    function it holds
    ``distill_teacher_sampled_log_probs``: for each sample, the teacher's log-probability of each token that the
    student sampled. It also holds the teacher's ``top_k`` ids and their log-probabilities, which OPD's loss
    does not read.
    """
    from slime.observability.timer import timer

    settings = settings_from_args(actor.args)
    if outside_opd_method(actor.args, settings):
        distill_actor_pre_train(actor, rollout_data)
        return

    # 1. With a teacher engine, the training service scored the batch before it came to the workers
    #    (``algorithm.py``): the engine read each sample's token sequence. The worker only checks that every
    #    sample has the engine's scores.
    if settings.teacher_url:
        check_teacher_engine_columns(rollout_data)
        return

    # 2. With a teacher checkpoint, the worker holds the teacher's weights beside the student's. It loads them
    #    at the first step, and they never change.
    teacher_checkpoint = process_teacher_weights(settings)

    # 3. One forward pass on the teacher's weights over each sample's sequence keeps the teacher's
    #    log-probability of each sampled token. After the pass the model holds the student's weights again.
    with timer("distill_teacher"):
        compute_teacher_rows(actor, rollout_data, teacher_checkpoint, settings)


def opd_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Each optimizer step: the reverse KL between the student and the teacher, estimated at each sampled token.

    ``batch`` is one micro-batch, with the teacher's log-probabilities that the batch got before the step.
    ``logits`` is the training forward pass over the same sequences. ``sum_of_sample_mean`` takes the mean over
    the tokens of each sample and adds the means. Returns the loss and the metrics of the micro-batch; Slime
    divides the loss by the batch size of the step.
    """
    settings = settings_from_args(args)
    if outside_opd_method(args, settings):
        return distill_loss(args, batch, logits, sum_of_sample_mean)

    # 1. The student's logits at each token of its reply.
    student_rows = student_response_rows(args, batch, logits)

    # 2. At each token y that the student sampled: the gap log p(y) - log t(y), where p is the student's
    #    probability and t the teacher's. Its mean is the estimate of KL(student || teacher). The gradient is
    #    the gap, held fixed, times the gradient of log p(y). A positive ``advantage_clip`` bounds the gap in
    #    the gradient to [-clip, clip].
    sampled_log_probs: list[torch.Tensor] | None
    if settings.importance_sampling_cap > 0:
        divergences, sampled_log_probs = top_k_divergences_with_sampled(settings, batch, student_rows)
    else:
        divergences = top_k_divergences(settings, batch, student_rows)
        sampled_log_probs = None

    # 3. The first ``skip_response_tokens`` tokens of each reply are left out of the loss. OPD trains every
    #    token by default.
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )

    # 4. The sample weight of the wire row is 1 for every OPD sample.
    sample_weights = batch_sample_weights(batch)

    # 5. OPD's default has no importance weights (``importance_sampling_cap`` 0): with one step for each
    #    on-policy batch, the ratio p / q is 1 up to numerics. A positive cap gives min(p / q, cap) for each
    #    sampled token, where q is its probability under the weights that the job started with.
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

    # 6. The loss: for each sample, the mean of the gap over its tokens; then the sum over the samples.
    loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
    metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
    return loss, metrics

"""GPU workers: SDPO's two worker functions, the self-teacher's pass and the loss.

``SdpoAlgorithm`` names the two functions, in ``before_train`` and ``loss``, and each Megatron worker imports them
when it starts. Before a worker trains the samples of a job, which is one complete sampling step, it calls
``sdpo_actor_pre_train`` once, with those samples. It then calls ``sdpo_loss`` for each micro-batch, with the
logits of the training forward pass.

A sample holds two token sequences. Control gives their requests (``recipes/sdpo``), and the training
service renders them:

- the student's sequence: the question, then the student's reply;
- the teacher sequence: the question with a correct sibling's reply or the environment's feedback, then the same
  reply tokens.

So the teacher and the student each give a next-token distribution at each token of one reply. The teacher read
the demonstration and the student did not. The loss moves the student's distribution toward the teacher's. SDPO
compares the two distributions on the K ids that the student ranks highest, plus one bucket for the rest of the
vocabulary. A sample whose teacher read nothing more than the student has the weight 0.

Each step below is a function of ``reef.train.slime_backend.objectives.distill``, which holds the tensor-parallel details.
The hooks write out SDPO's method: the model as its own teacher, the student's top-K ids, and the bucket for the
rest. For a deployment that sets an option outside the method, they call the library's hooks, which train every
setting of a distillation algorithm.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings, settings_from_args
from reef.train.slime_backend.objectives.distill.objective import (
    batch_sample_weights,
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


def outside_sdpo_method(args: Namespace, settings: DistillAlgorithmSettings) -> bool:
    """Whether the deployment set an option outside SDPO's method, which the library's hooks train.

    The options are a separate teacher (``teacher: separate``), the teacher's whole distribution in place of its
    values at K ids (``top-k`` 0), ids that the teacher selects (``top-k-source: teacher``), the two
    distributions renormalized over the K ids (``top-k-distribution: renormalized``), and score centering.
    """
    return (
        settings.teacher != "self"
        or settings.exact
        or settings.top_k_source != "student"
        or settings.top_k_distribution != "tail"
        or bool(args.score_centering)
    )


def sdpo_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """Before the worker trains the samples of a job: the student selects K ids at each token of every reply, and
    the self-teacher scores them.

    ``SdpoAlgorithm.before_train`` names this function. ``rollout_data`` holds the worker's samples. The function
    adds three keys to it. For each sample:
    ``distill_teacher_topk_ids`` is the K ids at each token of the reply, ``distill_teacher_topk_log_probs`` the
    teacher's log-probabilities at those ids, and ``distill_teacher_sampled_log_probs`` its log-probability of
    each sampled token.
    """
    from slime.observability.timer import timer

    settings = settings_from_args(actor.args)
    if outside_sdpo_method(actor.args, settings):
        distill_actor_pre_train(actor, rollout_data)
        return

    # 1. The self-teacher is a copy of the model's weights. Before each pass it moves toward the trained weights
    #    by ``teacher_update_rate``, 0.05 by default: 0 keeps the weights of the start, and 1 is the trained
    #    model itself. The copy lives in the worker and starts from the weights that the job starts with. An
    #    SDPO job is one optimizer step, so the teacher of a step has the weights that the step starts with.
    self_teacher = process_teacher_weights(settings)

    # 2. Two forward passes without gradients. The first runs on the trained weights over each student's
    #    sequence: at each token of the reply, it keeps the ``top_k`` ids that the student ranks highest. The
    #    second runs on the teacher's weights over each teacher sequence, and keeps the teacher's
    #    log-probabilities at those ids. After the passes the model holds the trained weights again.
    with timer("distill_teacher"):
        compute_teacher_rows(actor, rollout_data, self_teacher, settings)


def sdpo_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Each optimizer step: the divergence between the self-teacher and the student on the student's top-K ids,
    at each token of the reply.

    ``batch`` is one micro-batch, with the ids and the teacher's values that ``sdpo_actor_pre_train`` kept.
    ``logits`` is the training forward pass over the student's sequences, which hold no demonstration.
    ``sum_of_sample_mean`` takes the mean over the tokens of each sample and adds the means. Returns the loss and
    the metrics of the micro-batch; Slime divides the loss by the batch size of the step.
    """
    settings = settings_from_args(args)
    if outside_sdpo_method(args, settings):
        return distill_loss(args, batch, logits, sum_of_sample_mean)

    # 1. The student's logits at each token of its reply.
    student_rows = student_response_rows(args, batch, logits)

    # 2. The divergence between the teacher's distribution and the student's, at each token. Each distribution
    #    is its probabilities at the K ids, plus one bucket that holds the probability of all other ids. The
    #    ``divergence`` setting names the divergence: ``jsd``, SDPO's default, is the generalized Jensen-Shannon
    #    divergence, in which ``jsd_beta`` is the teacher's weight in the mixture.
    sampled_log_probs: list[torch.Tensor] | None
    if settings.importance_sampling_cap > 0:
        divergences, sampled_log_probs = top_k_divergences_with_sampled(settings, batch, student_rows)
    else:
        divergences = top_k_divergences(settings, batch, student_rows)
        sampled_log_probs = None

    # 3. The first ``skip_response_tokens`` tokens of each reply are left out of the loss. SDPO trains every
    #    token by default.
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )

    # 4. The weight of each sample, from its row: 1 when its teacher read a demonstration or feedback, else 0
    #    (``recipes/sdpo``). A sample of weight 0 adds nothing to the loss, and still counts in the batch size
    #    that Slime divides by.
    sample_weights = batch_sample_weights(batch)

    # 5. Truncated importance weights: min(p / q, ``importance_sampling_cap``) for each sampled token, where p is
    #    its probability under the trained weights. q is its probability under the sampler when every sample
    #    records the sampler's log-probabilities, else under the weights that the job started with. At SDPO's
    #    ``token`` level each token has its own weight. A cap of 0 gives no weights.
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

    # 6. The loss: for each sample, its weight times the mean over its tokens of the importance weight times
    #    the divergence; then the sum over the samples.
    loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
    metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
    return loss, metrics

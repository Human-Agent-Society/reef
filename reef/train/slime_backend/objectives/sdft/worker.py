"""GPU workers: SDFT's two worker functions, the self-teacher's pass and the loss.

``SdftAlgorithm`` names the two functions, in ``before_train`` and ``loss``, and each Megatron worker imports them
when it starts. At the start of each training call, a worker calls ``sdft_actor_pre_train`` once, with the samples of
the call. It then calls ``sdft_loss`` for each micro-batch of each optimizer step, with the logits of the training
forward pass.

A sample holds two token sequences. The sample gives their requests, and the training
service renders them:

- the student's sequence: the request, then the student's reply;
- the teacher sequence: the request with the demonstration, then the same reply tokens.

So the teacher and the student each give a next-token distribution at each token of one reply. The teacher read
the demonstration and the student did not. The loss moves the student's distribution toward the teacher's.

Each step below is a function of ``reef.train.slime_backend.objectives.distill``, which holds the tensor-parallel details.
The functions write out SDFT's method: the model as its own teacher, and a divergence over the whole vocabulary.
For a deployment that sets an option outside the method, they call the library's functions, which train every
setting of a distillation algorithm.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings, settings_from_args
from reef.train.slime_backend.objectives.distill.objective import (
    distill_actor_pre_train,
    distill_loss,
    full_vocabulary_divergences,
    full_vocabulary_divergences_with_sampled,
    student_response_rows,
)
from reef.train.slime_backend.objectives.distill.reduction import (
    batch_sample_weights,
    leave_out_first_response_tokens,
    loss_metrics,
    sum_of_weighted_sample_means,
    truncated_importance_weights,
)
from reef.train.slime_backend.objectives.distill.teacher import compute_teacher_rows, process_teacher_weights


def outside_sdft_method(args: Namespace, settings: DistillAlgorithmSettings) -> bool:
    """Whether the deployment set an option outside SDFT's method, which the library's functions train.

    The options are a separate teacher (``teacher: separate``, from a checkpoint or a teacher engine), the
    teacher's values at K ids in place of its whole distribution (``top-k`` above 0), and score centering.
    """
    return settings.teacher != "self" or not settings.exact or bool(args.score_centering)


def sdft_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """At the start of each training call: the self-teacher scores the student's reply of each sample.

    ``SdftAlgorithm.before_train`` names this function. ``rollout_data`` holds the worker's samples. The
    function adds ``distill_teacher_log_probs`` to it: for each sample, the teacher's log-probabilities over the
    vocabulary at each token of the reply.
    """
    from slime.observability.timer import timer

    settings = settings_from_args(actor.args)
    if outside_sdft_method(actor.args, settings):
        distill_actor_pre_train(actor, rollout_data)
        return

    # 1. The self-teacher is a copy of the model's weights. Before each pass it moves toward the trained weights
    #    by ``teacher_update_rate``: 0 keeps the weights of the start, and 1 is the trained model itself.
    self_teacher = process_teacher_weights(settings)

    # 2. One forward pass on the teacher's weights over each teacher sequence keeps the teacher's distribution
    #    at each token of the student's reply. After the pass the model holds the trained weights again.
    with timer("distill_teacher"):
        compute_teacher_rows(actor, rollout_data, self_teacher, settings)


def sdft_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Each optimizer step: the divergence between the self-teacher and the student at each token of the reply.

    ``SdftAlgorithm.loss`` names this function. ``batch`` is one micro-batch, with the teacher's rows that
    ``sdft_actor_pre_train`` kept. ``logits`` is the training forward pass over the student's sequences, which
    hold no demonstration. ``sum_of_sample_mean`` takes the mean over the tokens of each sample and adds the
    means. Returns the loss and the metrics of the micro-batch; Slime divides the loss by the batch size of the
    step.
    """
    settings = settings_from_args(args)
    if outside_sdft_method(args, settings):
        return distill_loss(args, batch, logits, sum_of_sample_mean)

    # 1. The student's logits at each token of its reply.
    student_rows = student_response_rows(args, batch, logits)

    # 2. The divergence between the teacher's distribution and the student's over the whole vocabulary, at each
    #    token. The ``divergence`` setting names it: ``forward``, SDFT's default, is KL(teacher || student).
    #    The sampled tokens' log-probs are read in the same pass only when step 4 uses them.
    sampled_log_probs: list[torch.Tensor] | None = None
    if settings.importance_sampling_cap > 0:
        divergences, sampled_log_probs = full_vocabulary_divergences_with_sampled(
            args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
        )
    else:
        divergences = full_vocabulary_divergences(
            args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
        )

    # 3. The first ``skip_response_tokens`` tokens of each reply are left out of the loss.
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )

    # 4. Truncated importance weights: min(p / q, ``importance_sampling_cap``) for each sampled token, where p is
    #    its probability under the trained weights. q comes from the recorded sampler for that row, or
    #    the weights that the job started with when the row has no sampler log-probabilities. At the
    #    default ``sequence`` level a sample's weight is the mean over its tokens. A cap of 0 gives no weights.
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

    # 5. The loss: for each sample, its weight times the mean of the divergence over its tokens; then the sum
    #    over the samples. The sample weight of the wire row is 1 for every SDFT sample.
    sample_weights = batch_sample_weights(batch)
    loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
    metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))
    return loss, metrics

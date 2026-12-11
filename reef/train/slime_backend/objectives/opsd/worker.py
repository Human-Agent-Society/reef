"""GPU workers: OPSD's two worker functions, the two teachers' passes and the loss.

``OpsdAlgorithm`` names the two functions, in ``before_train`` and ``loss``, and each Megatron worker imports them
when it starts. Before a worker trains the samples of a job, it calls ``opsd_actor_pre_train`` once, with those
samples. It then calls ``opsd_loss`` for each micro-batch of each optimizer step, with the logits of the training
forward pass.

A sample holds two token sequences. The samples class gives their requests (``reef.samples.distill.HintSamples``),
and the training service renders them:

- the student's sequence: the request, then the student's replies;
- the teacher sequence. For a failed attempt it is the request with the hint, then the same reply tokens. For a
  solved attempt it is the student's own sequence.

Two sets of weights score the teacher sequences, and the teacher sequence of a sample selects its set:

- the self-teacher scores each sequence that differs from the student's. It is a copy of the model's weights that
  moves toward the trained weights after every step, and it reads the hint;
- the anchor scores each sequence that is the student's own. It is the weights of the start, which do not move.

So a failed attempt moves the student toward what the model does with the hint, and a solved attempt holds the
student at what the model did before training. The weight of each sample comes with its row: 1 for a failed
attempt, the anchor weight for a solved one.

Each step below is a function of ``reef.train.slime_backend.objectives.distill``, which holds the tensor-parallel
details. For score centering, which is outside the method, the loss calls the library's function.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from typing import Any

import torch

from reef.train.slime_backend.objectives.distill import (
    TEACHER_BATCH_KEYS,
    DistillAlgorithmSettings,
    settings_from_args,
)
from reef.train.slime_backend.objectives.distill.objective import (
    batch_sample_weights,
    distill_loss,
    full_vocabulary_divergences,
    leave_out_first_response_tokens,
    loss_metrics,
    student_response_rows,
    sum_of_weighted_sample_means,
    top_k_divergences,
    truncated_importance_weights,
)
from reef.train.slime_backend.objectives.distill.teacher import (
    ACTOR_TAG,
    MovingCopy,
    TeacherWeights,
    compute_teacher_rows,
    process_teacher_weights,
)

#: The actor's backup tag of the anchor's weights, beside ``ACTOR_TAG`` and the self-teacher's ``TEACHER_TAG``.
ANCHOR_TAG = "opsd_anchor"
#: The batch key of the marks that ``opsd_actor_pre_train`` sets: 1.0 for an anchor sample, 0.0 for a hinted one.
ANCHOR_SAMPLES_KEY = "opsd_anchor_samples"
#: The sample columns that one teacher pass reads.
PASS_KEYS = ("tokens", "teacher_tokens", "response_lengths", "loss_masks")


class StartingWeights(TeacherWeights):
    """The weights that score the solved attempts: the weights of the worker's start, or a named checkpoint.

    Values: ``checkpoint`` is a path string; empty selects the weights that the model holds at the first call of
    ``keep``.
    Purpose: ``opsd_actor_pre_train`` calls ``keep`` before each step and switches the weights in for the anchor's
    pass. The weights live in the actor's backups under ``ANCHOR_TAG`` and never move. A named checkpoint must
    fit the actor's model and parallel layout, as the checkpoint of a separate teacher must.
    """

    def __init__(self, checkpoint: str) -> None:
        self.checkpoint = checkpoint.strip()

    def keep(self, actor: Any) -> None:
        """Copy the model's weights into the backups, unless a copy exists or a checkpoint is named.

        The first call runs before the first optimizer step of the worker, so the copy holds the weights of the
        start even when the first steps hold no solved attempt.
        """
        backuper = actor.weights_backuper
        if not self.checkpoint and ANCHOR_TAG not in backuper.backup_tags:
            backuper.backup(ANCHOR_TAG)

    def switch_in(self, actor: Any) -> None:
        backuper = actor.weights_backuper
        backuper.backup(ACTOR_TAG)
        if ANCHOR_TAG not in backuper.backup_tags:
            if not self.checkpoint:
                raise RuntimeError("the anchor's weights are not kept: call keep before the first optimizer step")
            actor.load_other_checkpoint(ANCHOR_TAG, self.checkpoint)
        else:
            actor._switch_model(ANCHOR_TAG)

    def switch_out(self, actor: Any) -> None:
        actor._switch_model(ACTOR_TAG)


#: The anchor of this process, by its checkpoint: ``process_anchor_weights`` builds it at its first call.
PROCESS_ANCHORS: dict[str, StartingWeights] = {}


def process_anchor_weights(checkpoint: str) -> StartingWeights:
    """The anchor's weights of this worker process, built at the first call and the same object afterwards."""
    if checkpoint not in PROCESS_ANCHORS:
        PROCESS_ANCHORS[checkpoint] = StartingWeights(checkpoint)
    return PROCESS_ANCHORS[checkpoint]


def anchor_samples(rollout_data: dict[str, Any]) -> list[bool]:
    """For each sample, whether the anchor scores it: its teacher sequence is the student's own sequence.

    The two columns can be on different devices and of different integer types: only the token ids count.
    """
    return [
        teacher_tokens.shape == tokens.shape
        and bool(torch.equal(teacher_tokens.to(device=tokens.device, dtype=tokens.dtype), tokens))
        for teacher_tokens, tokens in zip(rollout_data["teacher_tokens"], rollout_data["tokens"], strict=True)
    ]


def score_samples(
    actor: Any,
    rollout_data: dict[str, Any],
    sample_indices: list[int],
    weights: TeacherWeights,
    settings: DistillAlgorithmSettings,
) -> None:
    """Score the teacher sequences of the samples at ``sample_indices`` with ``weights``.

    One forward-only pass runs over those samples (``compute_teacher_rows``). Its rows go to the same positions of
    the batch's ``distill_teacher_*`` columns, which are made at the first call. Without indices no pass runs.
    """
    if not sample_indices:
        return
    selected = {key: [rollout_data[key][index] for index in sample_indices] for key in PASS_KEYS}
    compute_teacher_rows(actor, selected, weights, settings)
    for key in TEACHER_BATCH_KEYS:
        rows = selected.get(key)
        # A pipeline stage that is not the last one keeps no rows: the loss does not run there.
        if rows is None:
            continue
        column = rollout_data.setdefault(key, [None] * len(rollout_data["teacher_tokens"]))
        for index, row in zip(sample_indices, rows, strict=True):
            column[index] = row


def opsd_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """Before the worker trains the samples of a job: each sample's teacher scores the student's replies.

    ``OpsdAlgorithm.before_train`` names this function. ``rollout_data`` holds the worker's samples. The function
    adds the teacher's rows of each sample (``distill_teacher_topk_ids`` and the two other keys of the top-K
    representation, or ``distill_teacher_log_probs`` with ``top-k`` 0), and ``opsd_anchor_samples``: 1.0 for each
    sample that the anchor scored, else 0.0. ``ValueError``: a sample has no teacher sequence.
    """
    if not rollout_data.get("teacher_tokens"):
        raise ValueError("every distill sample must carry teacher_tokens")
    from slime.observability.timer import timer

    settings = settings_from_args(actor.args)

    # 1. The anchor is a copy of the weights that the worker starts with, or the checkpoint that
    #    ``anchor-checkpoint`` names. The worker takes the copy before its first optimizer step.
    anchor = process_anchor_weights(actor.args.distill_anchor_checkpoint)
    anchor.keep(actor)

    # 2. The self-teacher is a second copy of the weights. Before each pass it moves toward the trained weights by
    #    ``teacher_update_rate``: 0 keeps the weights of the start, and 1 is the trained model itself.
    self_teacher = process_teacher_weights(settings)

    # 3. The samples whose teacher sequence is the student's own are the solved attempts: the anchor scores them.
    #    The self-teacher scores the other samples, whose teacher sequence holds the hint.
    anchored = anchor_samples(rollout_data)
    rollout_data[ANCHOR_SAMPLES_KEY] = [float(is_anchor) for is_anchor in anchored]
    hinted_indices = [index for index, is_anchor in enumerate(anchored) if not is_anchor]
    anchor_indices = [index for index, is_anchor in enumerate(anchored) if is_anchor]

    # 4. One forward pass on the self-teacher's weights over the hinted teacher sequences keeps the teacher's
    #    distribution at each token of the student's replies. A step without a failed attempt has no pass, and
    #    the copy still moves, so the teacher follows the policy by the count of steps.
    with timer("distill_teacher"):
        if hinted_indices:
            score_samples(actor, rollout_data, hinted_indices, self_teacher, settings)
        elif isinstance(self_teacher, MovingCopy):
            self_teacher.switch_in(actor)
            self_teacher.switch_out(actor)

    # 5. One forward pass on the anchor's weights over the solved attempts' own sequences. After the passes the
    #    model holds the trained weights again.
    with timer("opsd_anchor"):
        score_samples(actor, rollout_data, anchor_indices, anchor, settings)


def opsd_loss(
    args: Namespace,
    batch: dict[str, Any],
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Each optimizer step: the divergence between each sample's teacher and the student at each trained token.

    ``OpsdAlgorithm.loss`` names this function. ``batch`` is one micro-batch, with the teachers' rows and the
    marks that ``opsd_actor_pre_train`` kept. ``logits`` is the training forward pass over the student's
    sequences, which hold no hint. ``sum_of_sample_mean`` reduces the values of the trained tokens: the sum of
    each sample's mean, or with ``--calculate-per-token-loss`` the sum over all tokens, which Slime divides by the
    count of trained tokens of the step. Returns the loss and the metrics of the micro-batch.

    The metrics of ``loss_metrics``, and three more with the same reduction: ``opsd_hinted_divergence`` and
    ``opsd_anchor_divergence`` are the divergence of the hinted and of the anchor samples without any weight, and
    ``opsd_anchor_share`` is the part of the reduction that the anchor samples hold. ``RuntimeError``: the
    pre-train function did not mark the batch.
    """
    settings = settings_from_args(args)
    if bool(args.score_centering):
        return distill_loss(args, batch, logits, sum_of_sample_mean)

    # 1. The student's logits at each token of its replies.
    student_rows = student_response_rows(args, batch, logits)

    # 2. The divergence between the sample's teacher and the student, at each token. The ``divergence`` setting
    #    names it: ``forward``, OPSD's default, is KL(teacher || student). By default each distribution is its
    #    probabilities at the K ids that the teacher ranks highest, plus one bucket for all other ids.
    if settings.exact:
        divergences = full_vocabulary_divergences(
            args, batch, student_rows, divergence=settings.divergence, jsd_beta=settings.jsd_beta
        )
    else:
        divergences = top_k_divergences(settings, batch, student_rows)

    # 3. The first ``skip_response_tokens`` tokens of each sample are left out of the loss. OPSD trains every
    #    token by default.
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )

    # 4. The weight of each sample, from its row: 1 for a failed attempt whose teacher read a hint, the anchor
    #    weight for a solved attempt, and 0 for a failed attempt without a hint (``reef.samples.distill``).
    sample_weights = batch_sample_weights(batch)

    # 5. Truncated importance weights, which OPSD turns off by default (``importance_sampling_cap`` 0).
    importance_weights, metrics = truncated_importance_weights(
        args,
        batch,
        logits,
        loss_masks,
        sum_of_sample_mean,
        cap=settings.importance_sampling_cap,
        level=settings.importance_sampling_level,
    )

    # 6. The loss: for each sample, its weight times the reduced divergence of its tokens; then the sum over the
    #    samples.
    loss = sum_of_weighted_sample_means(divergences, importance_weights, sample_weights, sum_of_sample_mean, logits)
    metrics.update(loss_metrics(loss, divergences, sample_weights, sum_of_sample_mean))

    # 7. The divergence of each kind of sample by itself, so a run shows the two terms apart.
    anchor_marks = batch.get(ANCHOR_SAMPLES_KEY)
    if anchor_marks is None:
        raise RuntimeError(f"{ANCHOR_SAMPLES_KEY} is missing: the pre-train hook did not mark this batch")
    is_anchor = torch.cat(
        [
            torch.full_like(sample, float(mark), dtype=torch.float32)
            for sample, mark in zip(divergences, anchor_marks, strict=True)
        ],
        dim=0,
    )
    divergence = torch.cat(divergences, dim=0).detach()
    metrics["opsd_hinted_divergence"] = sum_of_sample_mean(divergence * (1.0 - is_anchor))
    metrics["opsd_anchor_divergence"] = sum_of_sample_mean(divergence * is_anchor)
    metrics["opsd_anchor_share"] = sum_of_sample_mean(is_anchor)
    return loss, metrics

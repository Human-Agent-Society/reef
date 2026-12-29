"""GPU workers: OPSD's two worker functions, the two teachers' passes and the loss.

``OpsdAlgorithm`` names the two functions, in ``before_train`` and ``loss``, and each Megatron worker imports them
when it starts. Before a worker trains the samples of a job, it calls ``opsd_actor_pre_train`` once, with those
samples. It then calls ``opsd_loss`` for each micro-batch of each optimizer step, with the logits of the training
forward pass.

A sample holds two token sequences, which the training service renders:

- the student's sequence: the request, then the student's replies;
- the teacher sequence. For a sample with a teacher request it is that request, which holds the hint, then the
  same reply tokens. For a sample without one it is the student's own sequence.

Two sets of weights score the teacher sequences, and the teacher sequence of a sample selects its set:

- the self-teacher scores each sequence that differs from the student's. It is a copy of the model's weights that
  moves toward the trained weights after every step, and it reads the hint;
- the anchor scores each sequence that is the student's own. It is the weights of the start, which do not move.

A job can get new workers, which start from the checkpoint of the job before. So neither set can be a copy that
only the worker's memory holds: the anchor loads the base model, and the self-teacher's copy is kept in a file
beside the checkpoints (``KeptCopy``).

So a failed attempt moves the student toward what the model does with the hint, and a solved attempt holds the
student at what the model did before training. The score of a sample gives its weight (``outcome_weights``):
the weight of its row for a sample with a hint, the anchor weight for a solved attempt, and 0 for a failed attempt
without a hint, which has no target.

Each step below is a function of ``reef.train.slime_backend.objectives.distill``, which holds the tensor-parallel
details. For score centering, which is outside the method, the loss calls the library's function.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from reef.train.slime_backend.objectives.distill.algorithm import (
    TEACHER_BATCH_KEYS,
    DistillAlgorithmSettings,
    settings_from_args,
)
from reef.train.slime_backend.objectives.distill.objective import (
    batch_sample_weights,
    distill_loss,
    full_vocabulary_divergences,
    full_vocabulary_divergences_with_sampled,
    leave_out_first_response_tokens,
    loss_metrics,
    restricted_divergence,
    sampled_reverse_kl,
    student_response_rows,
    sum_of_weighted_sample_means,
    truncated_importance_weights,
)
from reef.train.slime_backend.objectives.distill.teacher import (
    ACTOR_TAG,
    TEACHER_TAG,
    CurrentWeights,
    TeacherWeights,
    compute_teacher_rows,
    mix_teacher_weights,
)

logger = logging.getLogger(__name__)

#: The directory of the self-teacher's kept copies, one file for each rank (``KeptCopy``), beside the directory of the
#: Megatron checkpoints (``--save``).
KEPT_COPY_DIRECTORY = "opsd-self-teacher"

#: The actor's backup tag of the anchor's weights, beside ``ACTOR_TAG`` and the self-teacher's ``TEACHER_TAG``.
ANCHOR_TAG = "opsd_anchor"
#: The batch key of the marks that ``opsd_actor_pre_train`` sets: 1.0 for an anchor sample, 0.0 for a hinted one.
ANCHOR_SAMPLES_KEY = "opsd_anchor_samples"
#: The sample columns that one teacher pass reads.
PASS_KEYS = ("tokens", "teacher_tokens", "response_lengths", "loss_masks")


class StartingWeights(TeacherWeights):
    """The weights that score the solved attempts: a named checkpoint, or the weights of the worker's start.

    Values: ``checkpoint`` is a path string; empty selects the weights that the model holds at the first call of
    ``keep``, which are the weights of the start only in the first job of a scenario.
    Purpose: ``opsd_actor_pre_train`` calls ``keep`` before each step and switches the weights in for the anchor's
    pass. The weights live in the actor's backups under ``ANCHOR_TAG`` and never move. A named checkpoint must
    fit the actor's model and parallel layout, as the checkpoint of a separate teacher must. Its own tracker
    selects its iteration. With LoRA, a base model is the anchor without the adapters that the job trained, and
    a checkpoint that holds adapters keeps its own (``load_frozen_checkpoint`` of the actor).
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
            actor.load_frozen_checkpoint(ANCHOR_TAG, self.checkpoint)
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


def anchor_checkpoint(args: Namespace) -> str:
    """The checkpoint of the anchor: the one that ``anchor-checkpoint`` names, else the first start of the scenario.

    The first start holds the weights before any job, and every job's workers can load it. It is the reference
    model (``--ref-load``) when the arguments name one, else the model of the scenario (``--hf-checkpoint``):
    the same order as the first load of a Megatron Bridge start (``use_megatron_bridge_first_start_load``). A
    process that runs one job outside a Reef service can set ``--hf-checkpoint`` to the start of that job, and it
    then names the first start as the reference model. Empty, without any of the three: the anchor is the weights
    that the worker starts with.
    """
    return args.distill_anchor_checkpoint.strip() or args.ref_load or args.hf_checkpoint or ""


def kept_held_rollouts(kept: dict[str, Any], loaded_rollout: int | None, trained_samples: int) -> list[int | None]:
    """The rollouts whose checkpoints have the weights that a kept copy (``KeptCopy``) last moved toward.

    ``kept`` holds the metadata of the copy. The reading worker loaded ``loaded_rollout``, at ``trained_samples``.
    """
    if "held_rollouts" in kept:
        return list(kept["held_rollouts"])
    if "held_rollout" in kept:
        # The version before ``held_rollouts`` names the last of them only.
        return [kept["held_rollout"]]
    # An earlier version wrote ``loaded_rollout``, the rollout that its worker started from. The copy could move toward
    # later weights of the same job, and then it moved at more samples than the reading worker holds. A file of the
    # earliest format names no rollout, and belongs to no checkpoint.
    if "loaded_rollout" in kept and kept["loaded_rollout"] == loaded_rollout and kept["moved_at"] <= trained_samples:
        return [loaded_rollout]
    return []


class KeptCopy(TeacherWeights):
    """The self-teacher: a copy of the weights that moves toward the policy, kept from one job to the next.

    Values: ``update_rate`` is a number in [0, 1); ``path`` is the file of the kept copy, or None to keep it in
    the worker's memory only; ``writes_kept`` controls whether this rank writes the shared shard file;
    ``has_expert_bias`` is whether the model balances its experts with a bias (``--moe-router-enable-expert-bias``).
    ``weights_persisted`` tracks whether ``weights`` have been written to ``path``; ``backup_dirty`` tracks whether
    ``weights`` differ from the actor's ``TEACHER_TAG`` backup.
    Purpose: ``opsd_actor_pre_train`` switches it in for the pass over the hinted samples (or calls ``advance``
    without swapping weights when there are no hinted samples). Before the pass the copy moves toward the model's
    weights by ``update_rate``, once for the same weights: a job that runs again does not move it twice. The copy
    is a float32 accumulator, so a small move does not vanish in bfloat16 rounding. Metadata is stored beside the
    weights in ``<path>.meta.json`` so branch checks and ``update_rate == 0`` updates avoid rewriting or reading
    multi-GB weight tensors.

    The jobs of a save root share the file, and a job can start from any checkpoint that the root kept. So the
    metadata names the checkpoints that its copy belongs to: ``trained_rollout``, the rollout that the writing
    worker trained at its last pass, and ``held_rollouts``, the rollouts whose checkpoints have the model's weights
    at that pass (None for the startup weights). A new worker takes the copy in two cases only (``read_kept``): when
    it loaded the checkpoint of ``trained_rollout``, it goes on after the writer and the copy moves; or when it
    loaded a checkpoint of ``held_rollouts``, it trains from the writer's weights again and the copy already moved
    toward them. A copy of another branch matches neither, and the copy starts again from the model's weights.

    When every optimizer step of ``trained_rollout`` was skipped, its checkpoint has the weights of ``held_rollouts``
    too, and the metadata then names it there (``record_skipped_rollout``). The next worker can load any of these
    checkpoints, because the training service can still refuse the new one. With ``has_expert_bias`` such a rollout can
    still change the weights: Megatron updates the bias before it skips the step. If a bias changed on any rank, the
    rollout counts as trained: the metadata does not name it in ``held_rollouts``, and the copy moves.
    """

    def __init__(
        self, update_rate: float, path: Path | None, *, writes_kept: bool = True, has_expert_bias: bool = False
    ) -> None:
        if not 0 <= update_rate < 1:
            raise ValueError(f"the kept copy needs an update rate in [0, 1), got {update_rate}")
        self.update_rate = update_rate
        self.path = path
        self.writes_kept = writes_kept
        self.has_expert_bias = has_expert_bias
        self.weights: dict[str, torch.Tensor] = {}
        #: With ``has_expert_bias``, a copy of this rank's expert biases at this worker's last pass, by weight name.
        #: Empty on a rank without a router.
        self.expert_biases: dict[str, torch.Tensor] = {}
        #: This worker's count of trained samples for the weights that the copy last moved toward. None: the copy did
        #: not move toward the weights that the worker loaded, or that a rollout without an optimizer step changed.
        self.moved_at: int | None = None
        #: The rollouts whose checkpoints have the model's weights at this worker's last pass, None for the startup
        #: weights. The last one is the rollout that this worker loaded, or saved before that pass.
        self.held_rollouts: list[int | None] = []
        #: The rollout that this worker trained after its last pass, None before the first pass.
        self.trained_rollout: int | None = None
        self.weights_persisted = False
        self.backup_dirty = True

    def meta_path(self) -> Path | None:
        """Return the lightweight JSON metadata file beside ``self.path``, or None."""
        if self.path is None:
            return None
        return self.path.with_name(self.path.name + ".meta.json")

    def read_meta(self) -> dict[str, Any] | None:
        """Read ``meta_path``, or return None when it holds no metadata. The caller compares its size and mtime with
        those of the weights file."""
        meta_file = self.meta_path()
        if meta_file is None or not meta_file.is_file():
            return None
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return meta if isinstance(meta, dict) else None

    def read_kept(self, args: Namespace, training_rollout_id: int, trained_samples: int) -> bool:
        """Load the kept copy when it belongs to the checkpoint that this worker loaded (the class docstring)."""
        if self.path is None or not self.path.is_file():
            return False
        loaded_rollout = args.ckpt_step
        # The data-parallel replicas share the file, and their writer can replace it while another rank reads it. The
        # writer replaces the weights first and then the metadata. So this rank reads the metadata first, and takes
        # the weights and their stat from one open file. Metadata of other weights does not count: then the weights
        # file has its own.
        kept = self.read_meta()
        with self.path.open("rb") as weights_file:
            weight_stat = os.fstat(weights_file.fileno())
            if (
                kept is None
                or kept.get("weights_mtime_ns") != weight_stat.st_mtime_ns
                or kept.get("weights_size") != weight_stat.st_size
            ):
                kept = torch.load(weights_file, map_location="cpu", weights_only=True)
            # The rollouts decide, not the writer's count of samples. A worker that loaded a checkpoint without the
            # optimizer state only estimates its count, so the two counts can differ for the same weights.
            held_rollouts = kept_held_rollouts(kept, loaded_rollout, trained_samples)
            goes_on = loaded_rollout is not None and kept.get("trained_rollout") == loaded_rollout
            runs_again = loaded_rollout in held_rollouts
            if (
                goes_on
                and not (args.no_load_optim or args.finetune or self.has_expert_bias)
                and kept["moved_at"] == trained_samples
            ):
                # An earlier version does not record that every step of the rollout was skipped. The count, which the
                # optimizer state restored, is then still the one of the writer's pass. With an expert bias, the same
                # count does not prove the same weights, so only ``held_rollouts`` does.
                runs_again = True
            if not goes_on and not runs_again:
                logger.warning(
                    "opsd: the kept self-teacher at %s belongs to another checkpoint (it moved toward rollouts %s and "
                    "trained rollout %s; this worker loaded rollout %s): the copy starts again from the model's "
                    "weights",
                    self.path,
                    held_rollouts,
                    kept.get("trained_rollout"),
                    loaded_rollout,
                )
                return False
            if "weights" not in kept:
                kept["weights"] = torch.load(weights_file, map_location="cpu", weights_only=True)["weights"]
        self.weights = kept["weights"]
        self.weights_persisted = True
        self.backup_dirty = True
        if runs_again:
            self.moved_at = trained_samples
            # The checkpoint that this worker loaded has the weights of all these rollouts. When it is an earlier one,
            # this worker can train the later numbers again. Its checkpoints then replace those rollouts.
            self.held_rollouts = [
                *(
                    rollout
                    for rollout in held_rollouts
                    if rollout != loaded_rollout and (rollout is None or rollout < training_rollout_id)
                ),
                loaded_rollout,
            ]
        logger.info("opsd: the self-teacher goes on from %s, moved at %d trained samples", self.path, kept["moved_at"])
        return True

    def write_kept(self, *, weights_changed: bool, held_rollouts: list[int | None]) -> None:
        """Write the metadata, with the checkpoints that the copy belongs to. Write the weights only when they
        changed, or when the file does not hold them yet."""
        if self.path is None or not self.writes_kept:
            return
        rollouts = {
            "moved_at": self.moved_at,
            "held_rollouts": held_rollouts,
            "trained_rollout": self.trained_rollout,
            # Earlier versions read one of these two keys, which name the rollout before ``trained_rollout``. So they
            # also take the copy from the last two checkpoints, but not from an earlier one of ``held_rollouts``. They
            # do not know that ``trained_rollout`` was skipped: from its checkpoint they move the copy once more.
            "held_rollout": self.held_rollouts[-1],
            "loaded_rollout": self.held_rollouts[-1],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if weights_changed or not self.weights_persisted or not self.path.is_file():
            # The file appears whole or not at all: a worker that dies while it writes leaves the copy of the job
            # before.
            partial = self.path.with_name(self.path.name + ".partial")
            torch.save({**rollouts, "weights": self.weights}, partial)
            os.replace(partial, self.path)
            self.weights_persisted = True
        meta_file = self.meta_path()
        if meta_file is not None:
            weight_stat = self.path.stat()
            meta = {**rollouts, "weights_mtime_ns": weight_stat.st_mtime_ns, "weights_size": weight_stat.st_size}
            partial_meta = meta_file.with_name(meta_file.name + ".partial")
            partial_meta.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(partial_meta, meta_file)

    def expert_bias_changed(self, backed_up_weights: Callable[[str], Mapping[str, torch.Tensor]]) -> bool:
        """Whether an expert bias changed on any rank since the last pass, by the backup that the actor made since."""
        biases = backed_up_weights(ACTOR_TAG)
        changed = any(not torch.equal(bias, biases[name]) for name, bias in self.expert_biases.items())
        if torch.distributed.is_initialized():
            # A pipeline stage without a router, or with an unchanged one, must move its part of the copy too. All
            # ranks get here together: they have the same arguments, and they skip the same optimizer steps.
            from slime.utils.distributed_utils import get_gloo_group

            on_any_rank = torch.tensor(int(changed), device="cpu")
            torch.distributed.all_reduce(on_any_rank, op=torch.distributed.ReduceOp.MAX, group=get_gloo_group())
            changed = bool(on_any_rank.item())
        return changed

    def record_skipped_rollout(self, backed_up_weights: Callable[[str], Mapping[str, torch.Tensor]]) -> None:
        """Name ``trained_rollout`` in the metadata as one of the rollouts whose checkpoints have the model's weights,
        unless the rollout changed an expert bias.

        The weights file stays as it is: the copy already moved toward these weights.
        """
        if self.has_expert_bias and self.expert_bias_changed(backed_up_weights):
            self.moved_at = None
            return
        self.write_kept(weights_changed=False, held_rollouts=[*self.held_rollouts, self.trained_rollout])

    def advance(self, actor: Any) -> bool:
        """Initialize or advance the kept self-teacher toward the actor without switching model weights.

        Returns True when floating-point teacher weights changed (so ``TEACHER_TAG`` needs refreshing before a pass).
        """
        backuper = actor.weights_backuper
        trained_samples = int(actor.opt_param_scheduler.num_steps)
        if TEACHER_TAG not in backuper.backup_tags:
            backuper.backup(TEACHER_TAG)
            self.held_rollouts = [actor.args.ckpt_step]
            if not self.read_kept(actor.args, actor.training_rollout_id, trained_samples):
                self.weights = {
                    name: tensor.float() if tensor.is_floating_point() else tensor.clone()
                    for name, tensor in backuper.get(TEACHER_TAG).items()
                }
                self.weights_persisted = False
                self.backup_dirty = True
        backuper.backup(ACTOR_TAG)
        if self.has_expert_bias:
            self.expert_biases = {
                name: tensor.clone() for name, tensor in backuper.get(ACTOR_TAG).items() if "expert_bias" in name
            }
        has_new_weights = self.moved_at != trained_samples
        if self.trained_rollout is not None:
            # The model holds the rollout that this worker trained and saved last. A new worker that runs the present
            # job again loads that checkpoint, not the one that this worker loaded.
            if has_new_weights:
                self.held_rollouts = []
            self.held_rollouts.append(self.trained_rollout)
        self.trained_rollout = actor.training_rollout_id
        weights_changed = has_new_weights and self.update_rate > 0.0
        if weights_changed:
            mix_teacher_weights(self.weights, backuper.get(ACTOR_TAG), self.update_rate)
            self.backup_dirty = True
        self.moved_at = trained_samples
        # Even a copy that did not move writes its metadata so a new worker continuing this rollout finds it.
        self.write_kept(weights_changed=weights_changed, held_rollouts=self.held_rollouts)
        return weights_changed

    def switch_in(self, actor: Any) -> None:
        self.advance(actor)
        if self.backup_dirty:
            teacher_backup = actor.weights_backuper.get(TEACHER_TAG)
            for name, weights in self.weights.items():
                teacher_backup[name].copy_(weights)
            self.backup_dirty = False
        actor._switch_model(TEACHER_TAG)

    def switch_out(self, actor: Any) -> None:
        actor._switch_model(ACTOR_TAG)


#: The self-teacher of this process: ``process_self_teacher`` builds it at its first call.
PROCESS_SELF_TEACHERS: list[TeacherWeights] = []


def kept_copy_shard_identity() -> tuple[int, bool]:
    """Return ``(rank_id, writes_kept)`` for the kept self-teacher file.

    On data-parallel runs, replicas share the DP-source rank's file and only DP rank 0 writes it.
    """
    if not torch.distributed.is_initialized():
        return 0, True
    try:
        from megatron.core import mpu

        if mpu.get_data_parallel_world_size() > 1:
            return int(mpu.get_data_parallel_src_rank()), bool(mpu.get_data_parallel_rank() == 0)
    except (ImportError, AssertionError, RuntimeError):
        pass
    return int(torch.distributed.get_rank()), True


def kept_copy_path(args: Namespace) -> Path | None:
    """The file of this worker's kept copy: beside the Megatron checkpoints, one per model-parallel shard. None
    without ``--save``."""
    if not args.save:
        return None
    rank, _ = kept_copy_shard_identity()
    return Path(args.save).parent / KEPT_COPY_DIRECTORY / f"rank-{rank}.pt"


def process_self_teacher(args: Namespace, settings: DistillAlgorithmSettings) -> TeacherWeights:
    """The self-teacher of this worker process, built at the first call and the same object afterwards: the
    model's current weights with ``teacher_update_rate`` 1, else a kept copy."""
    if not PROCESS_SELF_TEACHERS:
        if settings.teacher_update_rate >= 1.0:
            PROCESS_SELF_TEACHERS.append(CurrentWeights())
        else:
            _, writes_kept = kept_copy_shard_identity()
            PROCESS_SELF_TEACHERS.append(
                KeptCopy(
                    settings.teacher_update_rate,
                    kept_copy_path(args),
                    writes_kept=writes_kept,
                    has_expert_bias=args.moe_router_enable_expert_bias,
                )
            )
    return PROCESS_SELF_TEACHERS[0]


def anchor_samples(rollout_data: dict[str, Any]) -> list[bool]:
    """For each sample, whether the anchor scores it: its teacher sequence is the student's own sequence.

    The two columns can be on different devices and of different integer types: only the token ids count.
    """
    return [
        teacher_tokens.shape == tokens.shape
        and bool(torch.equal(teacher_tokens.to(device=tokens.device, dtype=tokens.dtype), tokens))
        for teacher_tokens, tokens in zip(rollout_data["teacher_tokens"], rollout_data["tokens"], strict=True)
    ]


def outcome_weights(
    row_weights: Sequence[float],
    rewards: Sequence[float],
    anchored: Sequence[bool],
    *,
    success_reward_threshold: float,
    anchor_weight: float,
) -> list[float]:
    """The weight in the loss of each sample, from the weight of its row, its score and its teacher.

    - A sample with a hint (not ``anchored``): the weight of its row, which is 1 without a weight of its own.
    - A solved attempt, ``anchored`` and with a score of ``success_reward_threshold`` or more: the row's weight
      times ``anchor_weight``.
    - A failed attempt without a hint, ``anchored`` and below the threshold: 0. It has no target: the weights of
      the start would hold the model at an attempt that failed.
    """
    return [
        float(weight) * (1.0 if not is_anchor else anchor_weight if float(reward) >= success_reward_threshold else 0.0)
        for weight, reward, is_anchor in zip(row_weights, rewards, anchored, strict=True)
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


#: The half-precision wrappers of this process whose forward pass hands out the logits in the dtype of the weights.
LOGITS_DTYPE_KEPT: list[Any] = []


def keep_logits_dtype(actor: Any) -> None:
    """Let the model of ``actor`` hand out its logits in the dtype of the weights, for all later forward passes.

    Megatron's half-precision wrapper (``Float16Module``) converts the output of the last stage to float32. For
    one attempt at a terminal task that is a tensor of tens of thousands of rows times 250 thousand ids: 60 GB
    for 64 thousand tokens, beside the half-precision tensor that it copies, and as much again for its gradient.
    The top-K teacher pass and the top-K loss read the logits in blocks of ``log_probs_chunk_size`` rows and
    convert each block to float32, so their values are the same and the whole tensor is never float32. A model
    that is not wrapped, such as a float32 model, keeps its output.
    """
    chunks = [chunk for chunk in actor.model if isinstance(chunk, torch.nn.Module)]
    if not chunks:
        return
    from megatron.core.transformer.module import Float16Module

    for chunk in chunks:
        for module in chunk.modules():
            if isinstance(module, Float16Module) and not any(module is kept for kept in LOGITS_DTYPE_KEPT):
                module.forward = functools.partial(module.forward, fp32_output=False)  # type: ignore[method-assign]
                LOGITS_DTYPE_KEPT.append(module)


def opsd_actor_pre_train(actor: Any, rollout_data: dict[str, Any]) -> None:
    """Before the worker trains the samples of a job: each sample's teacher scores the student's replies.

    ``OpsdAlgorithm.before_train`` names this function. ``rollout_data`` holds the worker's samples. The function
    adds the teacher's rows of each sample (``distill_teacher_topk_ids`` and the two other keys of the top-K
    representation, or ``distill_teacher_log_probs`` with ``top-k`` 0), and ``opsd_anchor_samples``: 1.0 for each
    sample that the anchor scored, else 0.0. It sets each sample's weight in the loss from its score
    (``outcome_weights``). ``ValueError``: a sample has no teacher sequence.
    """
    if not rollout_data.get("teacher_tokens"):
        raise ValueError("every distill sample must carry teacher_tokens")
    from slime.observability.timer import timer

    settings = settings_from_args(actor.args)
    # The top-K passes and the top-K loss read the logits in blocks, so the whole tensor stays half precision.
    # Score centering and the importance weights read the whole tensor with Slime's functions, which need float32.
    if not settings.exact and not bool(actor.args.score_centering) and not settings.importance_sampling_cap > 0:
        keep_logits_dtype(actor)

    # 1. The anchor is the checkpoint that ``anchor-checkpoint`` names, else the first start of the scenario. Without
    #    either it is a copy of the weights that the worker starts with, taken before its first optimizer step.
    anchor = process_anchor_weights(anchor_checkpoint(actor.args))
    anchor.keep(actor)

    # 2. The self-teacher is a second copy of the weights. Before each pass it moves toward the trained weights by
    #    ``teacher_update_rate``: 0 keeps the weights of the start, and 1 is the trained model itself. The copy
    #    is kept in a file, so a new worker goes on from it. After the training steps the actor tells it when every
    #    step was skipped.
    self_teacher = process_self_teacher(actor.args, settings)
    actor.self_teacher = self_teacher

    # 3. The samples whose teacher sequence is the student's own have no hint: the anchor scores them. The
    #    self-teacher scores the other samples, whose teacher sequence holds the hint. Of the samples without a
    #    hint, only the solved attempts have a weight in the loss.
    anchored = anchor_samples(rollout_data)
    rollout_data[ANCHOR_SAMPLES_KEY] = [float(is_anchor) for is_anchor in anchored]
    rollout_data["distill_sample_weights"] = outcome_weights(
        rollout_data["distill_sample_weights"],
        rollout_data["rewards"],
        anchored,
        success_reward_threshold=float(actor.args.distill_success_reward_threshold),
        anchor_weight=float(actor.args.distill_anchor_weight),
    )
    hinted_indices = [index for index, is_anchor in enumerate(anchored) if not is_anchor]
    anchor_indices = [index for index, is_anchor in enumerate(anchored) if is_anchor]

    # 4. One forward pass on the self-teacher's weights over the hinted teacher sequences keeps the teacher's
    #    distribution at each token of the student's replies. A step without a failed attempt has no pass, and
    #    the copy still moves, so the teacher follows the policy by the count of steps.
    with timer("distill_teacher"):
        if hinted_indices:
            score_samples(actor, rollout_data, hinted_indices, self_teacher, settings)
        elif isinstance(self_teacher, KeptCopy):
            self_teacher.advance(actor)

    # 5. One forward pass on the anchor's weights over the own sequences of the samples without a hint. After the passes the
    #    model holds the trained weights again.
    with timer("opsd_anchor"):
        score_samples(actor, rollout_data, anchor_indices, anchor, settings)

    # 6. The passes hand their cached blocks back to the device: the training step of a long attempt needs them.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class BlockTopKDivergence(torch.autograd.Function):
    """Per-row top-K divergence and detached sampled log-prob, computed in row blocks with coalesced TP collectives.

    Values: ``logits`` is the training pass tensor ``[..., V_local]`` in float32, float64, or the weight dtype;
    ``rows`` holds 1D indices ``[R]`` into ``logits.reshape(-1, V_local)``; ``gather_ids`` holds global vocabulary
    ids ``[R, W]`` whose last column is the sampled token; ``teacher_at_ids`` holds ``[R, W - 1]`` teacher
    log-probs (unused for sampled reverse KL); ``teacher_at_sampled`` holds ``[R]`` teacher log-probs at the sampled
    token; ``temperature`` is positive; ``settings`` selects the divergence and top-K distribution; ``block_size``
    is a positive row count; ``tp_group``, ``tp_world``, and ``tp_rank`` describe the tensor-parallel vocab split.
    Returns ``(values, sampled_log_probs)``, each ``[R]`` in ``promote_types(logits.dtype, float32)``, with
    ``sampled_log_probs`` non-differentiable.
    Purpose: ``block_top_k_divergences_with_sampled`` calls it. Two local chunked passes run 2 coalesced forward
    ``all_reduce`` collectives regardless of chunk count. Backward differentiates the compact ``[R, W]`` divergence
    once and writes chunked analytical gradients with 0 collectives.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        rows: torch.Tensor,
        gather_ids: torch.Tensor,
        teacher_at_ids: torch.Tensor,
        teacher_at_sampled: torch.Tensor,
        temperature: float,
        settings: DistillAlgorithmSettings,
        block_size: int,
        tp_group: Any,
        tp_world: int,
        tp_rank: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = logits.reshape(-1, logits.size(-1))
        block_dtype = torch.promote_types(logits.dtype, torch.float32)
        row_count = rows.numel()
        device = logits.device
        if row_count == 0:
            ctx.save_for_backward(logits)
            ctx.empty = True
            values = flat.new_zeros(0, dtype=block_dtype)
            sampled = flat.new_zeros(0, dtype=block_dtype)
            ctx.mark_non_differentiable(sampled)
            return values, sampled

        ctx.empty = False
        v_local = flat.size(-1)
        shard_start = tp_rank * v_local
        width = gather_ids.size(-1)
        in_shard = (gather_ids >= shard_start) & (gather_ids < shard_start + v_local)
        local_ids = (gather_ids - shard_start).clamp(min=0, max=v_local - 1)
        row_max = torch.empty(row_count, dtype=block_dtype, device=device)
        reduced = torch.empty((row_count, width + 1), dtype=block_dtype, device=device)

        # Pass 1: local row maxima and masked gathers at the requested global ids.
        for start in range(0, row_count, block_size):
            positions = slice(start, start + block_size)
            block = flat[rows[positions]].to(block_dtype)
            if temperature != 1.0:
                block = block / temperature
            row_max[positions] = block.max(dim=-1).values
            gathered = torch.gather(block, dim=-1, index=local_ids[positions])
            reduced[positions, :-1] = torch.where(in_shard[positions], gathered, torch.zeros_like(gathered))
        if tp_world > 1:
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)

        # Pass 2: local shifted sum-exponentials using the global row maxima.
        for start in range(0, row_count, block_size):
            positions = slice(start, start + block_size)
            block = flat[rows[positions]].to(block_dtype)
            if temperature != 1.0:
                block = block / temperature
            reduced[positions, -1] = (block - row_max[positions, None]).exp().sum(dim=-1)
        if tp_world > 1:
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=tp_group)

        log_sum = reduced[:, -1].log()
        student_at = reduced[:, :-1] - row_max[:, None] - log_sum[:, None]
        sampled_log_probs = student_at[:, -1].detach()
        if settings.divergence == "reverse" and settings.top_k_distribution == "renormalized":
            values = sampled_reverse_kl(
                student_at[:, -1],
                teacher_at_sampled.to(device=device).float(),
                advantage_clip=settings.advantage_clip,
            )
        else:
            values = restricted_divergence(
                student_at[:, :-1],
                teacher_at_ids.to(device=device),
                divergence=settings.divergence,
                jsd_beta=settings.jsd_beta,
                distribution=settings.top_k_distribution,
            )
        ctx.save_for_backward(
            logits, rows, row_max, log_sum, student_at, in_shard, local_ids, teacher_at_ids, teacher_at_sampled
        )
        ctx.temperature = temperature
        ctx.settings = settings
        ctx.block_size = block_size
        ctx.block_dtype = block_dtype
        ctx.mark_non_differentiable(sampled_log_probs)
        return values, sampled_log_probs

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_output: torch.Tensor, _grad_sampled: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None, None, None, None, None, None, None]:
        if ctx.empty:
            (logits,) = ctx.saved_tensors
            return (torch.zeros_like(logits), None, None, None, None, None, None, None, None, None, None)

        logits, rows, row_max, log_sum, student_at, in_shard, local_ids, teacher_at_ids, teacher_at_sampled = (
            ctx.saved_tensors
        )
        device = logits.device
        flat = logits.reshape(-1, logits.size(-1))
        with torch.enable_grad():
            if ctx.settings.divergence == "reverse" and ctx.settings.top_k_distribution == "renormalized":
                sampled_lp = student_at[:, -1].detach().requires_grad_(True)
                divergence = sampled_reverse_kl(
                    sampled_lp,
                    teacher_at_sampled.to(device=device).float(),
                    advantage_clip=ctx.settings.advantage_clip,
                )
                (grad_sampled,) = torch.autograd.grad(divergence, sampled_lp, grad_outputs=grad_output)
                grad_at = grad_sampled[:, None]
            else:
                topk_lp = student_at[:, :-1].detach().requires_grad_(True)
                divergence = restricted_divergence(
                    topk_lp,
                    teacher_at_ids.to(device=device),
                    divergence=ctx.settings.divergence,
                    jsd_beta=ctx.settings.jsd_beta,
                    distribution=ctx.settings.top_k_distribution,
                )
                (grad_topk,) = torch.autograd.grad(divergence, topk_lp, grad_outputs=grad_output)
                grad_at = torch.zeros_like(student_at)
                grad_at[:, :-1] = grad_topk
        if ctx.temperature != 1.0:
            grad_at = grad_at / ctx.temperature
        grad_sum = grad_at.sum(dim=-1)

        gradient = torch.zeros(logits.shape, dtype=logits.dtype, device=device)
        flat_gradient = gradient.view(-1, gradient.size(-1))
        for start in range(0, rows.numel(), ctx.block_size):
            positions = slice(start, start + ctx.block_size)
            block = flat[rows[positions]].to(ctx.block_dtype)
            if ctx.temperature != 1.0:
                block = block / ctx.temperature
            chunk_grad = (
                -grad_sum[positions, None] * (block - row_max[positions, None] - log_sum[positions, None]).exp()
            )
            masked_grad = torch.where(in_shard[positions], grad_at[positions], torch.zeros_like(grad_at[positions]))
            chunk_grad.scatter_add_(-1, local_ids[positions], masked_grad)
            flat_gradient[rows[positions]] = chunk_grad.to(gradient.dtype)
        return (gradient, None, None, None, None, None, None, None, None, None, None)


def block_top_k_divergences_with_sampled(
    args: Namespace, settings: DistillAlgorithmSettings, batch: dict[str, Any], logits: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per sample, the divergence and detached sampled log-prob at each trained token; zero at other tokens.

    The values are those of ``top_k_divergences`` on the student's rows of ``student_response_rows``, at the
    tokens whose loss mask is above 0. They are computed in blocks of ``log_probs_chunk_size`` rows
    (``BlockTopKDivergence``), so the forward pass uses 2 coalesced TP collectives and the backward pass uses 0.
    The logits can be in the dtype of the weights (``keep_logits_dtype``): each block is float32 (float64 stays
    float64). A chunk size of 0 or less takes all rows as one block. ``NotImplementedError``: the context
    parallel size is above 1.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.loss import get_responses

    if mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("the opsd loss supports context parallel = 1 only")
    device = logits.device
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    # 1. Which row of the logits predicts each response token: the same slicing as the logits', on row numbers.
    row_count = logits.numel() // logits.size(-1)
    row_numbers = torch.arange(row_count, dtype=torch.float32, device=device).view(*logits.shape[:-1], 1)
    response_rows = [
        numbers[:, 0].long()
        for numbers, _tokens in get_responses(
            row_numbers,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=batch["total_lengths"],
            response_lengths=batch["response_lengths"],
            apply_temperature=False,
        )
    ]
    # 2. The trained tokens of each sample, with the teacher's rows and the sampled ids at the same positions.
    kept = [
        torch.nonzero(mask.to(device).reshape(-1)[: rows.numel()] > 0).squeeze(1)
        for mask, rows in zip(batch["loss_masks"], response_rows, strict=True)
    ]
    rows = torch.cat([sample_rows[keep] for sample_rows, keep in zip(response_rows, kept, strict=True)])
    sampled = torch.cat(
        [
            tokens.to(device)[-sample_rows.numel() :][keep] if sample_rows.numel() else tokens.to(device)[:0]
            for tokens, sample_rows, keep in zip(batch["unconcat_tokens"], response_rows, kept, strict=True)
        ]
    ).to(dtype=torch.long)
    teacher_keys = ("distill_teacher_topk_ids", "distill_teacher_topk_log_probs", "distill_teacher_sampled_log_probs")
    for key in teacher_keys:
        if batch.get(key) is None:
            raise RuntimeError(f"{key} is missing: the pre-train hook did not score this batch")
    teacher = {
        key: torch.cat([sample.to(device)[keep] for sample, keep in zip(batch[key], kept, strict=True)])
        for key in teacher_keys
    }
    if settings.divergence == "reverse" and settings.top_k_distribution == "renormalized":
        gather_ids = sampled[:, None]
    else:
        gather_ids = torch.cat([teacher["distill_teacher_topk_ids"].to(dtype=torch.long), sampled[:, None]], dim=-1)
    temperature = float(args.rollout_temperature)
    chunk_size = int(args.log_probs_chunk_size)
    # 3. The divergence and sampled log-prob of each trained token, scattered back into its sample.
    values, sampled_values = BlockTopKDivergence.apply(
        logits,
        rows,
        gather_ids,
        teacher["distill_teacher_topk_log_probs"],
        teacher["distill_teacher_sampled_log_probs"],
        temperature,
        settings,
        chunk_size if chunk_size > 0 else max(rows.numel(), 1),
        tp_group,
        tp_world,
        tp_rank,
    )
    per_sample: list[torch.Tensor] = []
    per_sample_sampled: list[torch.Tensor] = []
    offset = 0
    for sample_rows, keep in zip(response_rows, kept, strict=True):
        sample_count = keep.numel()
        sample_values = values[offset : offset + sample_count]
        sample_lp = sampled_values[offset : offset + sample_count]
        per_sample.append(
            torch.zeros(sample_rows.numel(), dtype=values.dtype, device=device).index_put((keep,), sample_values)
        )
        per_sample_sampled.append(
            torch.zeros(sample_rows.numel(), dtype=sampled_values.dtype, device=device).index_put((keep,), sample_lp)
        )
        offset += sample_count
    return per_sample, per_sample_sampled


def block_top_k_divergences(
    args: Namespace, settings: DistillAlgorithmSettings, batch: dict[str, Any], logits: torch.Tensor
) -> list[torch.Tensor]:
    """Per sample, the divergence on the teacher's K ids at each trained token, ``[R]``; zero at the other tokens."""
    return block_top_k_divergences_with_sampled(args, settings, batch, logits)[0]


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

    # 1. The divergence between the sample's teacher and the student, at each token of the student's replies. The
    #    ``divergence`` setting names it: ``forward``, OPSD's default, is KL(teacher || student). By default each
    #    distribution is its probabilities at the K ids that the teacher ranks highest, plus one bucket for all
    #    other ids.
    # 2. The top-K values are computed in blocks of rows, at the trained tokens only: a whole attempt is one long
    #    sample. The exact representation keeps the teacher's whole rows, so it is for short samples.
    sampled_log_probs: list[torch.Tensor] | None
    if settings.exact:
        if settings.importance_sampling_cap > 0:
            divergences, sampled_log_probs = full_vocabulary_divergences_with_sampled(
                args,
                batch,
                student_response_rows(args, batch, logits),
                divergence=settings.divergence,
                jsd_beta=settings.jsd_beta,
            )
        else:
            divergences = full_vocabulary_divergences(
                args,
                batch,
                student_response_rows(args, batch, logits),
                divergence=settings.divergence,
                jsd_beta=settings.jsd_beta,
            )
            sampled_log_probs = None
    elif settings.importance_sampling_cap > 0:
        divergences, sampled_log_probs = block_top_k_divergences_with_sampled(args, settings, batch, logits)
    else:
        divergences = block_top_k_divergences(args, settings, batch, logits)
        sampled_log_probs = None

    # 3. The first ``skip_response_tokens`` tokens of each sample are left out of the loss. OPSD trains every
    #    token by default.
    loss_masks, sum_of_sample_mean = leave_out_first_response_tokens(
        args, batch, settings.skip_response_tokens, sum_of_sample_mean
    )

    # 4. The weight of each sample, as ``opsd_actor_pre_train`` set it: the weight of its row for a sample with a
    #    hint, the anchor weight for a solved attempt, and 0 for a failed attempt without a hint.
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
        student_log_probs=sampled_log_probs,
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

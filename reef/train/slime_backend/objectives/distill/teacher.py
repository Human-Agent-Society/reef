"""The teacher on the actor: whose weights it runs on, and the forward-only pass that scores the samples.

This is the first of a distillation family's two teacher paths; a teacher
served by its own engine is scored by ``teacher_engine`` in the training component. The
weights here are the student's own (the current ones, or a slow-moving copy
of them: the SDFT reference's ``ref_model`` that moves toward the policy by
the update rate after every step, a frozen snapshot at rate 0) or another
model's, loaded once from its checkpoint. They live in the actor's weight
backups (Slime's ``TensorBackuper``: bfloat16 tensors pinned on the host,
restored into the model by tag) beside the actor's own copy: a pass backs
the actor up, switches the teacher in, runs, and switches the actor back,
so the trained weights are what the step starts from. Loading and seeding
happen lazily in the first pre-train hook rather than at actor init: a
colocated actor sleeps between the two with its process groups retired,
and the backup walks the model through them. Each job runs new workers, so
a moving copy that continues across jobs (``teacher_across_jobs``) is saved
with every rollout's Megatron checkpoint, and the job that continues from
that rollout continues the copy (``MovingCopy.save``).

The pass is Slime's own ``forward_only`` over the teacher sequences the
samples class built (the teacher's prompt ids followed by the student's response
ids verbatim), packed under the token budget. Its callback keeps, per sample,
what the loss needs at every response position:

- the exact representation (``top_k == 0``): the teacher's log-probs over
  this rank's vocab shard, ``[R, V_local]`` rows normalized over the full
  vocabulary, in float16 on the host until the loss moves a micro-batch's
  rows back to the device;
- the top-K representation: ids selected by the teacher or current student,
  and the teacher's log-probs at them, ``[R, K]``, plus its log-prob at the
  sampled token, ``[R]``.

Indexing mirrors ``get_log_probs_and_entropy``'s cp1 branch: the packed
stream concatenates samples by ``total_length``, and the logits row
predicting response token ``j`` sits at
``offset + total_length - response_length - 1 + j``. Logits are divided by
``rollout_temperature`` as the loss divides the student's. Megatron and
Slime are imported where the pass runs, so the weights' lifecycle is
testable with CPU torch alone.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithmSettings, settings_from_args
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, global_log_sum_exp, native_topk_ids

logger = logging.getLogger(__name__)

#: The actor's backup tags: Slime's own copy of the training weights, and the teacher's.
ACTOR_TAG = "actor"
TEACHER_TAG = "distill_teacher"


def mix_teacher_weights(
    teacher: Mapping[str, torch.Tensor], actor: Mapping[str, torch.Tensor], update_rate: float
) -> None:
    """Move the teacher's floating-point tensors toward the actor's: ``teacher = (1 - rate) * teacher + rate * actor``.

    The SDFT reference's ``ref_model_mixup_alpha`` update, applied in place.
    The teacher tensors are the higher-precision accumulator (the actor's may
    be bfloat16); integer buffers are left as they are.
    """
    if not 0 <= update_rate <= 1:
        raise ValueError(f"the teacher update rate must be in [0, 1], got {update_rate}")
    for name, target in teacher.items():
        if not target.is_floating_point():
            continue
        target.mul_(1.0 - update_rate).add_(actor[name].to(dtype=target.dtype), alpha=update_rate)


class TeacherWeights(ABC):
    """Which weights score the teacher sequences, and how they get into the model for the pass."""

    @abstractmethod
    def switch_in(self, actor: Any) -> None:
        """Put the teacher's weights into the model, keeping the actor's for :meth:`switch_out`."""

    @abstractmethod
    def switch_out(self, actor: Any) -> None:
        """Put the actor's weights back."""

    def save(self, actor: Any, path: Path) -> None:
        """Write to ``path`` the state that the teacher of a job continuing from this rollout starts from.

        A teacher whose weights a later job finds again on its own (the current weights, another model's
        checkpoint) writes nothing.
        """
        return


class CurrentWeights(TeacherWeights):
    """The student's current weights: the pass runs on the model as it is."""

    def switch_in(self, actor: Any) -> None:
        return None

    def switch_out(self, actor: Any) -> None:
        return None


class MovingCopy(TeacherWeights):
    """A copy of the weights that moves toward the policy by ``update_rate`` before every pass.

    Values: ``update_rate`` is in [0, 1); a rate of 0 keeps the seed as it is. ``across_jobs`` is a bool: whether
    the copy continues from the copy that the loaded checkpoint holds, and whether :meth:`save` writes the copy.
    ``loaded_teacher_file`` is the file of the copy in the checkpoint that the worker loaded, or None when the worker
    loaded no checkpoint. The copy reads the file only with ``across_jobs``. The constructor checks the three
    domains. The copy lives in the backups under ``TEACHER_TAG`` with a float32 accumulator beside it, so the small
    updates the reference applies do not vanish in bfloat16 rounding.
    Purpose: the SDFT and SDPO references' regularized teacher, ``teacher = (1 - rate) * teacher + rate * policy``
    once per optimizer step. :func:`teacher_weights` makes it from the settings. :func:`compute_teacher_rows` reads
    it through :meth:`switch_in` and :meth:`switch_out` for each teacher pass, and :func:`save_process_teacher`
    writes it with each checkpoint. The update before the pass of step ``t`` uses the weights that step ``t`` starts
    with, which are the weights after step ``t - 1``: the references' update after each optimizer step.

    Before its first pass in a worker the copy is seeded (:meth:`seed`) from the actor's weights, the weights that
    the job starts with. Each job runs new workers, so without ``across_jobs`` the copy moves only between the steps
    of one job. With ``across_jobs`` the seed is the copy in ``loaded_teacher_file``, which the job that saved the
    loaded checkpoint wrote with :meth:`save`. So the copy moves once per optimizer step from the first job's weights
    through every job. A checkpoint saved without a copy starts one from its own weights.
    """

    def __init__(
        self, update_rate: float, *, across_jobs: bool = False, loaded_teacher_file: Path | None = None
    ) -> None:
        if not 0 <= update_rate < 1:
            raise ValueError(f"a moving copy needs an update rate in [0, 1), got {update_rate}")
        if not isinstance(across_jobs, bool):
            raise ValueError(f"a moving copy's across_jobs must be a bool, got {across_jobs!r}")
        if loaded_teacher_file is not None and not isinstance(loaded_teacher_file, Path):
            raise ValueError(
                f"a moving copy's loaded_teacher_file must be a Path or None, got {loaded_teacher_file!r}"
            )
        self._update_rate = update_rate
        self.across_jobs = across_jobs
        self.loaded_teacher_file = loaded_teacher_file
        self._accumulator: dict[str, torch.Tensor] = {}

    def seed(self, actor: Any) -> None:
        """Back the teacher up under ``TEACHER_TAG``: with ``across_jobs`` the copy in ``loaded_teacher_file`` when
        that file exists, else the actor's weights. A missing file with ``across_jobs`` logs a warning.

        Raises ``ValueError`` when the saved copy names other tensors than the actor's model holds.
        """
        backuper = actor.weights_backuper
        backuper.backup(TEACHER_TAG)
        teacher_backup = backuper.get(TEACHER_TAG)
        saved_file = self.loaded_teacher_file if self.across_jobs else None
        if saved_file is not None and saved_file.is_file():
            seed_tensors = torch.load(saved_file, map_location="cpu", weights_only=True)
            if set(seed_tensors) != set(teacher_backup):
                raise ValueError(
                    f"the moving teacher in {saved_file} has other tensors than the model: "
                    f"{sorted(set(seed_tensors) ^ set(teacher_backup))[:5]}"
                )
            for name, tensor in teacher_backup.items():
                tensor.copy_(seed_tensors[name])
        else:
            if saved_file is not None:
                logger.warning(
                    "the loaded checkpoint holds no moving teacher at %s: the teacher starts from the loaded weights",
                    saved_file,
                )
            seed_tensors = teacher_backup
        if self._update_rate > 0.0:
            for name, tensor in seed_tensors.items():
                self._accumulator[name] = tensor.float() if tensor.is_floating_point() else tensor.clone()

    def switch_in(self, actor: Any) -> None:
        backuper = actor.weights_backuper
        if TEACHER_TAG not in backuper.backup_tags:
            self.seed(actor)
        backuper.backup(ACTOR_TAG)
        if self._update_rate > 0.0:
            mix_teacher_weights(self._accumulator, backuper.get(ACTOR_TAG), self._update_rate)
            teacher_backup = backuper.get(TEACHER_TAG)
            for name, accumulated in self._accumulator.items():
                teacher_backup[name].copy_(accumulated)
        actor._switch_model(TEACHER_TAG)

    def switch_out(self, actor: Any) -> None:
        actor._switch_model(ACTOR_TAG)

    def save(self, actor: Any, path: Path) -> None:
        """With ``across_jobs``, write the copy to ``path``: the float32 accumulator, or at a rate of 0 the seed.
        Without it, write nothing: the next job starts its own copy.

        A worker saves a rollout after it trained it, so the copy is seeded: the step's pass ran before the
        training. The file is complete or absent: it is written under another name and then renamed.
        """
        if not self.across_jobs:
            return
        state = self._accumulator if self._update_rate > 0.0 else actor.weights_backuper.get(TEACHER_TAG)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial_file = path.with_name(f"{path.name}.partial")
        torch.save(dict(state), partial_file)
        partial_file.replace(path)


class SeparateCheckpoint(TeacherWeights):
    """Another model's weights, loaded once from its checkpoint beside the actor's.

    The checkpoint (Megatron, or a Hugging Face directory the training component loads)
    must fit the actor's model and parallel layout: the pass runs it through
    the actor's own modules. Slime's tagged loader puts it into the model and
    backs it up under ``TEACHER_TAG``; the actor's backup taken just before
    restores the trained weights.
    """

    def __init__(self, checkpoint: str) -> None:
        if not checkpoint.strip():
            raise ValueError("a separate teacher needs its checkpoint path")
        self._checkpoint = checkpoint

    def switch_in(self, actor: Any) -> None:
        backuper = actor.weights_backuper
        backuper.backup(ACTOR_TAG)
        if TEACHER_TAG not in backuper.backup_tags:
            actor.load_other_checkpoint(TEACHER_TAG, self._checkpoint)
        else:
            actor._switch_model(TEACHER_TAG)

    def switch_out(self, actor: Any) -> None:
        actor._switch_model(ACTOR_TAG)


def teacher_weights(settings: DistillAlgorithmSettings, loaded_teacher_file: Path | None = None) -> TeacherWeights:
    """The weights the settings' teacher runs on. A moving copy gets ``loaded_teacher_file`` (:class:`MovingCopy`)."""
    if settings.teacher == "separate":
        return SeparateCheckpoint(settings.teacher_checkpoint)
    if settings.teacher_update_rate >= 1.0:
        return CurrentWeights()
    return MovingCopy(
        settings.teacher_update_rate, across_jobs=settings.teacher_across_jobs, loaded_teacher_file=loaded_teacher_file
    )


#: Log-probs are stored in float16; the floor keeps every stored value inside
#: its range while ``exp`` of it is still exactly zero in float32.
TEACHER_LOG_PROB_FLOOR = -1.0e4
#: The teacher of this process: ``process_teacher_weights`` builds it at its first call.
_TEACHER: TeacherWeights | None = None
#: The file of the moving teacher in the Megatron checkpoint that this process loaded, or None when it loaded none.
#: ``continue_process_teacher`` sets it, and ``process_teacher_weights`` gives it to the teacher that it builds.
process_loaded_teacher_file: Path | None = None


def continue_process_teacher(loaded_teacher_file: Path) -> None:
    """Make the moving copy of this worker process continue from ``loaded_teacher_file`` (:class:`MovingCopy`).

    The actor calls it when it loads a Megatron checkpoint, before its first teacher pass. ``loaded_teacher_file``
    is the file of the copy in that checkpoint, which :func:`save_process_teacher` wrote.
    """
    global process_loaded_teacher_file
    process_loaded_teacher_file = loaded_teacher_file


def process_teacher_weights(settings: DistillAlgorithmSettings) -> TeacherWeights:
    """The teacher's weights of this worker process.

    The first call builds them from ``settings`` and ``process_loaded_teacher_file`` (:func:`teacher_weights`).
    Each later call returns the same object, so a copy that moves toward the policy keeps its state from one step
    to the next.
    """
    global _TEACHER
    if _TEACHER is None:
        _TEACHER = teacher_weights(settings, process_loaded_teacher_file)
    return _TEACHER


def process_teacher_saves() -> bool:
    """Whether the teacher of this worker process writes a copy with each checkpoint (:meth:`MovingCopy.save`).

    True only for a moving copy that continues across jobs. The actor's checkpoint save reads it, so that a process
    without such a teacher computes no file name.
    """
    return isinstance(_TEACHER, MovingCopy) and _TEACHER.across_jobs


def save_process_teacher(actor: Any, path: Path) -> None:
    """Save the teacher of this worker process to ``path`` (:meth:`TeacherWeights.save`).

    The actor's checkpoint save calls it. A process whose steps ran no teacher pass has no teacher and writes
    nothing.
    """
    if _TEACHER is not None:
        _TEACHER.save(actor, path)


def pack_forward_schedule(lengths: list[int], budget: int) -> list[list[int]]:
    """Greedy contiguous packing of sample indices under a token budget.

    Mirrors dynamic batching's invariant (per-microbatch token sum stays
    under ``max_tokens_per_gpu``); order is preserved and ``forward_only``
    unpermutes by these indices afterwards. A single sample over budget gets
    its own microbatch; the caller guards the model's sequence capacity.
    """
    schedule: list[list[int]] = []
    current: list[int] = []
    used = 0
    for index, length in enumerate(lengths):
        if current and used + length > budget:
            schedule.append(current)
            current, used = [], 0
        current.append(index)
        used += length
    if current:
        schedule.append(current)
    return schedule


def _response_rows(logits: torch.Tensor, args: Any, total_lengths: list[int], response_lengths: list[int]) -> Any:
    """Per sample, the tempered logit rows predicting its response tokens."""
    from megatron.core import mpu

    if mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("the distill teacher pass supports context parallel = 1 only")
    if logits.size(0) != 1:
        raise ValueError(f"teacher logits must have batch size 1, got {logits.shape}")
    tempered = logits.squeeze(0).float()
    temperature = float(args.rollout_temperature)
    if temperature != 1.0:
        tempered = tempered / temperature
    offset = 0
    for total_length, response_length in zip(total_lengths, response_lengths, strict=True):
        yield tempered[offset + total_length - response_length - 1 : offset + total_length - 1]
        offset += total_length


def gather_teacher_log_probs(
    logits: torch.Tensor,
    *,
    args: Any,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """``forward_only`` callback of the exact representation: per sample, the teacher's rows of this vocab shard.

    Rows are normalized over the full vocabulary in chunks of
    ``log_probs_chunk_size``. Returns Megatron's legacy 2-tuple ``(loss,
    reduced)`` the way the runtime's own log-prob callback does: an empty
    loss tensor, and the collected rows as the reduced dict.
    """
    from megatron.core import mpu

    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    chunk_size = int(args.log_probs_chunk_size)
    rows_per_sample: list[torch.Tensor] = []
    with torch.no_grad():
        for rows in _response_rows(logits, args, total_lengths, response_lengths):
            stored: list[torch.Tensor] = []
            step = rows.size(0) if chunk_size <= 0 else chunk_size
            for start in range(0, rows.size(0), step):
                chunk = rows[start : start + step]
                log_probs = chunk - global_log_sum_exp(chunk, tp_group, tp_world)[:, None]
                stored.append(log_probs.clamp_min(TEACHER_LOG_PROB_FLOOR).to(torch.float16).cpu())
            rows_per_sample.append(torch.cat(stored, dim=0))
    return torch.empty((0,), device=logits.device), {"distill_teacher_log_probs": rows_per_sample}


def gather_teacher_topk(
    logits: torch.Tensor,
    *,
    args: Any,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    topk_indices: list[torch.Tensor] | None = None,
    top_k: int | None = None,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """Score teacher-selected or supplied top-K ids and the sampled response token; ``top_k`` is K, or
    ``--distill-top-k`` when None."""
    from megatron.core import mpu

    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    top_k = int(args.distill_top_k) if top_k is None else top_k
    topk_ids: list[torch.Tensor] = []
    topk_log_probs: list[torch.Tensor] = []
    sampled_log_probs: list[torch.Tensor] = []
    with torch.no_grad():
        for index, (rows, tokens, response_length) in enumerate(
            zip(
                _response_rows(logits, args, total_lengths, response_lengths),
                unconcat_tokens,
                response_lengths,
                strict=True,
            )
        ):
            if topk_indices is None:
                ids = native_topk_ids(rows, top_k, tp_group, tp_world, tp_rank)
            else:
                ids = topk_indices[index].to(device=rows.device, dtype=torch.long)
                if ids.shape != (response_length, top_k):
                    raise ValueError("selected top-K ids must match the sample's response length and K")
            sampled = tokens[-response_length:].to(device=rows.device, dtype=torch.long)
            at_ids = gather_log_probs_at_ids(
                rows, torch.cat([ids, sampled[:, None]], dim=-1), tp_group, tp_world, tp_rank
            )
            topk_ids.append(ids.cpu())
            topk_log_probs.append(at_ids[:, :-1].cpu())
            sampled_log_probs.append(at_ids[:, -1].cpu())
    return torch.empty((0,), device=logits.device), {
        "distill_teacher_topk_ids": topk_ids,
        "distill_teacher_topk_log_probs": topk_log_probs,
        "distill_teacher_sampled_log_probs": sampled_log_probs,
    }


class TeacherTopKAtSelectedIds:
    """``forward_only`` callback that scores the teacher at ids selected before the pass, microbatch by microbatch.

    ``forward_only`` hands the callback the microbatches in the order of the
    packing schedule and unpermutes its outputs by that same schedule, so the
    cursor here names the samples of the microbatch being scored and their
    pre-selected ids go to :func:`gather_teacher_topk`.
    """

    def __init__(self, schedule: list[list[int]], topk_ids: list[torch.Tensor]) -> None:
        self._schedule = schedule
        self._topk_ids = topk_ids
        self._next_microbatch = 0

    def __call__(
        self,
        logits: torch.Tensor,
        *,
        args: Any,
        unconcat_tokens: list[torch.Tensor],
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool = False,
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        if self._next_microbatch >= len(self._schedule):
            raise RuntimeError("the teacher pass scored more microbatches than its packing schedule holds")
        sample_indices = self._schedule[self._next_microbatch]
        self._next_microbatch += 1
        if len(sample_indices) != len(unconcat_tokens):
            raise ValueError(
                f"teacher microbatch {self._next_microbatch - 1} carries {len(unconcat_tokens)} samples, "
                f"the packing schedule {len(sample_indices)}"
            )
        return gather_teacher_topk(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=with_entropy,
            topk_indices=[self._topk_ids[index] for index in sample_indices],
        )


def student_topk_ids(actor: Any, rollout_data: dict[str, Any], budget: int) -> list[torch.Tensor]:
    """The current student's top-K ids at every response position of every sample, ``[R, K]`` each, with K
    ``--distill-top-k`` (``student_topk``)."""
    return student_topk(actor, rollout_data, budget)[0]


def student_topk(
    actor: Any, rollout_data: dict[str, Any], budget: int, top_k: int | None = None
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The current student's top-K ids at every response position of every sample, ``[R, K]`` each, and their
    log-probabilities; K is ``top_k``, or ``--distill-top-k`` when None.

    One forward-only pass over the students' own sequences on the weights the
    step starts from, packed under ``budget`` tokens per microbatch. Empty on
    a pipeline stage that is not the last: the callback never runs there.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.model import forward_only

    device = torch.cuda.current_device()
    vpp = mpu.get_virtual_pipeline_model_parallel_world_size() or 1
    student_tokens: list[torch.Tensor] = rollout_data["tokens"]
    lengths = [int(tokens.numel()) for tokens in student_tokens]
    schedule = pack_forward_schedule(lengths, budget)
    view = {
        "tokens": [tokens.to(device=device, dtype=torch.long) for tokens in student_tokens],
        "loss_masks": rollout_data["loss_masks"],
        "total_lengths": lengths,
        "response_lengths": [int(value) for value in rollout_data["response_lengths"]],
        "micro_batch_indices": schedule,
    }
    result = forward_only(
        gather_teacher_topk if top_k is None else partial(gather_teacher_topk, top_k=top_k),
        actor.args,
        actor.model,
        [DataIterator(view, schedule) for _ in range(vpp)],
        [len(schedule)],
    )
    if not result:
        return [], []
    return list(result["distill_teacher_topk_ids"]), list(result["distill_teacher_topk_log_probs"])


def compute_teacher_rows(
    actor: Any,
    rollout_data: dict[str, Any],
    teacher: TeacherWeights,
    settings: DistillAlgorithmSettings | None = None,
) -> None:
    """Score every sample's teacher sequence with ``teacher`` and fill the batch's ``distill_teacher_*`` keys.

    One forward-only pass runs over the teacher sequences (``rollout_data["teacher_tokens"]``) and keeps the
    teacher's distribution at each response position: its whole rows when ``settings.exact``, else its values at
    K ids. ``teacher`` is the weights of the pass, normally :func:`process_teacher_weights`. They are switched in
    for the pass and the actor's switched back afterwards; a copy that moves toward the
    policy moves before the pass. When the settings select the top-K ids
    with the student, :func:`student_topk_ids` runs first, on the actor's
    weights, and the teacher pass scores those ids. ``settings`` None reads the settings from ``actor.args``.
    """
    from megatron.core import mpu
    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.model import forward_only

    if not rollout_data.get("teacher_tokens"):
        raise ValueError("every distill sample must carry teacher_tokens")
    args = actor.args
    if settings is None:
        settings = settings_from_args(args)
    teacher_tokens: list[torch.Tensor] = rollout_data["teacher_tokens"]
    response_lengths = [int(value) for value in rollout_data["response_lengths"]]
    capacity = int(args.seq_length)
    lengths = [int(tokens.numel()) for tokens in teacher_tokens]
    for index, (length, response_length) in enumerate(zip(lengths, response_lengths, strict=True)):
        if length <= response_length:
            raise ValueError(f"distill sample {index} teacher sequence carries no prompt before its response")
        if length > capacity:
            raise ValueError(
                f"distill sample {index} teacher sequence is {length} tokens, over the trainer's --seq-length "
                f"{capacity}; set the recipe's max_teacher_tokens so the component leaves such samples out"
            )
    budget = int(args.max_tokens_per_gpu or capacity)
    device = torch.cuda.current_device()
    vpp = mpu.get_virtual_pipeline_model_parallel_world_size() or 1

    pass_tokens = [tokens.to(device=device, dtype=torch.long) for tokens in teacher_tokens]
    schedule = pack_forward_schedule(lengths, budget)
    view = {
        "tokens": pass_tokens,
        "loss_masks": rollout_data["loss_masks"],
        "total_lengths": lengths,
        "response_lengths": response_lengths,
        "micro_batch_indices": schedule,
    }
    callback: Any = gather_teacher_log_probs if settings.exact else gather_teacher_topk
    if not settings.exact and settings.top_k_source == "student":
        selected = student_topk_ids(actor, rollout_data, budget)
        if selected:
            callback = TeacherTopKAtSelectedIds(schedule, selected)
    teacher.switch_in(actor)
    try:
        result = forward_only(
            callback,
            args,
            actor.model,
            [DataIterator(view, schedule) for _ in range(vpp)],
            [len(schedule)],
        )
    finally:
        teacher.switch_out(actor)
    if not result:
        return  # not the last pipeline stage; the loss does not run here
    rollout_data.update(result)


__all__ = [
    "ACTOR_TAG",
    "TEACHER_LOG_PROB_FLOOR",
    "TEACHER_TAG",
    "CurrentWeights",
    "MovingCopy",
    "SeparateCheckpoint",
    "TeacherTopKAtSelectedIds",
    "TeacherWeights",
    "compute_teacher_rows",
    "continue_process_teacher",
    "gather_teacher_log_probs",
    "gather_teacher_topk",
    "mix_teacher_weights",
    "pack_forward_schedule",
    "process_teacher_saves",
    "process_teacher_weights",
    "save_process_teacher",
    "student_topk_ids",
    "teacher_weights",
]

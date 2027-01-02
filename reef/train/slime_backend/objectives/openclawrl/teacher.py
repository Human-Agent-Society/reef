"""GPU workers: OpenClaw-RL's Megatron teacher, exact per-candidate log-probs at the ids that the loss compares.

Upstream's topk-select loss REQUIRES a Megatron PRM teacher — its launcher
forces ``OPENCLAW_COMBINE_OPD_TEACHER_SOURCE=megatron`` with the comment that
the inference-side teacher path "does not produce per-cand top-K". The teacher
is the FROZEN BASE model: the same weights the actor starts from, backed up at
init under the ``openclaw_teacher`` tag and swapped in for forward-only passes.

Each sample holds candidate token sequences (``teacher_tokens_cand``:
hint-enhanced prompt ids + the native response ids, upstream's
``teacher_tokens_candidates``), never numbers. This module runs upstream's
K-loop — one forward-only pass per candidate slot, cyclically reusing a
sample's candidates up to ``K_max`` (``hint_opd_select`` semantics) — and
fills the three batch keys the loss kernel consumes:

* ``prm_teacher_topk_indices_cand``    [K_i, R, K]  the ids that the teacher is scored at: under
  ``--openclawrl-subset-mode`` ``student`` the student's top-K S^q, the same for each candidate; under ``overlap``
  and ``teacher`` the candidate's own top-K S^p
* ``prm_teacher_topk_log_probs_cand``  [K_i, R, K]  teacher log-probs at these ids
* ``prm_teacher_native_topk_indices_cand`` [K_i, R, K] the teacher's own
  top-K ids (the overlap-selection signal for ``sequence_optimal``)

Exactness replaces the retired SGLang-prefill approximation: the gather is a
TP-aware full-vocab log-softmax at the requested ids — no top-N window, no
synthetic floor — computed from logits divided by ``rollout_temperature``,
the same scale ``get_log_probs_and_entropy`` puts ``ell_cur``/``ell_old`` on.
The packing schedule and the sharded gathers are the Slime backend's
distillation base (``reef.train.slime_backend.objectives.distill``), shared with the
distillation algorithms.

The forward itself is slime's own ``forward_only`` (the compute_log_prob
path, byte-identical model execution). S^q rows reach the callback in schedule
order through ``TeacherRowsAtSelectedIds`` (matching ``forward_only``'s
microbatch sequence), so replacing ``unconcat_tokens`` with response-only
slices never breaks the lookup.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import mpu
from slime.backends.megatron_utils.data import DataIterator
from slime.backends.megatron_utils.model import forward_only

from reef.train.slime_backend.objectives.distill.teacher import pack_forward_schedule
from reef.train.slime_backend.vocab_parallel import gather_log_probs_at_ids, native_topk_ids

logger = logging.getLogger(__name__)


def gather_teacher_rows(
    logits: torch.Tensor,
    *,
    args: Any,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    with_entropy: bool = False,
    sq_indices: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """``forward_only`` callback: per sample, the teacher's own top-K ids, and its log-probs at the ids to compare.

    With ``args.openclawrl_subset_mode`` ``student`` these are ``sq_indices``, else the teacher's own top-K.

    Indexing mirrors ``get_log_probs_and_entropy``'s cp1 branch exactly: the
    packed stream concatenates samples by ``total_length``, and the logits
    row predicting response token ``j`` sits at
    ``offset + total_length - response_length - 1 + j``.

    Returns Megatron's legacy 2-tuple ``(loss, reduced)`` the way the
    runtime's own log-prob callback does: an empty loss tensor, and the
    collected rows as the reduced dict. A bare dict would be tuple-unpacked
    into its KEY STRINGS by ``forward_step_calc_loss``.
    """
    if mpu.get_context_parallel_world_size() > 1:
        raise NotImplementedError("the OpenClaw-RL Megatron teacher supports context parallel = 1 only")
    if logits.size(0) != 1:
        raise ValueError(f"teacher logits must have batch size 1, got {logits.shape}")
    if len(sq_indices) != len(unconcat_tokens):
        raise ValueError(
            f"teacher S^q count ({len(sq_indices)}) does not match microbatch samples ({len(unconcat_tokens)})"
        )
    tp_group = mpu.get_tensor_model_parallel_group()
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0

    is_scored_at_student_ids = args.openclawrl_subset_mode == "student"
    teacher_log_probs: list[torch.Tensor] = []
    teacher_topk_token_ids: list[torch.Tensor] = []
    with torch.no_grad():
        scaled_local_logits = logits.squeeze(0).float()
        temperature = float(getattr(args, "rollout_temperature", 1.0) or 1.0)
        scaled_local_logits = scaled_local_logits / temperature if temperature != 1.0 else scaled_local_logits
        row_chunks: list[torch.Tensor] = []
        sq_chunks: list[torch.Tensor] = []
        lengths: list[int] = []
        offset = 0
        for _tokens, total_length, response_length, sq_tensor in zip(
            unconcat_tokens, total_lengths, response_lengths, sq_indices, strict=True
        ):
            rows = scaled_local_logits[offset + total_length - response_length - 1 : offset + total_length - 1]
            sq = sq_tensor.to(device=rows.device, dtype=torch.long)
            row_chunks.append(rows)
            sq_chunks.append(sq)
            lengths.append(response_length)
            offset += total_length
        widths = {sq.size(-1) for sq in sq_chunks}
        if row_chunks and len(widths) == 1 and sum(lengths) > 0:
            all_rows = torch.cat(row_chunks, dim=0)
            all_sq = torch.cat(sq_chunks, dim=0)
            all_native = native_topk_ids(all_rows, all_sq.size(-1), tp_group, tp_world, tp_rank)
            scored_ids = all_sq if is_scored_at_student_ids else all_native
            all_lp = gather_log_probs_at_ids(all_rows, scored_ids, tp_group, tp_world, tp_rank).cpu()
            teacher_log_probs = list(all_lp.split(lengths, dim=0))
            teacher_topk_token_ids = list(all_native.cpu().split(lengths, dim=0))
        else:
            for rows, sq in zip(row_chunks, sq_chunks, strict=True):
                native = native_topk_ids(rows, sq.size(-1), tp_group, tp_world, tp_rank)
                scored_ids = sq if is_scored_at_student_ids else native
                teacher_log_probs.append(gather_log_probs_at_ids(rows, scored_ids, tp_group, tp_world, tp_rank).cpu())
                teacher_topk_token_ids.append(native.cpu())
    return torch.empty((0,), device=logits.device), {
        "teacher_log_probs": teacher_log_probs,
        "native_topk": teacher_topk_token_ids,
    }


class TeacherRowsAtSelectedIds:
    """``forward_only`` callback supplying per-sample S^q tensors in packing-schedule order.

    ``forward_only`` invokes the callback once per microbatch in the exact order of ``schedule``, so reading S^q
    by schedule position stays independent of ``unconcat_tokens`` tensor identity (for example when response-only
    logits replace them with sliced views).
    """

    def __init__(self, schedule: list[list[int]], sq_by_sample: list[torch.Tensor]) -> None:
        self.schedule = schedule
        self.sq_by_sample = sq_by_sample
        self.next_microbatch = 0

    def __call__(
        self,
        logits: torch.Tensor,
        *,
        args: object,
        unconcat_tokens: list[torch.Tensor],
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool = False,
    ) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
        if self.next_microbatch >= len(self.schedule):
            raise RuntimeError("the OpenClaw-RL teacher pass scored more microbatches than its packing schedule holds")
        sample_indices = self.schedule[self.next_microbatch]
        self.next_microbatch += 1
        if len(sample_indices) != len(unconcat_tokens):
            raise ValueError(
                f"teacher microbatch {self.next_microbatch - 1} carries {len(unconcat_tokens)} samples, "
                f"the packing schedule {len(sample_indices)}"
            )
        return gather_teacher_rows(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=with_entropy,
            sq_indices=[self.sq_by_sample[index] for index in sample_indices],
        )


def compute_openclaw_teacher_cands(actor: Any, rollout_data: dict[str, Any]) -> None:
    """Fill the three ``prm_teacher_*_cand`` keys from the frozen teacher.

    Flattens all unique ``(sample, candidate)`` sequences into one ``forward_only``
    pass against the ``openclaw_teacher`` weights backed up at init (avoiding
    cyclic duplicate forwards across ragged candidate counts), then restores
    the actor's own weights.
    """
    # Consumed here, and REMOVED here: the candidate sequences are ragged
    # per-sample lists, and slime's log_rollout_data averages every non-tensor
    # list elementwise — ragged input dies there with int + list. Nothing
    # downstream reads them once the teacher tensors exist.
    cands_per_sample: list[list[list[int]]] = rollout_data.pop("teacher_tokens_cand")
    native_tokens: list[torch.Tensor] = rollout_data["tokens"]
    response_lengths: list[int] = [int(v) for v in rollout_data["response_lengths"]]
    # None on a pipeline stage that is not the last one: it takes part in the pass, but scores no rows.
    sq_rows: list[torch.Tensor] | None = rollout_data.get("topk_indices")
    if not cands_per_sample or any(not cands for cands in cands_per_sample):
        raise ValueError("every openclawrl sample must carry at least one teacher candidate")

    args = actor.args
    budget = int(getattr(args, "max_tokens_per_gpu", 0) or args.seq_length)
    capacity = int(args.seq_length)
    device = torch.cuda.current_device()
    vpp = mpu.get_virtual_pipeline_model_parallel_world_size() or 1

    # A candidate the model cannot seat falls back to the un-enhanced native
    # sequence (upstream's degenerate K_i=1 anchor), never truncates.
    sanitized: list[list[list[int]]] = []
    for index, cands in enumerate(cands_per_sample):
        native = native_tokens[index].tolist()
        keep: list[list[int]] = []
        for cand in cands:
            if len(cand) > response_lengths[index] and len(cand) <= capacity:
                keep.append([int(v) for v in cand])
            else:
                logger.warning(
                    "teacher candidate for sample %d does not fit (%d tokens, capacity %d); using the anchor",
                    index,
                    len(cand),
                    capacity,
                )
        sanitized.append(keep or [native])

    flat_tokens: list[torch.Tensor] = []
    flat_lengths: list[int] = []
    flat_response_lengths: list[int] = []
    flat_loss_masks: list[torch.Tensor] = []
    flat_owners: list[int] = []
    loss_masks = rollout_data["loss_masks"]
    for index, cands in enumerate(sanitized):
        for cand in cands:
            tensor = torch.as_tensor(cand, dtype=torch.long, device=device)
            flat_tokens.append(tensor)
            flat_lengths.append(int(tensor.size(0)))
            flat_response_lengths.append(response_lengths[index])
            flat_loss_masks.append(loss_masks[index])
            flat_owners.append(index)

    collected_lp: list[list[torch.Tensor]] = [[] for _ in sanitized]
    collected_native: list[list[torch.Tensor]] = [[] for _ in sanitized]

    actor.weights_backuper.backup("actor")
    actor._switch_model("openclaw_teacher")
    try:
        schedule = pack_forward_schedule(flat_lengths, budget)
        view = {
            "tokens": flat_tokens,
            "loss_masks": flat_loss_masks,
            "total_lengths": flat_lengths,
            "response_lengths": flat_response_lengths,
            "micro_batch_indices": schedule,
        }
        callback = TeacherRowsAtSelectedIds(
            schedule, [] if sq_rows is None else [sq_rows[owner] for owner in flat_owners]
        )
        result = forward_only(
            callback,
            args,
            actor.model,
            [DataIterator(view, schedule) for _ in range(vpp)],
            [len(schedule)],
        )
        if result:
            for owner, lp, native in zip(flat_owners, result["teacher_log_probs"], result["native_topk"], strict=True):
                collected_lp[owner].append(lp)
                collected_native[owner].append(native)
    finally:
        actor._switch_model("actor")

    if sq_rows is None:
        return  # not the last pipeline stage; the loss does not run here
    rollout_data["prm_teacher_topk_log_probs_cand"] = [torch.stack(rows).to(torch.float32) for rows in collected_lp]
    native_ids = [torch.stack(rows).to(torch.long) for rows in collected_native]
    rollout_data["prm_teacher_native_topk_indices_cand"] = native_ids
    rollout_data["prm_teacher_topk_indices_cand"] = (
        [
            sq.to(torch.long).cpu().unsqueeze(0).expand(len(rows), -1, -1).contiguous()
            for sq, rows in zip(sq_rows, collected_lp, strict=True)
        ]
        if args.openclawrl_subset_mode == "student"
        else native_ids
    )


__all__ = ["TeacherRowsAtSelectedIds", "compute_openclaw_teacher_cands", "gather_teacher_rows"]

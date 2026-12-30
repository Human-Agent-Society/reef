"""GPU workers: the student's log-probabilities at chosen vocabulary ids, when tensor parallelism splits the vocabulary.

With tensor parallelism each rank holds one shard of the vocabulary dimension of the logits. The distillation term
(``distillation.py``) needs the student's log-probability at K ids of the whole vocabulary:
``log pi(v) = logits[v] - log sum_u exp(logits[u])``. This module gives the two halves, each connected to autograd:
``gather_student_raw_logits_at_indices`` (the raw logits at the ids) and ``vocab_parallel_global_lse`` (the
log-sum-exp over the whole vocabulary). Both come from upstream's ``hint_opd_loss.py``, with the tensor arithmetic
unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from reef.train.slime_backend.vocab_parallel import gather_raw_logits_at_ids


def gather_student_raw_logits_at_indices(
    logits_chunk: torch.Tensor,
    indices: torch.Tensor,
    tp_group: Any,
) -> torch.Tensor:
    """Gather raw global logits at ``indices`` (autograd-connected)."""
    tp_world = dist.get_world_size(group=tp_group) if dist.is_initialized() else 1
    tp_rank = dist.get_rank(group=tp_group) if dist.is_initialized() else 0
    return gather_raw_logits_at_ids(logits_chunk, indices, tp_group, tp_world, tp_rank)


__all__ = ["gather_student_raw_logits_at_indices"]

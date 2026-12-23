"""Training, in the training service: OPSD's algorithm on Slime, and its settings.

The training service resolves ``OpsdAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's data. OPSD keeps the default: every job trains, and no sample has
an advantage, because the signal of a sample is its teacher's distribution, which the workers compute. For each
optimizer step, the class parses the job's ``algorithm_options``, the ``--opsd-*`` flags, into ``OpsdSettings``,
checks the backend's arguments, and shapes each sample into the row that the workers get: the student's tokens,
the teacher sequence beside them, and the sample's weight. The base class ``DistillAlgorithm`` holds that part,
which OPSD shares with SDFT, SDPO and OPD. This module imports no torch.

The algorithm makes no hint. A sample comes with the request that its teacher reads (``extra.reef.teacher``,
``TeacherRequest``), or without one, and the row carries that:

- a sample with a teacher request: the teacher sequence holds the hint. The platform's ``hint`` operator of
  sample processing writes such a request for a failed attempt;
- a sample without one: the teacher sequence is the student's own sequence. A solved attempt is such a sample,
  and so is a failed attempt that got no hint.

The workers give each sample its weight from its score (``worker.outcome_weights``).

The loss runs on the GPU workers, in the two functions of ``worker.py`` that the class names in ``before_train``
and ``loss``.
"""

from __future__ import annotations

import math
import os
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.protocol.samples import TrajectorySample
from reef.train.slime_backend.objectives.distill.algorithm import (
    DistillAlgorithm,
    DistillAlgorithmSettings,
    distill_sample_row,
)

#: The directory of the self-teacher's kept copies, one file for each rank (``worker.KeptCopy``), beside the directory
#: of the Megatron checkpoints (``--save``).
KEPT_COPY_DIRECTORY = "opsd-self-teacher"
#: In the name of a file that waits beside a kept copy, between the name of the kept copy and the rollout whose
#: optimizer steps were all skipped. ``OpsdAlgorithm.finish_rollout`` replaces the kept copy with it.
SKIPPED_ROLLOUT_MARK = ".skipped-"


@dataclass(frozen=True)
class OpsdSettings(DistillAlgorithmSettings):
    """OPSD's defaults, parsed from the ``--opsd-*`` flags.

    Values: the fields of ``DistillAlgorithmSettings``, with ``teacher`` always ``self``; ``anchor_checkpoint``, a
    path string that may be empty; ``success_reward_threshold``, a finite number; and ``anchor_weight``, a finite
    number, 0 or more. The constructor refuses other values.
    Purpose: ``OpsdAlgorithm`` parses a job's ``algorithm_options`` with it, and the workers read each value as
    ``args.distill_<name>``.

    The defaults are the ones of the terminal agent runs that the method comes from: the forward KL on the
    teacher's 64 highest ids with one bucket for the rest of the vocabulary, no importance weight, and a
    self-teacher that moves toward the policy by 0.01 after every step. ``anchor_checkpoint`` names the weights
    that score the solved attempts. Empty selects the first start of the scenario (the reference model that the
    arguments name, else the model of the scenario), which every job's workers can load:
    new workers start from the checkpoint of the job before, so their own weights are not the weights of the start.
    """

    teacher: str = "self"
    divergence: str = "forward"
    top_k: int = 64
    top_k_source: str = "teacher"
    top_k_distribution: str = "tail"
    teacher_update_rate: float = 0.01
    importance_sampling_cap: float = 0.0
    skip_response_tokens: int = 0
    #: The checkpoint of the weights that score the solved attempts; empty selects the first start of the scenario.
    anchor_checkpoint: str = ""
    #: An attempt at or above this score is solved.
    success_reward_threshold: float = 1.0
    #: The weight in the loss of a solved attempt, which distils the weights of the start. A failed attempt with a
    #: hint keeps the weight of its row, and a failed attempt without a hint has the weight 0.
    anchor_weight: float = 0.1

    def __post_init__(self) -> None:
        # The base class checks a separate teacher's checkpoint, so OPSD refuses the teacher first.
        if self.teacher != "self":
            raise ValueError("opsd teacher must be self: the model's own weights read the hint")
        super().__post_init__()
        if not isinstance(self.anchor_checkpoint, str):
            raise ValueError("opsd anchor_checkpoint must be a path string")
        threshold, weight = self.success_reward_threshold, self.anchor_weight
        if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not math.isfinite(threshold):
            raise ValueError("opsd success_reward_threshold must be a finite number")
        if isinstance(weight, bool) or not isinstance(weight, int | float) or not math.isfinite(weight) or weight < 0:
            raise ValueError("opsd anchor_weight must be a finite number, 0 or more")


class OpsdAlgorithm(DistillAlgorithm):
    """The ``opsd`` algorithm: a per-token divergence between the model and one of two teachers, which the outcome
    of the attempt selects.

    Values: the attributes of ``DistillAlgorithm``; ``name`` is ``opsd`` and the settings are ``OpsdSettings``.
    ``before_train`` and ``loss`` name the two functions of ``worker.py``. A job trains its data once: the
    self-teacher is a copy of the policy that moves after every step, so a second pass over the data would distil
    a teacher that the first pass already moved.
    Purpose: a job's ``objective`` parameter ``opsd`` selects it (``BUILTIN_ALGORITHMS``). Each worker imports the
    two functions when it starts.
    """

    name = "opsd"
    settings_type = OpsdSettings
    # The workers mark the anchor samples of a job before they train it, and the loss reads the marks for its
    # metrics.
    external_batch_keys = (*DistillAlgorithm.external_batch_keys, "opsd_anchor_samples")
    rollout_log_skip_keys = (*DistillAlgorithm.rollout_log_skip_keys, "opsd_anchor_samples")
    # GPU workers, before they train the job's samples: the self-teacher scores the failed attempts with the hint,
    # and the weights of the start score the solved attempts.
    before_train = "reef.train.slime_backend.objectives.opsd.worker:opsd_actor_pre_train"
    # GPU workers, at each optimizer step: the divergence between each sample's teacher and the student.
    loss = "reef.train.slime_backend.objectives.opsd.worker:opsd_loss"

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        """The row of ``sample``, as ``distill_sample_row`` shapes it. A sample without a teacher request has no
        teacher sequence: its teacher reads the student's own sequence, so the anchor scores it."""
        row = distill_sample_row(sample)
        if not row[5]:
            row[5] = list(row[1])
        return row

    def finish_rollout(self, args: Namespace, rollout_id: int) -> None:
        """Replace the self-teacher's kept copy of each rank with the file that waits for ``rollout_id``, if every
        optimizer step of the rollout was skipped (``worker.KeptCopy``)."""
        directory = Path(args.save).parent / KEPT_COPY_DIRECTORY
        for waiting in list(directory.glob(f"rank-*.pt{SKIPPED_ROLLOUT_MARK}{rollout_id}")):
            os.replace(waiting, waiting.with_suffix(""))


__all__ = ["OpsdAlgorithm", "OpsdSettings"]

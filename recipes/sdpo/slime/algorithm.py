"""Training, in the training service: SDPO's algorithm on Slime, and its settings.

The training service resolves ``SdpoAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's data, which is one complete sampling step (``jobs.py``). Every
job trains, and no sample has an advantage: the signal of a sample is its teacher's distribution, which the
workers compute. For each optimizer step, the class parses the options of ``recipe.objective``, the ``--sdpo-*``
flags, into ``SdpoSettings``, checks the backend's arguments, and shapes each sample into the row that the
workers get: the student's tokens, the teacher sequence, and the sample's weight. The base class
``DistillAlgorithm`` holds that part, which SDPO shares with SDFT and OPD. This module imports no torch. The loss
runs on the GPU workers, in the module that ``worker_module`` names (``worker.py``).
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.train.slime_backend.distill import DistillAlgorithm, DistillAlgorithmSettings
from reef.train.slime_backend.signals import TrainingSignal
from reef.train.types import JobData, trajectories


@dataclass(frozen=True)
class SdpoSettings(DistillAlgorithmSettings):
    """SDPO's defaults, parsed from the ``--sdpo-*`` flags.

    Section 3 of the reference (lasgroup/SDPO at ``7c457fc1b1f6``,
    ``sdpo.yaml`` and ``actor.yaml``): the model as its own teacher, a copy
    of the weights that moves toward the policy by 0.05 after every step, the
    generalized Jensen-Shannon divergence over the student's top 100 ids plus
    one bucket for the rest of the vocabulary, and detached per-token
    importance weights capped at 2.
    """

    teacher: str = "self"
    divergence: str = "jsd"
    top_k: int = 100
    top_k_source: str = "student"
    top_k_distribution: str = "tail"
    teacher_update_rate: float = 0.05
    importance_sampling_cap: float = 2.0
    importance_sampling_level: str = "token"


class SdpoAlgorithm(DistillAlgorithm):
    """The ``sdpo`` algorithm: a per-token divergence between the model and its self-teacher, on the student's
    top-K ids, with one optimizer step for each complete sampling step.

    Values: the attributes of ``DistillAlgorithm``; ``loss_family`` is ``sdpo``, the settings are
    ``SdpoSettings``, and a job trains its data once.
    Purpose: ``SDPORecipe.algorithm`` names it, and a job's ``objective`` parameter ``sdpo`` selects it. Each
    worker imports ``worker_module`` for the two hooks of a step: the self-teacher's pass before the step, and the
    loss of the step. A sample whose teacher read no demonstration and no feedback has the weight 0 in its row.
    """

    loss_family = "sdpo"
    # The teacher scores a step once, from the weights that the step starts with; a second pass over
    # the data would distil a teacher the first pass already moved away from.
    supports_multiple_epochs = False
    settings_type = SdpoSettings
    worker_module = "recipes.sdpo.slime.worker"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        # Every job trains, as in the default; SDPO only refuses a job without samples, which is no sampling step.
        if not trajectories(data):
            raise ValueError("SDPO requires a complete sampling step")
        return super().prepare_job(data, state)

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        super().validate_specific_args(args, source)
        # The reference token-means each one-sample microbatch and averages
        # the samples, inactive ones included; Slime's per-token reduction
        # would weight the samples by their lengths instead.
        if args.calculate_per_token_loss:
            raise RuntimeError(f"{source} requires the sequence-mean reduction: omit --calculate-per-token-loss")


__all__ = ["SdpoAlgorithm", "SdpoSettings"]

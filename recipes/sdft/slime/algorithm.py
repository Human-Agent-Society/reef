"""Training, the driver's part of each optimizer step: SDFT's settings and its algorithm on Slime.

The training service resolves ``SdftAlgorithm`` when it starts, and so does each GPU worker. In the training
service it parses the options of ``recipe.objective``, the ``--sdft-*`` flags, into ``SdftSettings``, checks the
backend's arguments, and shapes each sample into the row that the workers get: the student's tokens, with the
teacher sequence beside them. The base class ``DistillAlgorithm`` holds that part, which SDFT shares with SDPO
and OPD. This module imports no torch. The loss runs on the GPU workers, in the module that ``worker_module``
names (``worker.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.train.slime_backend.distill import DistillAlgorithm, DistillAlgorithmSettings


@dataclass(frozen=True)
class SdftSettings(DistillAlgorithmSettings):
    """SDFT's defaults, parsed from the ``--sdft-*`` flags.

    The reference trainer's (idanshen/Self-Distillation, ``distil_config.py``
    and ``main.py``): the model as its own teacher, the forward KL over the
    whole vocabulary, truncated importance sampling capped at 2, every
    response token trained, and the teacher a copy of the weights that moves
    toward the policy by ``ref_model_mixup_alpha`` = 0.01 after every step.
    """

    teacher: str = "self"
    divergence: str = "forward"
    top_k: int = 0
    teacher_update_rate: float = 0.01
    importance_sampling_cap: float = 2.0
    skip_response_tokens: int = 0


class SdftAlgorithm(DistillAlgorithm):
    """The ``sdft`` algorithm: a per-token divergence between the model and its self-teacher.

    Values: the attributes of ``DistillAlgorithm``; ``loss_family`` is ``sdft`` and the settings are
    ``SdftSettings``.
    Purpose: ``SDFTRecipe.algorithm`` names it. Each worker imports ``worker_module`` for the two hooks of a step:
    the self-teacher's pass before the step, and the loss of the step.
    """

    loss_family = "sdft"
    settings_type = SdftSettings
    worker_module = "recipes.sdft.slime.worker"


__all__ = ["SdftAlgorithm", "SdftSettings"]

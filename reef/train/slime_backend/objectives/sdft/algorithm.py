"""Training, in the training service: SDFT's algorithm on Slime, and its settings.

The training service resolves ``SdftAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's data. SDFT keeps the default: every job trains, and no sample has
an advantage, because the signal of a sample is its teacher's distribution, which the workers compute. For each
optimizer step, the class parses the job's ``algorithm_options``, the ``--sdft-*`` flags, into
``SdftSettings``, checks the backend's arguments, and shapes each sample into the row that the workers get: the
student's tokens, with the teacher sequence beside them. The base class ``DistillAlgorithm`` holds that part, which SDFT shares with SDPO
and OPD. This module imports no torch. The loss runs on the GPU workers, in the two functions of ``worker.py``
that the class names in ``before_train`` and ``loss``.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithm, DistillAlgorithmSettings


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

    Values: the attributes of ``DistillAlgorithm``; ``name`` is ``sdft`` and the settings are ``SdftSettings``.
    ``before_train`` and ``loss`` name the two functions of ``worker.py``. The workers keep the self-teacher from
    one job to the next. A job trains its data once: the teacher scores the samples of a training call before the
    call's first optimizer step, so a second pass over the data would distil old scores.
    Purpose: a job's ``objective`` parameter ``sdft`` selects it (``BUILTIN_ALGORITHMS``). Each worker imports the
    two functions when it starts.
    """

    name = "sdft"
    settings_type = SdftSettings
    # GPU workers, before they train the job's samples: the self-teacher scores the student's reply of each sample.
    before_train = "reef.train.slime_backend.objectives.sdft.worker:sdft_actor_pre_train"
    # GPU workers, at each optimizer step: the divergence between the self-teacher and the student.
    loss = "reef.train.slime_backend.objectives.sdft.worker:sdft_loss"


__all__ = ["SdftAlgorithm", "SdftSettings"]

"""Training, in the training service: OPSD's algorithm on Slime, and its settings.

The training service resolves ``OpsdAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's data. OPSD keeps the default: every job trains, and no sample has
an advantage, because the signal of a sample is its teacher's distribution, which the workers compute. For each
optimizer step, the class parses the job's ``algorithm_options``, the ``--opsd-*`` flags, into ``OpsdSettings``,
checks the backend's arguments, and shapes each sample into the row that the workers get: the student's tokens,
the teacher sequence beside them, and the sample's weight. The base class ``DistillAlgorithm`` holds that part,
which OPSD shares with SDFT, SDPO and OPD. This module imports no torch.

The samples class decides the target of each sample (``reef.samples.distill.HintSamples``), and the row carries
the decision:

- a failed attempt: the teacher sequence holds the hint, and the weight is 1;
- a solved attempt: the teacher sequence is the student's own sequence, and the weight is the anchor weight.

The loss runs on the GPU workers, in the two functions of ``worker.py`` that the class names in ``before_train``
and ``loss``.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.train.slime_backend.objectives.distill import DistillAlgorithm, DistillAlgorithmSettings


@dataclass(frozen=True)
class OpsdSettings(DistillAlgorithmSettings):
    """OPSD's defaults, parsed from the ``--opsd-*`` flags.

    Values: the fields of ``DistillAlgorithmSettings``, with ``teacher`` always ``self``, and ``anchor_checkpoint``,
    a path string that may be empty. The constructor refuses other values.
    Purpose: ``OpsdAlgorithm`` parses a job's ``algorithm_options`` with it, and the workers read each value as
    ``args.distill_<name>``.

    The defaults are the ones of the terminal agent runs that the method comes from: the forward KL on the
    teacher's 64 highest ids with one bucket for the rest of the vocabulary, no importance weight, and a
    self-teacher that moves toward the policy by 0.01 after every step. ``anchor_checkpoint`` names the weights
    that score the solved attempts. Empty keeps a copy of the weights that the worker starts with, which is the
    base model on a fresh start. A run that restarts from a trained checkpoint names the base model here, because
    a worker does not keep the copy across a restart.
    """

    teacher: str = "self"
    divergence: str = "forward"
    top_k: int = 64
    top_k_source: str = "teacher"
    top_k_distribution: str = "tail"
    teacher_update_rate: float = 0.01
    importance_sampling_cap: float = 0.0
    skip_response_tokens: int = 0
    #: The checkpoint of the weights that score the solved attempts; empty keeps the weights of the worker's start.
    anchor_checkpoint: str = ""

    def __post_init__(self) -> None:
        # The base class checks a separate teacher's checkpoint, so OPSD refuses the teacher first.
        if self.teacher != "self":
            raise ValueError("opsd teacher must be self: the model's own weights read the hint")
        super().__post_init__()
        if not isinstance(self.anchor_checkpoint, str):
            raise ValueError("opsd anchor_checkpoint must be a path string")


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


__all__ = ["OpsdAlgorithm", "OpsdSettings"]

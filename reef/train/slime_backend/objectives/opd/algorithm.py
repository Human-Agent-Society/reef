"""Training, in the training service: OPD's algorithm on Slime, and its settings.

The training service resolves ``OpdAlgorithm`` when it starts, and so does each GPU worker. Once for each job,
the service calls ``prepare_job`` with the job's data. Every job trains, and no sample has an advantage: the
signal of a sample is its teacher's log-probabilities. For each optimizer step, the class parses the options of
the job's ``algorithm_options``, the ``--opd-*`` flags, into ``OpdSettings``, checks the backend's arguments, and shapes
each sample into the row that the workers get: the student's tokens, with the teacher sequence beside them,
which in OPD is the same sequence. The base class ``DistillAlgorithm`` holds that part, which OPD shares with
SDFT and SDPO. This module imports no torch.

OPD's teacher is a separate, frozen model. A deployment gives it in one of two ways, and the way decides which
process scores the batch:

- a teacher engine, the deployment's ``teacher`` section: a served model with the student's tokenizer. Reef
  gives its address as ``--opd-teacher-url``. ``DistillAlgorithm.bind`` then makes a ``TeacherEngine`` client,
  and ``DistillAlgorithm.prepare_rollout`` sends each sample's token sequence to the engine before the step, in
  the training service. The engine returns the teacher's log-probability of each token of the reply.
- a teacher checkpoint, the ``teacher-checkpoint`` option: weights that fit the student's
  model and parallel layout. The GPU workers load them once and score the batch before each step
  (``worker.py``).

The loss runs on the GPU workers, in the two functions of ``worker.py`` that the class names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.protocol.training.job_data import JobData, trajectories
from reef.train.objectives import TrainingSignal
from reef.train.slime_backend.objectives.distill.algorithm import DistillAlgorithm, DistillAlgorithmSettings


@dataclass(frozen=True)
class OpdSettings(DistillAlgorithmSettings):
    """A frozen separate teacher and sampled-token reverse KL.

    A positive ``top_k`` selects the base's sampled-token reverse-KL
    estimator. Only the sampled-token log-probability enters that loss;
    keeping one top entry minimizes the unused top-K payload. The teacher
    still scores the token against the full vocabulary. ``importance_sampling_cap``
    0 drops the truncated importance-sampling ratio between the sampler and the
    trainer that the cookbook loss applies; with one update per on-policy batch
    the ratio is 1 up to numerics.
    """

    teacher: str = "separate"
    divergence: str = "reverse"
    top_k: int = 1
    teacher_update_rate: float = 0.0
    importance_sampling_cap: float = 0.0
    importance_sampling_level: str = "token"


class OpdAlgorithm(DistillAlgorithm):
    """The ``opd`` algorithm: the reverse KL between the student and a separate teacher, estimated at each token
    that the student sampled.

    Values: the attributes of ``DistillAlgorithm``; ``name`` is ``opd``, the settings are ``OpdSettings``,
    and a job trains its data once.
    Purpose: a job's ``objective`` parameter ``opd`` selects it (``BUILTIN_ALGORITHMS``). Each
    worker imports the two functions that the class names: the teacher's scores before the worker trains the
    job's samples (``before_train``), and the loss of each optimizer step (``loss``).
    """

    name = "opd"
    # The loss estimates KL(student || teacher) at the tokens that the student sampled, by default without an
    # importance weight. A second pass over the data would train tokens that the moved weights did not sample.
    supports_multiple_epochs = False
    settings_type = OpdSettings
    # GPU workers, before they train the job's samples: the teacher scores the tokens that the student sampled.
    before_train = "reef.train.slime_backend.objectives.opd.worker:opd_actor_pre_train"
    # GPU workers, at each optimizer step: the reverse KL at each sampled token.
    loss = "reef.train.slime_backend.objectives.opd.worker:opd_loss"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        # Every job trains, as in the default; OPD only refuses a job without samples.
        if not trajectories(data):
            raise ValueError("OPD requires student rollouts")
        return super().prepare_job(data, state)


__all__ = ["OpdAlgorithm", "OpdSettings"]

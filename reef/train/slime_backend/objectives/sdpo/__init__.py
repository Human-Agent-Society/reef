"""The ``sdpo`` algorithm on Slime: Self-Distillation Policy Optimization (arXiv:2601.20802), one module for each
process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``SdpoSettings`` and ``SdpoAlgorithm``, no torch.
  Every job trains.
- ``worker`` — the GPU workers: the self-teacher's pass before each step, and the loss of each step.

A job selects it with the ``objective`` parameter ``sdpo``.
"""

from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoAlgorithm, SdpoSettings

__all__ = ["SdpoAlgorithm", "SdpoSettings"]

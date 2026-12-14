"""The ``opd`` algorithm on Slime: on-policy distillation from a separate, frozen teacher, one module for each
process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``OpdSettings`` and ``OpdAlgorithm``, no torch.
  Every job trains.
- ``worker`` — the GPU workers: the scores of a teacher checkpoint before each step, and the loss of each step.

A job selects it with the ``objective`` parameter ``opd``.
"""

from reef.train.slime_backend.objectives.opd.algorithm import OpdAlgorithm, OpdSettings

__all__ = ["OpdAlgorithm", "OpdSettings"]

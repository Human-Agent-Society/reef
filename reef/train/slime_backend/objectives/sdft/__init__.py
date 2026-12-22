"""The ``sdft`` algorithm on Slime: Self-Distillation Fine-Tuning (arXiv:2601.19897), one module for each process
that runs a part.

- ``algorithm`` — the training service and each worker's start: ``SdftSettings`` and ``SdftAlgorithm``, no torch.
  Every job trains.
- ``worker`` — the GPU workers: the self-teacher's pass before each step, and the loss of each step.

A job selects it with the ``objective`` parameter ``sdft``.
"""

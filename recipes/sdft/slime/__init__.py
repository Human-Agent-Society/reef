"""SDFT on the Slime backend, one module for each process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``SdftSettings`` and ``SdftAlgorithm``, no torch.
  Every job trains.
- ``worker`` — the GPU workers: the self-teacher's pass before each step, and the loss of each step.
"""

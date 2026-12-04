"""SDPO on the Slime backend, one module for each process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``SdpoSettings`` and ``SdpoAlgorithm``, no torch.
  Every job trains, and a job is one complete sampling step.
- ``worker`` — the GPU workers: the self-teacher's pass before each step, and the loss of each step.
"""

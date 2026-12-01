"""SDFT on the Slime backend, one module for each process that runs a part.

- ``objective`` — the training service, once for each job: ``SdftObjective``.
- ``algorithm`` — the training service and each worker's start: ``SdftSettings`` and ``SdftAlgorithm``, no torch.
- ``worker`` — the GPU workers: the self-teacher's pass before each step, and the loss of each step.
"""

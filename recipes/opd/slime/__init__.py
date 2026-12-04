"""OPD on the Slime backend, one module for each process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``OpdSettings`` and ``OpdAlgorithm``, no torch.
  Every job trains. With a teacher engine, the training service asks the engine for the teacher's scores.
- ``worker`` — the GPU workers: the pass of a teacher checkpoint before each step, and the loss of each step.
"""

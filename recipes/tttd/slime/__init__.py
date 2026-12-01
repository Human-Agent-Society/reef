"""TTT-Discover on the Slime backend, one module for each process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``TttdAlgorithm``, no torch. Once for each job,
  its ``prepare_job`` computes the advantages from the job's complete data.
- ``worker`` — the GPU workers: the KL penalty on the advantages, and the loss of each micro-batch.
"""

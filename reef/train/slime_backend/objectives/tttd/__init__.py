"""The built-in ``tttd`` algorithm on the Slime backend: TTT-Discover (arXiv:2601.16175), one module for each
process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``TttdAlgorithm``, no torch. Once for each job,
  its ``prepare_job`` computes the advantages from the job's complete data (``reef.train.entropic_advantages``).
- ``worker`` — the GPU workers: the KL penalty on the advantages, and the loss of each micro-batch.
"""

"""SAO on the Slime backend, one module for each process that runs a part.

- ``algorithm`` — the training service and each worker's start: ``SaoSettings``, ``SaoSchedule`` and
  ``SaoAlgorithm``, no torch. SAO trains a critic beside the actor; ``SaoAlgorithm.train`` runs the critic's
  updates and then the actor's update.
- ``rows`` — the training service: the row that a sample becomes, and the data of a rollout from the rows.
- ``worker`` — the GPU workers: the advantages from the critic's values, and the policy loss.
"""

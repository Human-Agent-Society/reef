"""Single-Rollout Asynchronous Optimization (arXiv:2607.07508): one method, one package, one file for each service.

- ``recipe`` — ``SAORecipe``: the class of each step of the loop. Its report type is the shared
  :class:`reef.core.reports.ScoredRolloutReport`: the receipt of one rollout and its score.
- ``samples`` — the samples service: ``SAOSamples`` makes each scored rollout one sample, and decides how far a
  rollout may lag behind the served model and still train.
- ``jobs`` — control: ``SAOJobData`` puts the samples that wait into one job, as they come.
- ``slime`` — the training service and its GPU workers: ``SaoAlgorithm`` (the critic beside the actor, and the
  schedule of their updates), and the worker module with the advantages from the critic's values and the
  policy loss. Only the workers import the worker module, which needs torch.
"""

from recipes.sao.jobs import SAOJobData
from recipes.sao.recipe import SAORecipe
from recipes.sao.samples import SAOSamples

__all__ = ["SAOJobData", "SAORecipe", "SAOSamples"]

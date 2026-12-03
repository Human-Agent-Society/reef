"""TTT-Discover (arXiv:2601.16175): one method, one package, one file for each service.

- ``recipe`` — ``TTTDRecipe``: the class of each step of the loop.
- ``report`` — control: ``TTTDGroupedRolloutReport``, one rollout's score and its place in the step's grid.
- ``samples`` — the samples service: ``TTTDSamples`` makes each rollout one sample and holds a step until its
  grid is complete (``TTTDGrouping``); ``TTTDSettings`` is the grid.
- ``jobs`` — control: ``TTTDJobData`` makes the data of one job from one complete step, without its
  constant-reward groups.
- ``advantages`` — the training service: the adaptive-entropic advantages of each comparison set, which both
  backends' algorithms compute in ``prepare_job``. It names no backend.
- ``slime`` — the training service and its GPU workers: ``TttdAlgorithm``, and the worker module with the KL
  penalty to the frozen base model and the importance-sampling loss. Only the workers import the worker module,
  which needs torch.
- ``tinker`` — the training service on Tinker: ``TttdTinkerAlgorithm``, the same advantages and KL penalty on Tinker's
  built-in importance-sampling loss. It imports no Tinker SDK.
"""

from recipes.tttd.jobs import TTTDJobData
from recipes.tttd.recipe import TTTDRecipe
from recipes.tttd.report import TTTDGroupedRolloutReport
from recipes.tttd.samples import TTTDSamples, TTTDSettings

__all__ = [
    "TTTDGroupedRolloutReport",
    "TTTDJobData",
    "TTTDRecipe",
    "TTTDSamples",
    "TTTDSettings",
]

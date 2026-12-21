"""TTT-Discover (arXiv:2601.16175): one method, one package, one file for each service.

- ``recipe`` — ``TTTDRecipe``: the class of each step of the loop.
- ``report`` — control: ``TTTDGroupedRolloutReport``, one rollout's score and its place in the step's grid.
- ``samples`` — the samples service: ``TTTDSamples`` makes each rollout one sample and holds a step until its
  grid is complete (``TTTDGrouping``); ``TTTDSettings`` is the grid.
- ``jobs`` — control: ``TTTDJobData`` makes the data of one job from one complete step, without its
  constant-reward groups.

Each job trains the built-in ``tttd`` algorithm of the training backend: ``reef.train.slime_backend.objectives.tttd``
on Slime and ``reef.train.tinker_backend.objectives.tttd`` on Tinker, both with the adaptive-entropic advantages of
``reef.train.entropic_advantages``.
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

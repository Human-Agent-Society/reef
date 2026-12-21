"""TTT-Discover (arXiv:2601.16175): the recipe directory ``recipe/``, its examples, and ``TTTDRecipe``.

``recipe/`` runs the method in rounds (``reef recipe run``). ``TTTDRecipe`` (``recipe.py``) is the recipe class that
the examples' recipe files mount: it names Reef's built-in classes of the method, ``TTTDGroupedRolloutReport``
(``reef.core.reports.tttd``), ``TTTDSamples`` (``reef.samples.tttd``) and ``TTTDJobData`` (``reef.train.jobs.tttd``).

Each job trains the built-in ``tttd`` algorithm of the training backend: ``reef.train.slime_backend.objectives.tttd``
on Slime and ``reef.train.tinker_backend.objectives.tttd`` on Tinker, both with the adaptive-entropic advantages of
``reef.train.entropic_advantages``.
"""

from recipes.tttd.recipe import TTTDRecipe

__all__ = ["TTTDRecipe"]

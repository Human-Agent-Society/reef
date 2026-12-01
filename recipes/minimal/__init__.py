"""The minimal weight recipe: the smallest recipe that writes each part of a recipe once.

``recipe`` holds ``MinimalRecipe``, which names the five classes of a recipe. The recipe writes two of them: the
report type ``RunReport`` and the samples class ``PassedRuns``. Reef has the other three: the jobs class
``DistillJobData``, the algorithm ``sft`` and the evaluation ``AlwaysActivate``.
"""

from recipes.minimal.recipe import MinimalRecipe
from recipes.minimal.report import RunReport
from recipes.minimal.samples import PassedRuns

__all__ = ["MinimalRecipe", "PassedRuns", "RunReport"]

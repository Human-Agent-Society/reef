"""The minimal weight recipe: the smallest recipe that writes each part of a recipe once.

``recipe`` holds ``MinimalRecipe`` and its parts: the report type ``RunReport``, the record-to-sample stage
``PassedRuns``, and the built-in ``sft`` objective, so the recipe declares no ``objectives``.
"""

from recipes.minimal.recipe import MinimalRecipe
from recipes.minimal.report import RunReport
from recipes.minimal.samples import PassedRuns

__all__ = ["MinimalRecipe", "PassedRuns", "RunReport"]

"""The minimal weight recipe: the smallest complete recipe, made of Reef's built-in stages and objective.

``recipe`` holds ``MinimalRecipe``. The recipe uses the built-in ``sft`` objective, so this package registers no
objective. A recipe with its own objective registers it here (``register_objective``).
"""

from recipes.minimal.recipe import MinimalRecipe

__all__ = ["MinimalRecipe"]

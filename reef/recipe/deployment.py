"""What the recipes of a deployment answer from their configuration alone.

A deployment has one recipe, or one recipe for each component of a ``CompositeRecipe``
(``reef.recipe.composite.component_recipes``). A caller that holds the deployment's recipe asks these functions,
so no recipe class answers for another recipe. The questions that also need a live object are in
``reef.control.scenario.live_objects``.
"""

from __future__ import annotations

from reef.recipe.base import Recipe
from reef.recipe.composite import component_recipes
from reef.recipe.harness import HarnessEvolutionRecipe


def harness_recipe(recipe: Recipe) -> tuple[str | None, HarnessEvolutionRecipe] | None:
    """The harness recipe of the deployment whose recipe is ``recipe``, with the name of its component in a
    composite (``None`` for a harness recipe on its own); ``None`` for a deployment that evolves no harness.

    A deployment has at most one harness recipe (``CompositeRecipe``).
    """
    for component, child in component_recipes(recipe):
        if isinstance(child, HarnessEvolutionRecipe):
            return component, child
    return None


__all__ = ["harness_recipe"]

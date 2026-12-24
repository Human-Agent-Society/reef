"""A recipe loader that gives every scenario one recipe object."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import RecipeLoader


@dataclass(frozen=True)
class FixedRecipe(RecipeLoader):
    """Gives each scenario that mounts no recipe the recipe object ``recipe``, and loads no mounted recipe.

    Values: ``recipe`` is any recipe object. Purpose: a test that runs one recipe object in process passes it as
    ``recipes`` to the ``Dispatcher``.
    """

    recipe: Recipe

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        raise ValueError("a FixedRecipe loads no mounted recipe")

    def unmounted(self) -> Recipe:
        return self.recipe

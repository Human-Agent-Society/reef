"""The objectives and loss families that tests name, as one recipe declaration for each backend.

``SLIME_OBJECTIVES`` holds the Slime declarations of the cookbook recipes and the test family ``pg``
(``tests.support.grouped_pg.PgAlgorithm``): Slime's ``policy_loss`` with one advantage for each sample.
``TINKER_OBJECTIVES`` holds the Tinker declarations of the cookbook recipes.
"""

from __future__ import annotations

from tests.support.grouped_pg import PG_FAMILY

from recipes.opd.recipe import OPDRecipe
from recipes.openclawrl.recipe import OpenClawRLRecipe
from recipes.sao.recipe import SAORecipe
from recipes.sdft.recipe import SDFTRecipe
from recipes.sdpo.recipe import SDPORecipe
from recipes.tttd.recipe import TTTDRecipe
from reef.train.objectives import RecipeObjectives

COOKBOOK_RECIPES = (OPDRecipe, OpenClawRLRecipe, SAORecipe, SDFTRecipe, SDPORecipe, TTTDRecipe)


def merged(backend: str, **loss_families: str) -> RecipeObjectives:
    """The declarations of ``backend`` of every cookbook recipe, with ``loss_families`` added."""
    declared = [recipe.objectives[backend] for recipe in COOKBOOK_RECIPES if backend in recipe.objectives]
    return RecipeObjectives(
        {name: reference for one in declared for name, reference in one.objectives.items()},
        {**{name: reference for one in declared for name, reference in one.loss_families.items()}, **loss_families},
    )


SLIME_OBJECTIVES = merged("slime", pg=PG_FAMILY)
TINKER_OBJECTIVES = merged("tinker")

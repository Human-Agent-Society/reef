"""The references of the algorithms that tests name, by the algorithm's name.

A job names an algorithm class by its ``package.module:Name`` reference (``reef.train.objectives.job_objective``),
and Slime's workers import a loss family by the same reference. ``SLIME_ALGORITHMS`` maps the name of the Slime
algorithm of each cookbook recipe, and the test family ``pg`` (``tests.support.grouped_pg.PgAlgorithm``: Slime's
``policy_loss`` with one advantage for each sample), to that reference, and the built-in ``sao`` to its name.
``TINKER_ALGORITHMS`` maps the names of the Tinker algorithms of the cookbook recipes.
"""

from __future__ import annotations

from tests.support.grouped_pg import PG_FAMILY

from recipes.opd.recipe import OPDRecipe
from recipes.openclawrl.recipe import OpenClawRLRecipe
from recipes.sdft.recipe import SDFTRecipe
from recipes.sdpo.recipe import SDPORecipe
from recipes.tttd.recipe import TTTDRecipe
from reef.train.objectives import class_reference, declared_classes

COOKBOOK_RECIPES = (OPDRecipe, OpenClawRLRecipe, SDFTRecipe, SDPORecipe, TTTDRecipe)


def algorithm_references(backend: str) -> dict[str, str]:
    """The reference of the ``backend`` class of each cookbook recipe's algorithm, by the class's name."""
    classes = [declared_classes(recipe.algorithm).get(backend) for recipe in COOKBOOK_RECIPES]
    return {declared.objective_name(): class_reference(declared) for declared in classes if declared is not None}


SLIME_ALGORITHMS = {**algorithm_references("slime"), "sao": "sao", "pg": PG_FAMILY}
TINKER_ALGORITHMS = algorithm_references("tinker")

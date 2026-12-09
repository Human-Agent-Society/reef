"""The references of the algorithms that tests name, by the algorithm's name.

A job names an algorithm class by its ``package.module:Name`` reference (``reef.train.objectives.job_objective``),
and Slime's workers import a loss family by the same reference. ``SLIME_ALGORITHMS`` maps the name of the Slime
algorithm of each cookbook recipe that names its algorithm classes, and the test family ``pg``
(``tests.support.grouped_pg.PgAlgorithm``: Slime's ``policy_loss`` with one advantage for each sample), to that
reference. A recipe that names a built-in algorithm, such as ``tttd``, has no entry: a test names the algorithm by its
built-in name.
"""

from __future__ import annotations

from tests.support.grouped_pg import PG_FAMILY

from recipes.opd.recipe import OPDRecipe
from recipes.sao.recipe import SAORecipe
from recipes.sdft.recipe import SDFTRecipe
from recipes.sdpo.recipe import SDPORecipe
from reef.train.objectives import class_reference, declared_classes

COOKBOOK_RECIPES = (OPDRecipe, SAORecipe, SDFTRecipe, SDPORecipe)


def algorithm_references(backend: str) -> dict[str, str]:
    """The reference of the ``backend`` class of each cookbook recipe's algorithm, by the class's name."""
    classes = [declared_classes(recipe.algorithm).get(backend) for recipe in COOKBOOK_RECIPES]
    return {declared.objective_name(): class_reference(declared) for declared in classes if declared is not None}


SLIME_ALGORITHMS = {**algorithm_references("slime"), "pg": PG_FAMILY}

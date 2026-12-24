"""A weight recipe that names a built-in algorithm of the Slime backend alone, for the tests of any recipe class.

It is ``tests.support.slime_builtin_recipe:SlimeBuiltinRecipe`` in a recipe object, as a deployment names a recipe
class. Each scored report becomes one sample (``ThresholdSamples``). The recipe declares no report type.
"""

from __future__ import annotations

from dataclasses import dataclass

from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.control.recipe.base import WeightTrainingRecipe

SLIME_BUILTIN_RECIPE = "tests.support.slime_builtin_recipe:SlimeBuiltinRecipe"


@dataclass(frozen=True, kw_only=True)
class SlimeBuiltinRecipe(WeightTrainingRecipe):
    __test__ = False

    name: str = "slime_builtin"
    report = None
    samples = ThresholdSamples
    jobs = ThresholdJobData
    # Tinker has no algorithm of this name.
    algorithm = "openclawrl"

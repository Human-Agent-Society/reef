"""Slime's algorithms by the name that a job's ``objective`` parameter gives.

A job's ``objective`` names the ``SlimeAlgorithm`` that trains the job: a name that the recipe provides
(``WeightTrainingRecipe.objectives``), a built-in name (``BUILTIN_ALGORITHMS``), or a ``package.module:Name``
reference (``resolve_objective``). The driver and the workers name the algorithm by its loss family
(``reef.train.slime_backend.loss_families``). This module imports no torch, Ray or Slime, so a service validates a
job without the GPU stack.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from reef.train.objectives import RecipeObjectives, resolve_algorithm
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.slime_backend.loss_families import BUILTIN_LOSS_FAMILIES

#: The ``WeightTrainingRecipe.objectives`` key of a recipe's Slime algorithms.
OBJECTIVES_KEY = SlimeAlgorithm.backend

#: The built-in algorithms that a job names, as references. ``slime_dataset`` is the algorithm of the ``slime`` loss
#: family. The families ``importance_sampling`` and ``slime`` are no job's name.
BUILTIN_ALGORITHMS: Mapping[str, str] = MappingProxyType(
    {"sft": BUILTIN_LOSS_FAMILIES["sft"], "slime_dataset": BUILTIN_LOSS_FAMILIES["slime"]}
)


def resolve_objective(objective: str, recipe: RecipeObjectives) -> SlimeAlgorithm:
    """The new instance of the algorithm that a job's ``objective`` parameter names, for a recipe that provides
    ``recipe`` (``reef.train.objectives.resolve_algorithm``)."""
    return resolve_algorithm(objective, recipe, BUILTIN_ALGORITHMS, SlimeAlgorithm)  # type: ignore[type-abstract]

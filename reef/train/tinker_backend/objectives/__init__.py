"""The objectives of the Tinker backend, and Tinker's algorithms by the name that a job's ``objective`` parameter gives.

``base`` is the base class of every algorithm (``TinkerAlgorithm``): each names its Tinker loss and shapes its
inputs. ``losses`` holds the built-in algorithms.

A job's ``objective`` names the ``TinkerAlgorithm`` that trains the job, which is also the job's loss: a name that
the recipe provides (``WeightTrainingRecipe.objectives``), the built-in name ``sft``, or a ``package.module:Name``
reference (``resolve_objective``). This module imports no Tinker SDK.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from reef.train.objectives import RecipeObjectives, class_reference, resolve_algorithm
from reef.train.tinker_backend.objectives.base import TinkerAlgorithm
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss

#: The ``WeightTrainingRecipe.objectives`` key of a recipe's Tinker algorithms.
OBJECTIVES_KEY = TinkerAlgorithm.backend

#: The built-in algorithms that a job names, as references. ``importance_sampling`` is no job's name: a recipe's
#: algorithm subclasses ``ImportanceSamplingLoss`` and gives its own name.
BUILTIN_ALGORITHMS: Mapping[str, str] = MappingProxyType({"sft": class_reference(CrossEntropyLoss)})


def resolve_objective(objective: str, recipe: RecipeObjectives) -> TinkerAlgorithm:
    """The new instance of the algorithm that a job's ``objective`` parameter names, for a recipe that provides
    ``recipe`` (``reef.train.objectives.resolve_algorithm``)."""
    return resolve_algorithm(objective, recipe, BUILTIN_ALGORITHMS, TinkerAlgorithm)  # type: ignore[type-abstract]

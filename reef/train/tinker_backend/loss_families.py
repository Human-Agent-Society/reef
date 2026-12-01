"""Tinker's loss families: their resolution by name or by reference.

A loss family is a :class:`~reef.train.tinker_backend.losses.TinkerAlgorithm` with a ``loss_family`` name. An objective
names its family in ``loss_family``: a name that the recipe provides (``WeightTrainingRecipe.objectives``), a
built-in name (``importance_sampling`` and ``sft``), or a ``package.module:Loss`` reference. This module imports no
Tinker SDK.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from types import MappingProxyType

from reef.core.plugins import import_plugin_class
from reef.train.objectives import NO_RECIPE_OBJECTIVES, RecipeObjectives, resolution_choices
from reef.train.tinker_backend.losses import CrossEntropyLoss, ImportanceSamplingLoss, TinkerAlgorithm

#: Tinker's built-in loss families by name.
BUILTIN_LOSS_FAMILIES: Mapping[str, TinkerAlgorithm] = MappingProxyType(
    {loss.loss_family: loss for loss in (ImportanceSamplingLoss(), CrossEntropyLoss())}
)


@functools.cache
def loss_of_reference(reference: str) -> TinkerAlgorithm:
    """The family of the ``package.module:Loss`` class ``reference``, built once in each process without arguments.

    ``PluginConfigError``, a ``ValueError``: the reference is malformed, its module does not import, or it names no
    concrete ``TinkerAlgorithm`` class. ``ValueError``: the family declares no name.
    """
    loss = import_plugin_class(
        reference,
        TinkerAlgorithm,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
        setting="Tinker loss family",
    )()
    if not isinstance(loss.loss_family, str) or not loss.loss_family.strip():
        raise ValueError(f"Tinker loss family {reference!r} must declare a non-empty loss_family")
    return loss


def resolve_loss_family(loss_family: str, recipe: RecipeObjectives = NO_RECIPE_OBJECTIVES) -> TinkerAlgorithm:
    """The family that ``loss_family`` names, for a recipe that provides ``recipe``.

    The order is fixed: a name of ``recipe.loss_families``, then a built-in name (``BUILTIN_LOSS_FAMILIES``), then a
    ``package.module:Loss`` reference (``loss_of_reference``). ``ValueError``: the name is unknown, the reference
    does not resolve, or the recipe's class declares another name.
    """
    reference = recipe.loss_families.get(loss_family)
    if reference is not None:
        loss = loss_of_reference(reference)
        if loss.loss_family != loss_family:
            raise ValueError(
                f"the recipe provides Tinker loss family {loss_family!r} as a class whose name is {loss.loss_family!r}"
            )
        return loss
    builtin = BUILTIN_LOSS_FAMILIES.get(loss_family)
    if builtin is not None:
        return builtin
    if ":" not in loss_family:
        raise ValueError(
            f"unsupported Tinker loss family {loss_family!r}: "
            f"{resolution_choices(recipe.loss_families, BUILTIN_LOSS_FAMILIES)}; "
            "or name a 'package.module:Loss' class"
        )
    return loss_of_reference(loss_family)

"""Recipe class references by public name.

:func:`recipe_class_for` resolves the core record-only recipe or an explicit
``package.module:ClassName`` reference. The loader (``reef.control.recipe.loading``)
makes the recipe value of a class.
"""

from __future__ import annotations

import importlib

from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.core.recipe_references import current_class
from reef.storage.scenario.store import OLDER_BUILTIN_RECIPES, WEIGHT_TRAINING_RECIPE

RecipeType = type[Recipe]


def recipe_class_for(reference: str) -> RecipeType | None:
    """Return the Recipe implementation for ``reference``.

    ``recipe`` is the core record-only recipe. Every learning method is an
    explicit ``package.module:ClassName`` reference, so importing Reef never
    imports method code and operators can see exactly what a deployment loads.
    A different bare name is a public preset name, not a class reference, and
    returns ``None`` here.
    """
    if reference == "recipe":
        return Recipe
    if ":" not in reference:
        return None
    reference = current_class(reference)
    removed = OLDER_BUILTIN_RECIPES.get(reference)
    if removed is not None:
        values = [f"pipeline.samples.module {removed.samples}", f"pipeline.jobs.module {removed.jobs}"]
        if removed.report is not None:
            values.insert(0, f"report {removed.report}")
        if removed.objective is not None:
            values.append(f"config.job_parameters.objective {removed.objective}")
        if removed.job_parameter_kinds is not None:
            values.append(f"config.job_parameter_kinds {list(removed.job_parameter_kinds)}")
        raise RecipeConfigError(f"{reference} was removed: mount {WEIGHT_TRAINING_RECIPE} with {', '.join(values)}")
    module_name, _, attribute = reference.partition(":")
    if not module_name or not attribute:
        raise RecipeConfigError(f"dotted recipe reference {reference!r} must be 'package.module:ClassName'")
    try:
        candidate = getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise RecipeConfigError(f"cannot import recipe reference {reference!r}: {exc}") from exc
    if not (isinstance(candidate, type) and issubclass(candidate, Recipe)):
        raise RecipeConfigError(f"recipe reference {reference!r} is not a Recipe class")
    return candidate

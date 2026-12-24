"""A harness recipe class names its method. These tests end with the recipe classes."""

from __future__ import annotations


import pytest

from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe


def test_a_recipe_class_names_a_built_in_method_by_its_name() -> None:
    class NamedMethod(HarnessEvolutionRecipe):
        algorithm = "reefine"

    assert NamedMethod.section_defaults["evolution"]["method"] == {"module": "reefine"}
    with pytest.raises(TypeError, match="algorithm is a method's name or a HarnessAlgorithm class"):

        class EmptyName(HarnessEvolutionRecipe):
            algorithm = " "


def test_a_recipe_that_names_no_built_in_method_is_refused_when_it_loads() -> None:
    class Misspelled(HarnessEvolutionRecipe):
        algorithm = "refine"

    # A scenario loads the recipe when it mounts it, so the mount answers this error.
    unknown = r"unknown evolution\.method 'refine'; use one of: reefine"
    for recipe_class, method in ((Misspelled, {}), (HarnessEvolutionRecipe, {"method": "refine"})):
        with pytest.raises(RecipeConfigError, match=unknown):
            load_recipe(recipe_class, {"evolution": {**method, "evaluation": {"policy": "none"}}}, {})

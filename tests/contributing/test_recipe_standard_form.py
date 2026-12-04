"""Every recipe of the repository is in the standard form: its class names the four classes of a recipe.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) gives the form. A recipe that goes back to an
overridden hook, a table of references or a file named after an internal concept fails here.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from reef.core.evaluation import Evaluation
from reef.recipe.base import Recipe, WeightTrainingRecipe
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.train.objectives import declared_algorithms
from reef.train.sample2job import DistillJobData
from reef.train.sample2job.traces import TraceJobData

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The built-in recipes are one module each; a cookbook recipe keeps its class in ``recipe.py``.
RECIPE_MODULES = sorted(
    [
        "reef.recipe.dataset",
        "reef.recipe.generated_tasks",
        "reef.recipe.sft",
        *(
            ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            for path in (REPO_ROOT / "recipes").rglob("recipe.py")
        ),
    ]
)
#: The hooks that the declarations replace. A recipe that still overrides one says why in a comment, and is here.
REPLACED_HOOKS = ("report_type", "pipeline_spec", "default_parameters")
ALLOWED_OVERRIDES = {
    # SFT names its algorithm for trajectory jobs only: a task job takes its parameters from its request.
    "reef.recipe.sft:SFTRecipe": {"default_parameters"},
}


def recipe_classes() -> list[type[Recipe]]:
    """The recipe classes that the recipe modules of the repository define, in the order of the modules."""
    found: list[type[Recipe]] = []
    for name in RECIPE_MODULES:
        module = importlib.import_module(name)
        found.extend(
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Recipe) and value.__module__ == name
        )
    return found


RECIPES = recipe_classes()


def reference(recipe: type[Recipe]) -> str:
    return f"{recipe.__module__}:{recipe.__qualname__}"


@pytest.mark.unit
def test_the_repository_has_the_recipes_that_the_test_checks() -> None:
    names = {recipe.__name__ for recipe in RECIPES}
    assert {"MinimalRecipe", "SDFTRecipe", "SAORecipe", "TTTDRecipe", "GEPARecipe", "ReasoningBankRecipe"} <= names
    assert {"SFTRecipe", "DatasetRecipe", "GeneratedTaskRecipe"} <= names


@pytest.mark.unit
@pytest.mark.parametrize("recipe", RECIPES, ids=reference)
def test_a_recipe_class_names_one_class_for_each_service(recipe: type[Recipe]) -> None:
    declared = vars(recipe)
    services = ["report", "samples", "algorithm", "evaluation"]
    if not issubclass(recipe, (HarnessEvolutionRecipe, WeightTrainingRecipe)):
        pytest.fail(f"{reference(recipe)} is neither a weight recipe nor a harness recipe")
    missing = [name for name in services if name not in declared]
    assert (
        not missing
    ), f"{reference(recipe)} does not name {', '.join(missing)}: write each attribute with its comment"
    overridden = {name for name in REPLACED_HOOKS if name in declared} - ALLOWED_OVERRIDES.get(
        reference(recipe), set()
    )
    assert not overridden, f"{reference(recipe)} overrides {', '.join(sorted(overridden))}: name the classes instead"
    # The data of a job belongs to the samples and has a default: a recipe names a jobs class only when it is
    # another class than the default of its base class.
    default_jobs = TraceJobData if issubclass(recipe, HarnessEvolutionRecipe) else DistillJobData
    assert declared.get("jobs") is not default_jobs, f"{reference(recipe)} names the default jobs class: remove it"
    # One base class for the evaluation of every recipe, weights or harness.
    assert issubclass(recipe.evaluation, Evaluation)
    if issubclass(recipe, WeightTrainingRecipe):
        # The table of references is the one that the algorithm gives: the recipe writes none of its own.
        assert recipe.objectives == declared_algorithms(recipe.algorithm)[1]


@pytest.mark.unit
def test_a_recipe_package_has_no_file_of_the_older_layout() -> None:
    older = sorted(
        str(path.relative_to(REPO_ROOT))
        for name in ("stages.py", "method.py")
        for path in (REPO_ROOT / "recipes").rglob(name)
    )
    older += sorted(str(path.relative_to(REPO_ROOT)) for path in (REPO_ROOT / "recipes").rglob("slime/objective.py"))
    assert (
        not older
    ), f"name each file by the service that runs it (samples.py, jobs.py, algorithm.py, worker.py): {older}"

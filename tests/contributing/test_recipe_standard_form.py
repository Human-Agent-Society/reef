"""Every recipe of the repository is in the standard form: its class names the four classes of a recipe.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) gives the form. A recipe that goes back to an
overridden hook, a table of references or a file named after an internal concept fails here.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.protocol.evaluation.selection import Evaluation
from reef.train.jobs.distill import DistillJobData
from reef.train.jobs.traces import TraceJobData

REPO_ROOT = Path(__file__).resolve().parents[2]
#: A cookbook recipe keeps its class in ``recipe.py``.
RECIPE_MODULES = sorted(
    ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts) for path in (REPO_ROOT / "recipes").rglob("recipe.py")
)
#: The hooks that the declarations replace: no recipe overrides one.
REPLACED_HOOKS = ("report_type", "pipeline_spec", "default_parameters")
#: The recipe directories, and the config files of their examples (``reef recipe run --config @config.json``).
RECIPE_DIRECTORIES = sorted(path.parent for path in (REPO_ROOT / "recipes").glob("**/recipe/recipe.yml"))
RUN_CONFIGS = [
    (directory, path)
    for directory in RECIPE_DIRECTORIES
    for path in sorted((directory.parent / "examples").rglob("config*.json"))
]
#: The config keys that hold the address, the key or the API of a model. ``inference.models`` of the deployment file
#: holds them for every recipe.
MODEL_ADDRESS_KEYS = {"model_url", "model_api", "model_api_key_env", "models", "served_api"}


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
    assert "ReefineRecipe" in names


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
    overridden = {name for name in REPLACED_HOOKS if name in declared}
    assert not overridden, f"{reference(recipe)} overrides {', '.join(sorted(overridden))}: name the classes instead"
    # The data of a job belongs to the samples and has a default: a recipe names a jobs class only when it is
    # another class than the default of its base class.
    default_jobs = TraceJobData if issubclass(recipe, HarnessEvolutionRecipe) else DistillJobData
    assert declared.get("jobs") is not default_jobs, f"{reference(recipe)} names the default jobs class: remove it"
    # One base class for the evaluation of every recipe, weights or harness.
    assert issubclass(recipe.evaluation, Evaluation)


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


@pytest.mark.unit
def test_an_example_config_sets_only_keys_that_its_recipe_declares() -> None:
    assert RUN_CONFIGS
    for directory, path in RUN_CONFIGS:
        # Reef refuses a run with another key.
        unknown = set(json.loads(path.read_text())) - set(read_recipe_manifest(directory).config)
        assert not unknown, f"{path.relative_to(REPO_ROOT)}: {sorted(unknown)}"


@pytest.mark.unit
def test_a_recipe_names_each_model_that_it_calls() -> None:
    callers = 0
    for directory in RECIPE_DIRECTORIES:
        manifest = read_recipe_manifest(directory)
        config = manifest.config
        names = [key for key in config if key in ("model", "judge_model", "extract_model")]
        if names:
            callers += 1
            assert "model_timeout_s" in config, directory
            assert not MODEL_ADDRESS_KEYS & set(config) and not manifest.src.secrets, directory
            for key in names:
                assert config[key] in ("active", ""), f"{directory}: active is the model that the scenario serves"
    assert callers == 5

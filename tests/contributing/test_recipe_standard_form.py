"""Every recipe of the repository is in the standard form: a recipe directory, and no recipe class.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) gives the form. A recipe that goes back to a
recipe class or a file named after an internal concept fails here.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from reef.core.recipe_rounds.manifest import read_recipe_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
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


@pytest.mark.unit
def test_the_cookbook_has_no_recipe_class() -> None:
    classes = [
        f"{path.relative_to(REPO_ROOT)}: {node.name}"
        for path in sorted((REPO_ROOT / "recipes").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef) and any(ast.unparse(base).endswith("Recipe") for base in node.bases)
    ]
    assert not classes, f"write a recipe directory in place of a recipe class: {classes}"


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

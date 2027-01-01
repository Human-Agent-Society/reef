"""Every recipe of the repository is in the standard form: a recipe directory, and no recipe class.

The page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) gives the form. A recipe that goes back to a
recipe class or a file named after an internal concept fails here.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.recipe.directory import check_config_keys
from reef.control.recipe.errors import RecipeConfigError
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from tests.support.cookbook import cookbook_files

REPO_ROOT = Path(__file__).resolve().parents[2]
COOKBOOK = cookbook_files(REPO_ROOT)
#: The recipe directories, and the config files of their examples (``reef recipe run --config @config.json``).
RECIPE_DIRECTORIES = [path.parent for path in COOKBOOK if path.match("recipe/recipe.yml")]
RUN_CONFIGS = [
    (directory, path)
    for directory in RECIPE_DIRECTORIES
    for path in COOKBOOK
    if path.is_relative_to(directory.parent / "examples") and path.match("config*.json")
]
#: The config keys that hold the address, the key or the API of a model. ``inference.models`` of the deployment file
#: holds them for every recipe.
MODEL_ADDRESS_KEYS = {"model_url", "model_api", "model_api_key_env", "models", "served_api"}


def recipe_classes(source: str) -> list[str]:
    """The classes of the module ``source`` that derive from a class whose name ends with ``Recipe``: directly, by
    another name that an import or an assignment gives it, or through another class of the module."""
    tree = ast.parse(source)
    #: What each name of the module stands for: the class that it was imported or assigned from.
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update({alias.asname: alias.name for alias in node.names if alias.asname})
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Name, ast.Attribute)):
            names.update({name.id: ast.unparse(node.value) for name in node.targets if isinstance(name, ast.Name)})
    classes = {node.name: node.bases for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}

    def is_recipe(name: str, seen: frozenset[str] = frozenset()) -> bool:
        if name in seen:
            return False
        if name.endswith("Recipe"):
            return True
        seen |= {name}
        if name in classes:
            return any(is_recipe(base_name(base), seen) for base in classes[name])
        return name in names and is_recipe(names[name], seen)

    return [name for name, bases in classes.items() if any(is_recipe(base_name(base)) for base in bases)]


def base_name(base: ast.expr) -> str:
    """The name of the class ``base``, without the type arguments of a generic one."""
    return ast.unparse(base.value if isinstance(base, ast.Subscript) else base)


@pytest.mark.property
@pytest.mark.parametrize(
    ("source", "classes"),
    [
        ("class A(HarnessEvolutionRecipe): pass", ["A"]),
        ("class A(host.Recipe): pass", ["A"]),
        ("class A(Recipe[int]): pass", ["A"]),
        ("from reef.plugins.recipe_host import HarnessEvolutionRecipe as Base\nclass A(Base): pass", ["A"]),
        ("import reef.plugins.recipe_host as host\nBase = host.Recipe\nclass A(Base): pass", ["A"]),
        ("from host import Recipe as Base\nclass A(Base): pass\nclass B(A): pass", ["A", "B"]),
        ("from host import RecipeError as Base\nclass A(Base): pass\nclass B: pass", []),
    ],
)
def test_the_check_finds_a_recipe_class_by_any_name(source: str, classes: list[str]) -> None:
    for prefix in ("", "# a recipe\n", "description = 'class Recipe:'\n"):
        assert recipe_classes(prefix + source) == classes


@pytest.mark.integration
def test_each_recipe_loads_its_declared_entrypoints_from_the_directory_layout():
    classes = [
        f"{path.relative_to(REPO_ROOT)}: {name}"
        for path in COOKBOOK
        if path.suffix == ".py"
        for name in recipe_classes(path.read_text(encoding="utf-8"))
    ]
    assert not classes, f"write a recipe directory in place of a recipe class: {classes}"
    older = [
        str(path.relative_to(REPO_ROOT))
        for path in COOKBOOK
        if path.name in ("stages.py", "method.py") or path.match("slime/objective.py")
    ]
    assert not older, (
        f"name each file by the service that runs it (samples.py, jobs.py, algorithm.py, worker.py): {older}"
    )
    assert RECIPE_DIRECTORIES
    for root in RECIPE_DIRECTORIES:
        manifest = read_recipe_manifest(root)
        for stage in (manifest.src, manifest.tests):
            if stage is not None:
                entry = root / stage.entry
                assert entry in COOKBOOK
                if entry.suffix == ".py":
                    compile(entry.read_bytes(), str(entry), "exec")


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.from_regex(r"unused_[a-z]{1,8}", fullmatch=True))
def test_each_shipped_run_accepts_only_declared_keys_and_rejects_unknown_ones_without_changing_defaults(extra):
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
    assert RUN_CONFIGS
    for folder, path in RUN_CONFIGS:
        manifest = read_recipe_manifest(folder)
        values = json.loads(path.read_text())
        assert set(values) <= set(manifest.config), path
        before = copy.deepcopy(manifest.config)
        check_config_keys(manifest, values)
        with pytest.raises(RecipeConfigError, match=extra):
            check_config_keys(manifest, {**values, extra: 1})
        check_config_keys(manifest, values)
        assert manifest.config == before

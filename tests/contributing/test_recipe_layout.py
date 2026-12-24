"""Every recipe of the cookbook, however simple, has the whole layout of recipes/AGENTS.md and nothing beside it."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from tests.support.cookbook import cookbook_files

REPO_ROOT = Path(__file__).resolve().parents[2]


def recipe_children(repository: Path) -> dict[Path, set[str]]:
    """The names directly in the directory of each recipe of ``repository``, by that directory."""
    children: dict[Path, set[str]] = {}
    for path in cookbook_files(repository):
        parts = path.relative_to(repository / "recipes").parts
        depth = 2 if parts[0] == "beta" else 1
        # A file beside the recipes, such as recipes/README.md, is in no recipe.
        if len(parts) > depth:
            recipe = repository.joinpath("recipes", *parts[:depth])
            children.setdefault(recipe, set()).add(parts[depth])
    return children


RECIPES = recipe_children(REPO_ROOT)


@pytest.mark.unit
@pytest.mark.parametrize("recipe", sorted(RECIPES), ids=lambda path: path.name)
def test_a_recipe_has_the_whole_standard_layout(recipe: Path) -> None:
    assert RECIPES[recipe] == {"README.md", "recipe", "examples"}
    files = [path for path in cookbook_files(REPO_ROOT) if path.is_relative_to(recipe / "examples")]
    for path in ("recipe/recipe.yml", "recipe/environment/Dockerfile", "recipe/src/run.py"):
        assert (recipe / path).is_file(), path
    deployments = [path for path in files if path.match("serve*.yaml")]
    assert deployments, "examples/ has no deployment file"
    for path in deployments:
        reef = yaml.safe_load(path.read_text())["reef"]
        missing = {"tokens", "recipe-sources", "recipe-api-url"} - set(reef)
        assert not missing, f"{path.relative_to(recipe)}: {sorted(missing)}"
    assert "reef recipe run " in (recipe / "README.md").read_text() or any(
        "reef recipe run " in path.read_text() for path in files if path.name == "README.md"
    )


@pytest.mark.unit
@pytest.mark.parametrize("is_checkout", [True, False])
def test_what_a_run_of_an_example_leaves_is_no_part_of_a_recipe(tmp_path: Path, is_checkout: bool) -> None:
    for name in ("recipes/README.md", "recipes/one/README.md", "recipes/beta/two/recipe/recipe.yml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    for name in ("recipes/one/work/recipe/recipe.yml", "recipes/one/__pycache__/a.pyc"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).touch()
    if is_checkout:
        (tmp_path / ".gitignore").write_text("__pycache__/\nrecipes/*/work/\n")
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    recipes = tmp_path / "recipes"
    assert recipe_children(tmp_path) == {recipes / "one": {"README.md"}, recipes / "beta" / "two": {"recipe"}}
    # Another file is one that the layout check sees, also before it is added.
    (recipes / "one" / "notes.txt").touch()
    assert recipe_children(tmp_path)[recipes / "one"] == {"README.md", "notes.txt"}

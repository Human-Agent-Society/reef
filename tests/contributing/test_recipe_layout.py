"""Every recipe of the cookbook, however simple, has the whole layout of recipes/AGENTS.md and nothing beside it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

RECIPES_ROOT = Path(__file__).resolve().parents[2] / "recipes"
RECIPES = sorted(
    path
    for root in (RECIPES_ROOT, RECIPES_ROOT / "beta")
    for path in root.iterdir()
    if path.is_dir() and path.name not in ("beta", "__pycache__")
)


@pytest.mark.unit
@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.name)
def test_a_recipe_has_the_whole_standard_layout(recipe: Path) -> None:
    assert {path.name for path in recipe.iterdir()} - {"__pycache__"} == {"README.md", "recipe", "examples"}
    for path in ("recipe/recipe.yml", "recipe/environment/Dockerfile", "recipe/src/run.py"):
        assert (recipe / path).is_file(), path
    deployments = sorted((recipe / "examples").rglob("serve*.yaml"))
    assert deployments, "examples/ has no deployment file"
    for path in deployments:
        reef = yaml.safe_load(path.read_text())["reef"]
        missing = {"tokens", "recipe-sources", "recipe-api-url"} - set(reef)
        assert not missing, f"{path.relative_to(recipe)}: {sorted(missing)}"
    assert "reef recipe run " in (recipe / "README.md").read_text() or any(
        "reef recipe run " in path.read_text() for path in (recipe / "examples").rglob("README.md")
    )

"""Every recipe of the cookbook, however simple, has the whole standard layout and nothing beside it.

These tests are the definition of the layout of a recipe, of its README and of an example with a Harbor harness.
Copy ``recipes/minimal/`` for a recipe, and ``recipes/basic/examples/arithmetic/`` for an example with a harness.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterator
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
#: The headings of each recipe's README, in this order. A README may have others between them.
README_HEADINGS = (
    "Run the example",
    "What it trains",
    "When to use it",
    "Configuration",
    "Results",
    "Files",
)
#: The modules that a round's script may import beside its own ``src/`` and what its image installs.
REPOSITORY_PACKAGES = ("reef", "recipes", "tests")
HARNESSES = sorted({path.parent for path in cookbook_files(REPO_ROOT) if path.match("examples/*/harness/*.py")})


def absolute_imports(source: str) -> Iterator[str]:
    """The name of each module that ``source`` imports without a leading dot."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


@pytest.mark.acceptance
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


@pytest.mark.integration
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


@pytest.mark.acceptance
@pytest.mark.parametrize("recipe", sorted(RECIPES), ids=lambda path: path.name)
def test_a_recipe_readme_has_the_standard_headings_in_order(recipe: Path) -> None:
    text = (recipe / "README.md").read_text(encoding="utf-8")
    headings = [line.removeprefix("## ") for line in text.splitlines() if line.startswith("## ")]
    assert [heading for heading in headings if heading in README_HEADINGS] == list(README_HEADINGS)
    results = text.split("\n## Results\n", 1)[1].split("\n## ", 1)[0]
    assert (
        "](" in results or "][" in results or "No measured results" in results
    ), "link each result, or write: No measured results."


@pytest.mark.acceptance
@pytest.mark.parametrize("recipe", sorted(RECIPES), ids=lambda path: path.name)
def test_a_round_script_imports_nothing_of_the_repository(recipe: Path) -> None:
    # The script runs in a container of its image, which has reef_client and neither Reef nor the cookbook.
    for path in sorted((recipe / "recipe").rglob("*.py")):
        imported = [
            name
            for name in absolute_imports(path.read_text(encoding="utf-8"))
            if name.split(".")[0] in REPOSITORY_PACKAGES
        ]
        assert not imported, f"{path.relative_to(REPO_ROOT)}: import from src/, reef_client or the image: {imported}"


@pytest.mark.acceptance
@pytest.mark.parametrize("harness", HARNESSES, ids=lambda path: path.parent.name)
def test_an_example_harness_is_a_package_of_its_own_that_loads_harbor_late(harness: Path) -> None:
    example = harness.parent
    assert not (example / "__init__.py").exists(), "the example directory is not a package; harness/ is"
    assert (example / "pyproject.toml").is_file()
    assert (harness / "__init__.py").is_file()
    for path in sorted(harness.rglob("*.py")):
        imported = [
            name
            for name in absolute_imports(path.read_text(encoding="utf-8"))
            if name.split(".")[0] in REPOSITORY_PACKAGES
        ]
        assert not imported, f"{path.relative_to(REPO_ROOT)}: a harness imports reef_client, not {imported}"
    # reef-eval imports the package before it needs the agent, and an environment without Harbor can read it.
    code = (
        "import sys; sys.modules['harbor'] = None; import harness; "
        "assert harness.__all__, 'list the agent in __all__, and load it in a module __getattr__'"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=example, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.acceptance
@pytest.mark.parametrize("recipe", sorted(RECIPES), ids=lambda path: path.name)
def test_each_catalog_and_the_site_navigation_name_a_recipe(recipe: Path) -> None:
    directory = recipe.relative_to(REPO_ROOT / "recipes")
    # A beta recipe is not in the tables of the root pages yet.
    root_pages = () if directory.parts[0] == "beta" else ("README.md", "README.zh.md")
    for catalog, link in (
        *((page, f"](recipes/{directory}/") for page in root_pages),
        ("recipes/README.md", f"]({directory}/"),
        ("docs/user-guide/recipes.rst", f"<../../recipes/{directory}/README.md>"),
        ("docs/site/lib/docs.ts", f'"../recipes/{directory}/README.md"'),
    ):
        assert link in (REPO_ROOT / catalog).read_text(encoding="utf-8"), f"add the recipe to {catalog}"

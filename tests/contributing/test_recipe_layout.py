"""Every recipe of the cookbook, however simple, has the whole standard layout and nothing beside it.

These tests are the definition of the layout of a recipe, of its README and of an example with a Harbor harness.
Copy ``recipes/minimal/`` for a recipe, and ``recipes/basic/examples/arithmetic/`` for an example with a harness.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st
from packaging.requirements import Requirement

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from tests.support.cookbook import cookbook_files
from tests.support.example_entrypoints import EXAMPLE_DIRS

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
def test_a_catalog_recipe_has_a_runnable_manifest_and_documented_examples(recipe: Path) -> None:
    assert RECIPES[recipe] == {"README.md", "recipe", "examples"}
    files = [path for path in cookbook_files(REPO_ROOT) if path.is_relative_to(recipe / "examples")]
    for required in ("recipe/recipe.yml", "recipe/environment/Dockerfile", "recipe/src/run.py"):
        assert (recipe / required).is_file(), required
    manifest = read_recipe_manifest(recipe / "recipe")
    assert manifest.name == recipe.name
    assert manifest.src.entry.as_posix() == "src/run.py"
    if manifest.tests is not None:
        assert (recipe / "recipe" / manifest.tests.entry).is_file()
    deployments = [path for path in files if path.match("serve*.yaml")]
    assert deployments, "examples/ has no deployment file"
    for path in deployments:
        reef = yaml.safe_load(path.read_text())["reef"]
        missing = {"tokens", "recipe-sources", "recipe-api-url"} - set(reef)
        assert not missing, f"{path.relative_to(recipe)}: {sorted(missing)}"
    assert "reef recipe run " in (recipe / "README.md").read_text() or any(
        "reef recipe run " in path.read_text() for path in files if path.name == "README.md"
    )

    text = (recipe / "README.md").read_text(encoding="utf-8")
    headings = [line.removeprefix("## ") for line in text.splitlines() if line.startswith("## ")]
    assert [heading for heading in headings if heading in README_HEADINGS] == list(README_HEADINGS)
    results = text.split("\n## Results\n", 1)[1].split("\n## ", 1)[0]
    assert "](" in results or "][" in results or "No measured results" in results, (
        "link each result, or write: No measured results."
    )

    # The script runs in a container of its image, which has reef_client and neither Reef nor the cookbook.
    for path in sorted((recipe / "recipe").rglob("*.py")):
        imported = [
            name
            for name in absolute_imports(path.read_text(encoding="utf-8"))
            if name.split(".")[0] in REPOSITORY_PACKAGES
        ]
        assert not imported, f"{path.relative_to(REPO_ROOT)}: import from src/, reef_client or the image: {imported}"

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


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.sets(st.from_regex(r"[a-z]{1,6} [0-9]", fullmatch=True), min_size=1, max_size=5))
@example({"notes.txt"})
def test_catalog_tracks_real_files_through_index_changes_and_ignores_runtime_directories(names):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        for key in (
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_COMMON_DIR",
            "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            "GIT_PREFIX",
        ):
            monkeypatch.delenv(key, raising=False)
        root = Path(directory)
        recipes = root / "recipes"
        folder = recipes / "one"
        beta = recipes / "beta" / "two"
        for name in (
            "README.md",
            "one/README.md",
            "beta/two/recipe/recipe.yml",
            "one/work/recipe/recipe.yml",
            "one/__pycache__/a.pyc",
        ):
            (recipes / name).parent.mkdir(parents=True, exist_ok=True)
            (recipes / name).touch()
        expected = {folder: {"README.md"}, beta: {"recipe"}}
        assert recipe_children(root) == expected
        for name in names:
            (folder / name).touch()
        expected[folder].update(names)
        assert recipe_children(root) == expected
        (root / ".gitignore").write_text("__pycache__/\nrecipes/*/work/\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        assert recipe_children(root) == expected
        subprocess.run(["git", "add", "recipes"], cwd=root, check=True)
        for name in sorted(names):
            (folder / name).unlink()
            expected[folder].remove(name)
            assert recipe_children(root) == expected
        (folder / "untracked.txt").touch()
        assert recipe_children(root)[folder] == {"README.md", "untracked.txt"}


def check_imports(harness: Path) -> None:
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
        "import sys; sys.modules['harbor'] = None; import harness; assert harness.__file__.endswith('/harness/__init__.py'); "
        "assert harness.__all__, 'list the agent in __all__, and load it in a module __getattr__'"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=example, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.integration
def test_the_distributed_packages_import_without_harbor_and_accept_the_launchers_runtime() -> None:
    examples = {harness.parent for harness in HARNESSES}
    assert (
        set(EXAMPLE_DIRS.values())
        | {
            REPO_ROOT / "recipes" / recipe / "examples" / name
            for recipe, name in (("openclawrl", "openclawrl"), ("sdpo", "sciknoweval"))
        }
        <= examples
    )
    packages = tomllib.loads((REPO_ROOT / "uv.lock").read_text())["package"]
    harbor_version = next(package["version"] for package in packages if package["name"] == "harbor")
    projects = set()
    terminus = REPO_ROOT / "recipes/meta_harness/examples/terminus"
    for example_dir in sorted(examples | {terminus}):
        config = tomllib.loads((example_dir / "pyproject.toml").read_text())
        project = config["project"]
        assert project["name"] not in projects
        projects.add(project["name"])
        package = "reef_terminus" if example_dir == terminus else "harness"
        assert (example_dir / package / "__init__.py").is_file()
        assert f"{package}*" in config["tool"]["setuptools"]["packages"]["find"]["include"]
        if example_dir != terminus:
            check_imports(example_dir / package)
        assert project["requires-python"] == ">=3.12"
        # Some run.sh files make an ephemeral uv environment for the driver with the "harbor" extra of reef-eval. The
        # other examples install beside Reef, where that extra replaces Reef's Harbor version with the version it pins.
        launcher = example_dir / "run.sh"
        ephemeral = launcher.is_file() and "reef-eval[harbor]" in launcher.read_text(encoding="utf-8")
        requirements = {found.name: found for found in map(Requirement, project["dependencies"])}
        assert requirements["reef-eval"].extras == ({"harbor"} if ephemeral else set())
        if not ephemeral:
            # The harness imports Harbor and must accept the version selected by Reef's lockfile.
            assert requirements["harbor"].specifier.contains(harbor_version), str(requirements["harbor"])

"""``reef.plugins`` is the catalog of what code outside Reef can write: one module for each kind of plugin (RFC #2285).

A module lists the base classes of its kind, the classes that their signatures name, the errors and the built-in
classes. The page ``docs/reference/plugins.rst`` is made from the modules, so a reader finds a kind and its names in
one place.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
import check_plugin_reference as reference

KINDS = sorted(path for path in (REPO_ROOT / "reef" / "plugins").glob("*.py") if path.name != "__init__.py")
#: The parts that build a service. The module has the shape of a kind, and no base classes of its own.
ASSEMBLY = REPO_ROOT / "reef" / "assembly" / "__init__.py"


def module_name(path: Path) -> str:
    parts = path.relative_to(REPO_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.mark.unit
def test_the_catalog_page_is_the_output_of_its_generator() -> None:
    assert reference.PAGE.read_text(encoding="utf-8") == reference.render(), f"run: {reference.COMMAND}"


@pytest.mark.unit
def test_the_package_names_each_kind() -> None:
    package = (REPO_ROOT / "reef" / "plugins" / "__init__.py").read_text(encoding="utf-8")
    assert len(KINDS) >= 10
    for path in KINDS:
        assert f"- ``{path.stem}``:" in package, f"reef/plugins/__init__.py does not name the kind {path.stem}"


@pytest.mark.unit
@pytest.mark.parametrize("path", [*KINDS, ASSEMBLY], ids=lambda path: path.parent.name + "." + path.stem)
def test_a_kind_is_a_docstring_imports_and_a_list_of_its_names(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module = importlib.import_module(module_name(path))
    assert ast.get_docstring(tree), "a kind says in its docstring what Reef calls and when"
    imported: dict[str, str] = {}
    for node in tree.body[1:]:
        is_list = isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["__all__"]
        assert isinstance(node, ast.ImportFrom) or is_list, f"line {node.lineno} is not an import or __all__"
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None and node.module.startswith("reef.")
            assert not node.module.endswith(".interfaces")
            assert not node.module.startswith(("reef.plugins", "reef.assembly"))
            imported.update({alias.name: node.module for alias in node.names if alias.asname is None})
    assert sorted(imported) == sorted(module.__all__)
    # Each name comes from the module that defines it, so the kind is a list and not a second definition.
    for name, source in imported.items():
        value = getattr(module, name)
        if inspect.isclass(value) or inspect.isfunction(value):
            # A package that loads its modules on first use gives the names of its modules, such as the E2B package.
            defined_there = value.__module__ == source or value.__module__.startswith(f"{source}.")
            assert defined_there, f"{name} is defined in {value.__module__}, not in {source}"


@pytest.mark.unit
@pytest.mark.parametrize("path", KINDS, ids=lambda path: path.stem)
def test_a_kind_names_base_classes_that_a_plugin_implements(path: Path) -> None:
    module = importlib.import_module(module_name(path))
    bases = reference.base_names(module)
    for name in bases:
        value = getattr(module, name)
        assert inspect.isabstract(value), f"{name} has no abstract method, so a plugin implements nothing of it"
        assert inspect.getdoc(value), f"{name} has no docstring"


@pytest.mark.unit
def test_reef_imports_no_plugin_kind_and_not_the_assembly_list() -> None:
    # reef.plugins and reef.assembly are for code outside Reef. Reef's own code imports from the defining module.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "reef/*.py", "recipes/*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    importers = []
    for name in filter(None, listed.stdout.split("\0")):
        if name.startswith(("reef/plugins/", "reef/assembly/")):
            continue
        tree = ast.parse((REPO_ROOT / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            modules += [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            public = ("reef.plugins", "reef.assembly")
            if any(module in public or module.startswith("reef.plugins.") for module in modules):
                importers.append(name)
    assert len(listed.stdout.split("\0")) > 100
    assert importers == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "kind", ["harness", "inference_runtime", "samples", "sandbox", "task_generator", "training_backend"]
)
def test_a_kind_that_a_training_image_imports_needs_no_sqlalchemy(kind: str) -> None:
    # A training image installs Reef without its dependencies and holds no SQLAlchemy. It writes a training backend,
    # runs agents in sandboxes, and reads the formats of a job, so these kinds must import there.
    code = f"import sys; sys.modules['sqlalchemy'] = None; import reef.plugins.{kind}"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=120)

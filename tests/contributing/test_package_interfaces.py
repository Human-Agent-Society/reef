"""Each package's ``interfaces.py`` is the list of names that code outside Reef may import from that package.

Code outside Reef (a deployment's own stores, runtimes and backends, and the service that hosts them) imports from
``reef.protocol`` and from these modules only. So a move or a rename inside a package changes one line here, and the
diff of ``interfaces.py`` shows each change that reaches such code.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERFACES = sorted((REPO_ROOT / "reef").rglob("interfaces.py"))


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)


def _is_all(node: ast.stmt) -> bool:
    return isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["__all__"]


def _source_path(module: str) -> Path:
    path = REPO_ROOT.joinpath(*module.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def _imported_names(tree: ast.Module) -> set[str]:
    """Names that module-level import statements of *tree* bind."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_the_packages_with_an_interface_are_the_expected_ones() -> None:
    assert [str(path.relative_to(REPO_ROOT / "reef").parent) for path in INTERFACES] == [
        "artifact",
        "config",
        "control/api",
        "control",
        "core",
        "deploy",
        "evaluation",
        "execution",
        "harness",
        "inference",
        "integration/tinker",
        "samples",
        "storage",
        "train",
    ]


@pytest.mark.parametrize("path", INTERFACES, ids=_module_name)
def test_an_interface_lists_names_that_its_own_package_defines(path: Path) -> None:
    package = _module_name(path).rsplit(".", 1)[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), "say who imports the names"
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert [
        node for node in tree.body[1:] if node not in imports and not _is_all(node)
    ] == [], "imports and __all__ only"

    listed: list[str] = []
    for node in imports:
        assert node.level == 0 and node.module is not None
        assert node.module == package or node.module.startswith(package + "."), f"{node.module} is another package"
        assert not node.module.endswith(".interfaces"), f"{node.module}: name the module that defines the names"
        rebound = _imported_names(ast.parse(_source_path(node.module).read_text(encoding="utf-8")))
        for alias in node.names:
            assert alias.asname is None, f"{alias.name}: an interface keeps each name"
            assert alias.name not in rebound, f"{node.module} imports {alias.name}: name the module that defines it"
            listed.append(alias.name)

    assert len(listed) == len(set(listed))
    exported = ast.literal_eval(next(node for node in tree.body if _is_all(node)).value)  # type: ignore[attr-defined]
    assert sorted(exported) == sorted(listed)


@pytest.mark.parametrize("path", INTERFACES, ids=_module_name)
def test_an_interface_imports_and_has_each_name(path: Path) -> None:
    module = importlib.import_module(_module_name(path))
    assert [name for name in module.__all__ if not hasattr(module, name)] == []


def test_reef_imports_no_interface() -> None:
    # An interface is for code outside Reef. Reef's own code imports each name from its module, so an
    # interface stays a leaf: it can list any module of its package without an import cycle.
    importers = []
    for path in sorted((REPO_ROOT / "reef").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                targets = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            if any(target.startswith("reef.") and target.endswith(".interfaces") for target in targets):
                importers.append(str(path.relative_to(REPO_ROOT)))
    assert importers == []

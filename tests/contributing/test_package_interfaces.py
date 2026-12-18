"""Each package's ``interfaces.py`` is the list of names that code outside Reef may import from that package.

Code outside Reef (a deployment's own stores, runtimes and backends, and the service that hosts them) imports from
``reef.protocol`` and from these modules only. So a move or a rename inside a package changes one line here, and the
diff of ``interfaces.py`` shows each change that reaches such code.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import subprocess
import sys
import typing
from pathlib import Path

import pytest

import reef.protocol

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
        "data",
        "deploy",
        "evaluation",
        "execution",
        "harness",
        "inference/api",
        "inference",
        "integration/tinker",
        "observability",
        "samples",
        "storage",
        "storage/sql",
        "train",
        "train/slime_backend",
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


def _reef_classes(annotation: object, found: set[type]) -> None:
    if inspect.isclass(annotation):
        if annotation.__module__.startswith("reef."):
            found.add(annotation)
        return
    for argument in typing.get_args(annotation):
        _reef_classes(argument, found)


def _classes_named_by(cls: type) -> set[type]:
    """The Reef classes that *cls* inherits from or names in an annotation of its body or of a method."""
    found = {base for base in cls.__mro__[1:] if base.__module__.startswith("reef.")}
    members: list[object] = [cls]
    for member in vars(cls).values():
        if isinstance(member, staticmethod | classmethod):
            member = member.__func__
        if isinstance(member, property):
            member = member.fget
        if inspect.isfunction(member):
            members.append(member)
    for member in members:
        try:
            hints = typing.get_type_hints(member)
        except (NameError, TypeError):  # a name that only a type checker imports
            continue
        for annotation in hints.values():
            _reef_classes(annotation, found)
    return {named for named in found if not named.__name__.startswith("_")}


def test_code_outside_reef_can_import_each_class_that_a_listed_base_class_names() -> None:
    # Code outside Reef subclasses the abstract classes of an interface. It must be able to import each class
    # that their methods take or return, and each class that those name in turn, from an interface or the protocol.
    listed: set[int] = set()
    bases: list[type] = []
    for path in INTERFACES:
        module = importlib.import_module(_module_name(path))
        for name in module.__all__:
            value = getattr(module, name)
            listed.add(id(value))
            if inspect.isclass(value) and inspect.isabstract(value):
                bases.append(value)
    for info in pkgutil.walk_packages(reef.protocol.__path__, "reef.protocol."):
        listed.update(id(value) for value in vars(importlib.import_module(info.name)).values())

    missing: set[str] = set()
    seen: set[type] = set()
    while bases:
        cls = bases.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for named in _classes_named_by(cls):
            if id(named) not in listed:
                missing.add(f"{named.__module__}.{named.__name__} (named by {cls.__name__})")
            bases.append(named)
    assert sorted(missing) == []


@pytest.mark.parametrize("path", INTERFACES, ids=_module_name)
def test_an_interface_lists_each_error_of_the_modules_that_it_lists(path: Path) -> None:
    # Code outside Reef must raise or catch the exact error class that Reef handles. So when an interface lists a
    # name of a module, it lists each public error class that the module defines.
    module = importlib.import_module(_module_name(path))
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        for name, value in vars(importlib.import_module(node.module)).items():
            is_error = inspect.isclass(value) and issubclass(value, BaseException) and value.__module__ == node.module
            if is_error and not name.startswith("_") and name not in module.__all__:
                missing.append(f"{node.module}.{name}")
    assert missing == []


@pytest.mark.parametrize(
    "module", ["reef.core.interfaces", "reef.storage.interfaces", "reef.train.slime_backend.interfaces"]
)
def test_an_interface_that_a_training_image_imports_needs_no_sqlalchemy(module: str) -> None:
    # A training image installs Reef without its dependencies and holds no SQLAlchemy. The SQL stores have an
    # interface of their own, reef.storage.sql.interfaces, so the image can import the data formats.
    code = f"import sys; sys.modules['sqlalchemy'] = None; import {module}"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)

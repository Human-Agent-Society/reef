"""``reef.plugins`` is the catalog of what code outside Reef can write: one module for each kind of plugin (RFC #2285).

A module lists the base classes of its kind, the classes that their signatures name, the errors and the built-in
classes. The page ``docs/reference/plugins.rst`` is made from the modules, so a reader finds a kind and its names in
one place.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
import subprocess
import sys
import typing
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / ".github" / "scripts"))
import check_plugin_reference as reference
from check_codebase_structure import imported_modules

import reef.protocol

KINDS = sorted(path for path in (REPO_ROOT / "reef" / "plugins").glob("*.py") if path.name != "__init__.py")
#: The parts that build a service. The module has the shape of a kind, and no base classes of its own.
ASSEMBLY = REPO_ROOT / "reef" / "assembly" / "__init__.py"


def module_name(path: Path) -> str:
    parts = path.relative_to(REPO_ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.mark.integration
def test_the_catalog_command_rejects_stale_pages_and_restores_each_plugin_exactly_once(tmp_path, monkeypatch, capsys):
    expected = reference.PAGE.read_text(encoding="utf-8")
    assert expected == reference.render(), f"run: {reference.COMMAND}"
    assert re.search(r":[a-z]+:`", expected) is None
    package = (REPO_ROOT / "reef/plugins/__init__.py").read_text(encoding="utf-8")
    kinds = [path.stem for path in KINDS]
    assert len(kinds) >= 10
    assert sorted(re.findall(r"^- ``(\w+)``:", package, re.MULTILINE)) == kinds
    assert re.findall(r"^Import from ``reef\.plugins\.(\w+)``\.", expected, re.MULTILINE) == kinds
    page = tmp_path / "plugins.rst"
    monkeypatch.setattr(reference, "PAGE", page)
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    for content in (None, expected.rstrip() + "\nstale"):
        if content is not None:
            page.write_text(content)
        monkeypatch.setattr(sys, "argv", ["check_plugin_reference.py"])
        assert reference.main() == 1
        assert reference.COMMAND in capsys.readouterr().err
        assert (page.read_text() if page.exists() else None) == content
        monkeypatch.setattr(sys, "argv", ["check_plugin_reference.py", "--write"])
        assert reference.main() == 0 and page.read_text() == expected
        monkeypatch.setattr(sys, "argv", ["check_plugin_reference.py"])
        assert reference.main() == 0


@pytest.mark.property
@given(
    st.sampled_from(["func", "meth", "class", "attr"]),
    st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
    st.booleans(),
)
@example("meth", "open", False)
def test_summary_converts_only_role_targets_in_the_first_paragraph(role, name, short):
    target = ("~" if short else "") + name

    class Session:
        pass

    Session.__doc__ = f"Closes what :{role}:`{target}` started.\n  See :class:`~Trial`.\n\nIgnored."
    assert reference.summary(Session) == f"Closes what ``{name}`` started. See ``Trial``."


@pytest.mark.acceptance
@pytest.mark.parametrize("path", [*KINDS, ASSEMBLY], ids=lambda path: path.parent.name + "." + path.stem)
def test_each_catalog_exports_the_original_objects_and_documented_bases(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module = importlib.import_module(module_name(path))
    assert ast.get_docstring(tree), "a kind says in its docstring what Reef calls and when"
    imported: dict[str, str] = {}
    for node in tree.body[1:]:
        is_list = isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["__all__"]
        assert isinstance(node, ast.ImportFrom) or is_list, f"line {node.lineno} is not an import or __all__"
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None and node.module.startswith("reef.")
            assert not node.module.startswith(("reef.plugins", "reef.assembly"))
            imported.update({alias.name: node.module for alias in node.names if alias.asname is None})
    assert sorted(imported) == sorted(module.__all__)
    # Each name comes from the module that defines it, so the kind is a list and not a second definition.
    for name, source in imported.items():
        value = getattr(module, name)
        assert value is getattr(importlib.import_module(source), name), (name, source)
        if inspect.isclass(value) or inspect.isfunction(value):
            # A package that loads its modules on first use gives the names of its modules, such as the E2B package.
            defined_there = value.__module__ == source or value.__module__.startswith(f"{source}.")
            assert defined_there, f"{name} is defined in {value.__module__}, not in {source}"
    if path != ASSEMBLY:
        bases = reference.base_names(module)
        for name in bases:
            value = getattr(module, name)
            assert inspect.isabstract(value), f"{name} has no abstract method, so a plugin implements nothing of it"
            assert inspect.getdoc(value), f"{name} has no docstring"

    # Verify that the documented import exposes the exact objects needed to implement every base.
    assert len(module.__all__) == len(set(module.__all__))
    assert_all_types_exported(module)


def imports_public_catalog(source: str, package: str) -> bool:
    """Check internal imports against the public catalogs, including relative imports."""
    normalized = unicodedata.normalize("NFKC", source)
    if "plugins" not in normalized and "assembly" not in normalized:
        return False
    return any(
        module in ("reef.plugins", "reef.assembly") or module.startswith(("reef.plugins.", "reef.assembly."))
        for module in imported_modules(ast.parse(source), package)
    )


@pytest.mark.property
@given(
    st.sampled_from(["plugins", "assembly"]), st.integers(0, 6), st.sampled_from(["data_store", "training_backend"])
)
def test_normalized_catalog_names_are_detected_only_under_the_public_namespace(kind, index, leaf):
    spelling = kind[:index] + chr(ord(kind[index]) + 0xFEE0) + kind[index + 1 :]
    for statement in (
        f"import reef.{spelling}.{leaf} as api",
        f"from ..{spelling} import build",
        f"from reef.{spelling}.{leaf} import Value",
    ):
        assert imports_public_catalog(statement, "reef.control")
        assert imports_public_catalog(f"def load():\n    {statement}", "reef.control")
    assert not imports_public_catalog(f"from reef.core.{spelling} import PluginSettings", "reef.control")
    assert not imports_public_catalog(f"from reef.{spelling}_extension import PluginSettings", "reef.control")
    assert not imports_public_catalog(f"reason='import reef.{spelling}.{leaf}'", "reef.control")


@pytest.mark.integration
def test_the_catalog_scan_rejects_a_public_import_added_to_any_internal_package() -> None:
    # reef.plugins and reef.assembly are for code outside Reef. Reef's own code imports from the defining module.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "reef/*.py", "recipes/*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    # The Git index can still name a module removed from the working tree.
    names = [name for name in listed.stdout.split("\0") if name and (REPO_ROOT / name).is_file()]
    assert len(names) > 100
    importers = []
    packages = set()
    for name in names:
        if name.startswith(("reef/plugins/", "reef/assembly/")):
            continue
        packages.add(".".join(Path(name).parent.parts))
        source = (REPO_ROOT / name).read_text(encoding="utf-8")
        if imports_public_catalog(source, ".".join(Path(name).parent.parts)):
            importers.append(name)
    assert importers == []

    for package in packages:
        assert imports_public_catalog("from reef.plugins.training_backend import TrainingBackend", package)
        assert imports_public_catalog("import reef.assembly as assembly", package)
        assert not imports_public_catalog("from reef.core.plugins import PluginSettings", package)


# Fixes: 8ecb2539e
@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    st.permutations(
        ["reef.storage.data.job_data", "reef.storage.data.training_job", "reef.protocol.training.job_data"]
    )
)
@example(["reef.storage.data.training_job", "reef.protocol.training.job_data", "reef.storage.data.job_data"])
def test_worker_import_orders_expose_the_same_headers_and_task_image_variable_without_sqlalchemy(modules) -> None:
    # A training image installs Reef without its dependencies and holds no SQLAlchemy. It writes a training backend,
    # runs agents in sandboxes, and reads the formats of a job, so these kinds must import there.
    code = (
        "import sys; sys.modules['sqlalchemy'] = None; from reef.plugins import "
        f"harbor_task, harness, inference_runtime, sandbox, training_backend; import {', '.join(modules)}; "
        "from reef.protocol import headers; "
        "assert set(headers.__all__) <= set(inference_runtime.__all__); "
        "assert all(getattr(headers,k) is getattr(inference_runtime,k) for k in headers.__all__); "
        "assert 'TASK_IMAGES_VARIABLE' in training_backend.__all__; "
        "assert training_backend.TASK_IMAGES_VARIABLE == 'REEF_TASK_IMAGES'; "
        "assert sys.modules['sqlalchemy'] is None"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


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
    members: list[type | Callable[..., object]] = [cls]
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
        except (NameError, TypeError):  # a name that only a type checker imports: read the text of each annotation
            found |= _classes_in_annotation_text(member)
            continue
        for annotation in hints.values():
            _reef_classes(annotation, found)
    return {named for named in found if not named.__name__.startswith("_")}


def _module_imports(module_name: str) -> dict[str, str]:
    """The module of each name that the module ``module_name`` imports with ``from ... import``, also in a
    ``TYPE_CHECKING`` block."""
    module = importlib.import_module(module_name)
    tree = ast.parse(inspect.getsource(module))
    return {
        alias.asname or alias.name: node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
        for alias in node.names
    }


def _classes_in_annotation_text(member: type | Callable[..., object]) -> set[type]:
    """The Reef classes that the annotations of ``member`` name, read from their text."""
    found: set[type] = set()
    module_name = getattr(member, "__module__", None)
    if not module_name or not module_name.startswith("reef."):
        return found
    names = vars(importlib.import_module(module_name))
    imports = _module_imports(module_name)
    for annotation in inspect.get_annotations(member).values():
        text = annotation if isinstance(annotation, str) else repr(annotation)
        for identifier in set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)):
            value = names.get(identifier)
            if value is None and identifier in imports and imports[identifier].startswith("reef."):
                value = getattr(importlib.import_module(imports[identifier]), identifier, None)
            if inspect.isclass(value) and value.__module__.startswith("reef."):
                found.add(value)
    return found


def assert_all_types_exported(module) -> None:
    listed = {id(getattr(module, name)) for name in module.__all__}
    for info in pkgutil.walk_packages(reef.protocol.__path__, "reef.protocol."):
        listed.update(id(value) for value in vars(importlib.import_module(info.name)).values())
    bases = [
        value
        for value in (getattr(module, name) for name in module.__all__)
        if inspect.isclass(value) and inspect.isabstract(value)
    ]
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


@pytest.mark.integration
def test_each_documented_factory_accepts_the_parameters_shown_in_the_guide() -> None:
    guide = (REPO_ROOT / "docs" / "developer-guide" / "production-interfaces.rst").read_text(encoding="utf-8")
    table = guide.split("* - Signature\n", 1)[1].split("\n\n", 1)[0]
    documented: dict[str, str] = {}
    for row in table.split("   * - ")[1:]:
        text, bases = row.split("\n     - ")[:2]
        for base in re.findall(r"``(\w+)``", bases):
            assert base not in documented
            documented[base] = text.strip("`")

    abstract = [
        value
        for module in reference.kinds()
        for name in reference.roles(module)["bases"]
        if hasattr(value := getattr(module, name), "from_config")
    ]
    # The guide names this one as a class in no kind yet.
    abstract.append(importlib.import_module("reef.train.harness_backend.contract").HarnessAlgorithm)
    declared = {}
    for base in abstract:
        parameters = [
            parameter.replace(annotation=inspect.Parameter.empty)
            for parameter in inspect.signature(base.from_config).parameters.values()
        ]
        signature = inspect.signature(base.from_config)
        keywords = {k: object() for k in signature.parameters}
        assert set(signature.bind(**keywords).arguments) == set(keywords)
        for key, parameter in signature.parameters.items():
            if parameter.kind != inspect.Parameter.VAR_KEYWORD and parameter.default is inspect.Parameter.empty:
                with pytest.raises(TypeError):
                    signature.bind(**{k: v for k, v in keywords.items() if k != key})
        declared[base.__name__] = f"from_config{inspect.Signature(parameters)}"
    assert documented == declared

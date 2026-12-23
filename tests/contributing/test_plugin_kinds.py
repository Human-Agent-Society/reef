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
from pathlib import Path

import pytest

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


@pytest.mark.unit
def test_the_catalog_page_is_the_output_of_its_generator() -> None:
    assert reference.PAGE.read_text(encoding="utf-8") == reference.render(), f"run: {reference.COMMAND}"


@pytest.mark.unit
def test_the_catalog_page_shows_a_sphinx_role_as_a_literal() -> None:
    class Session:
        """Closes what :meth:`open` started."""

    assert reference.summary(Session) == "Closes what ``open`` started."
    assert re.search(r":[a-z]+:`", reference.render()) is None, "the site build fails on a Sphinx role"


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


def imports_public_catalog(source: str, package: str) -> bool:
    """Check internal imports against the public catalogs, including relative imports."""
    normalized = unicodedata.normalize("NFKC", source)
    if "plugins" not in normalized and "assembly" not in normalized:
        return False
    return any(
        module in ("reef.plugins", "reef.assembly") or module.startswith(("reef.plugins.", "reef.assembly."))
        for module in imported_modules(ast.parse(source), package)
    )


@pytest.mark.unit
def test_catalog_imports_use_python_identifier_spelling() -> None:
    assert imports_public_catalog("import reef.\uff50lugins.data_store", "reef.control")
    assert imports_public_catalog("from ..\uff41ssembly import build", "reef.control")
    assert not imports_public_catalog("from reef.core.plugins import PluginSettings", "reef.control")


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
    # The Git index can still name a module removed from the working tree.
    names = [name for name in listed.stdout.split("\0") if name and (REPO_ROOT / name).is_file()]
    assert len(names) > 100
    importers = []
    for name in names:
        if name.startswith(("reef/plugins/", "reef/assembly/")):
            continue
        source = (REPO_ROOT / name).read_text(encoding="utf-8")
        if imports_public_catalog(source, ".".join(Path(name).parent.parts)):
            importers.append(name)
    assert importers == []


@pytest.mark.unit
def test_the_kinds_that_a_training_image_imports_need_no_sqlalchemy() -> None:
    # A training image installs Reef without its dependencies and holds no SQLAlchemy. It writes a training backend,
    # runs agents in sandboxes, and reads the formats of a job, so these kinds must import there.
    code = (
        "import sys; sys.modules['sqlalchemy'] = None; from reef.plugins import "
        "harness, inference_runtime, samples, sandbox, task_generator, training_backend"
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


def _classes_in_annotation_text(member: object) -> set[type]:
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


@pytest.mark.unit
@pytest.mark.parametrize("path", [*KINDS, ASSEMBLY], ids=module_name)
def test_a_plugin_imports_from_its_kind_each_class_that_a_listed_base_class_names(path: Path) -> None:
    # A plugin subclasses the abstract classes of its kind. It imports each class that their methods take or return,
    # and each class that those name in turn, from the same kind or from the protocol.
    module = importlib.import_module(module_name(path))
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


@pytest.mark.unit
def test_the_guide_gives_the_from_config_of_each_base_class() -> None:
    guide = (REPO_ROOT / "docs" / "developer-guide" / "production-interfaces.rst").read_text(encoding="utf-8")
    table = guide.split("* - Signature\n", 1)[1].split("\n\n", 1)[0]
    documented: dict[str, str] = {}
    for row in table.split("   * - ")[1:]:
        signature, bases = row.split("\n     - ")[:2]
        for base in re.findall(r"``(\w+)``", bases):
            documented[base] = signature.strip("`")

    abstract = [
        value
        for module in reference.kinds()
        for name in reference.base_names(module)
        if hasattr(value := getattr(module, name), "from_config")
    ]
    # The guide names these three as classes in no kind yet.
    outside = [
        ("reef.train.harness_backend.contract", "HarnessAlgorithm"),
        ("reef.evaluation.harness.scoring", "TaskScorer"),
        ("reef.evaluation.harness.tasks", "TaskCollector"),
    ]
    abstract += [getattr(importlib.import_module(module), name) for module, name in outside]
    declared = {}
    for base in abstract:
        parameters = [
            parameter.replace(annotation=inspect.Parameter.empty)
            for parameter in inspect.signature(base.from_config).parameters.values()
        ]
        declared[base.__name__] = f"from_config{inspect.Signature(parameters)}"
    assert documented == declared


@pytest.mark.unit
def test_plugin_kinds_export_wire_headers_and_task_images_variable() -> None:
    from reef.core.http import wire
    from reef.execution.sandbox import task_environment
    from reef.plugins import inference_runtime, training_backend

    wire_header_names = (
        "ARTIFACT_HEADER",
        "ATTEMPT_HEADER",
        "BINDING_HEADER",
        "CLIENT_RECORDS_CUT_HEADER",
        "PARENT_HEADER",
        "RECORD_HEADER",
        "ROLLOUT_HEADER",
        "SCENARIO_HEADER",
        "SERVED_MODEL_HEADER",
        "SESSION_KEY_HEADER",
        "TAG_HEADER_PREFIX",
    )
    assert set(wire_header_names) <= set(inference_runtime.__all__)
    for name in wire_header_names:
        assert getattr(inference_runtime, name) is getattr(wire, name)
    assert "TASK_IMAGES_VARIABLE" in training_backend.__all__
    assert training_backend.TASK_IMAGES_VARIABLE is task_environment.TASK_IMAGES_VARIABLE
    assert training_backend.TASK_IMAGES_VARIABLE == "REEF_TASK_IMAGES"

"""``reef/README.md`` maps every package of ``reef/``, and its diagram is the drawing of its table.

Parts of the same kind keep the same layout: each queue service, each SQL store, each serving engine and each
weight-training backend.
"""

import ast
import importlib
import re
import shutil
import subprocess
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def structure(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
    return importlib.import_module("check_codebase_structure")


PAGE = """# The reef package

## Packages

### Entry

How a request reaches Reef.

- **`api/`**: the HTTP process.
  - `routes/`: the routes.

### Control

The loaded scenarios.

### Domain

The capabilities.

### Foundation

The shared mechanisms.

- **`core/`**: shared values.

## Change the structure
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repository(tmp_path: Path, structure: ModuleType) -> Path:
    write(tmp_path / structure.PAGE, PAGE)
    write(tmp_path / "reef/__init__.py", '"""Reef."""\n')
    write(tmp_path / "reef/api/__init__.py", '"""HTTP."""\nfrom reef.core import values\n')
    write(tmp_path / "reef/api/routes/__init__.py", '"""Routes."""\n')
    write(tmp_path / "reef/core/__init__.py", '"""Values."""\n')
    write(tmp_path / "reef/core/values.py", "VALUE = 1\n")
    for theme, diagram in structure.DIAGRAMS.items():
        page = structure.read_structure(PAGE)
        write(tmp_path / diagram, structure.render(page, theme))
    return tmp_path


def run_check(structure: ModuleType, root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    script = Path(".github/scripts/check_codebase_structure.py")
    if root != REPO_ROOT:
        for path in (script, structure.FONT_FILE):
            if not (root / path).exists():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO_ROOT / path, root / path)
    return subprocess.run(
        [sys.executable, str(root / script), *args], cwd=root, capture_output=True, text=True, timeout=60
    )


@pytest.mark.integration
def test_real_repository_passes_the_same_structure_command_as_ci(structure: ModuleType) -> None:
    result = run_check(structure, REPO_ROOT)
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


@pytest.fixture
def nested_repository(repository: Path, structure: ModuleType) -> Path:
    page = PAGE.replace(
        "The loaded scenarios.\n",
        "The loaded scenarios.\n\n- **`control/`**: scenario domain.\n  - `api/`: Entry HTTP adapter.\n",
    ).replace(
        "The capabilities.\n",
        "The capabilities.\n\n- **`inference/`**: model domain.\n  - `api/`: Entry HTTP adapter.\n"
        "- **`routing/`**: model routing.\n",
    )
    write(repository / structure.PAGE, page)
    for name in ("control", "control/api", "inference", "inference/api", "routing"):
        write(repository / "reef" / name / "__init__.py", '"""Fixture package."""\n')
    for name in ("control", "inference", "routing"):
        write(repository / "reef" / name / "domain.py", "from reef.core import values\n")
    write(repository / "reef/control/api/routes.py", "from reef.control import domain\n")
    write(
        repository / "reef/inference/api/routes.py",
        "from reef.inference import domain\nfrom reef.control import domain as control_domain\n",
    )
    for theme, diagram in structure.DIAGRAMS.items():
        write(repository / diagram, structure.render(structure.read_structure(page), theme))
    return repository


@pytest.mark.property
def test_every_reverse_edge_reports_a_cycle_until_the_import_is_removed(
    structure: ModuleType, nested_repository: Path
):
    assert structure.check(nested_repository) == []
    for source, target in [
        ("control/domain.py", "reef.control.api.routes"),
        ("inference/domain.py", "reef.inference.api.routes"),
        ("control/api/routes.py", "reef.inference.api.routes"),
    ]:
        source_module = "reef." + source.removesuffix(".py").replace("/", ".")
        source_path = nested_repository / "reef" / source
        target_path = nested_repository / (target.replace(".", "/") + ".py")
        original = source_path.read_text(), target_path.read_text()
        target_path.write_text(f"import {source_module}\n")
        assert structure.check(nested_repository) == []
        for statement in (f"import {target}", f"from {target.rsplit('.', 1)[0]} import {target.rsplit('.', 1)[1]}"):
            source_path.write_text(f"def load():\n    {statement}\n")
            (error,) = (message for message in structure.check(nested_repository) if "dependency cycle" in message)
            assert target in error and source_module in error and ".api" in error
            source_path.write_text(original[0])
            assert structure.check(nested_repository) == []
        target_path.write_text(original[1])


@pytest.mark.integration
def test_nested_http_diagrams_can_be_regenerated_with_labels_inside_their_boxes(
    structure: ModuleType, nested_repository: Path
) -> None:
    for diagram in structure.DIAGRAMS.values():
        (nested_repository / diagram).unlink()
    assert run_check(structure, nested_repository, "--write").returncode == 0
    page = structure.read_structure((nested_repository / structure.PAGE).read_text())
    for theme in structure.DIAGRAMS:
        drawing = (nested_repository / structure.DIAGRAMS[theme]).read_text()
        assert drawing == structure.render(page, theme)
        assert drawing.count("api/ (Entry)</text>") == 2
        widths = re.findall(r'<rect x="\d+" y="\d+" width="(\d+)" height="\d+" rx="6"', drawing)
        assert widths
        label_width = round(len("api/ (Entry)") * structure.PART_SIZE * structure.GLYPH_WIDTH + 28)
        assert min(map(int, widths)) >= label_width


@pytest.mark.property
def test_every_domain_adapter_edge_is_rejected_in_local_and_module_scope(
    structure: ModuleType, nested_repository: Path
):
    for source, statement, owner, adapter in [
        ("control/domain.py", "from .api import routes", "control", "control.api"),
        ("inference/domain.py", "from .api import routes", "inference", "inference.api"),
        ("control/domain.py", "from reef.inference.api import routes", "control", "inference.api"),
        ("routing/domain.py", "from reef.inference import api", "routing", "inference.api"),
        ("control/api_helpers.py", "from reef.control.api import routes", "control", "control.api"),
    ]:
        file = nested_repository / "reef" / source
        original = file.read_text() if file.exists() else None
        for code in (statement, f"def load():\n    {statement}\n"):
            write(file, code)
            errors = structure.check(nested_repository)
            assert any(
                f"reef/{source} imports " in error
                and f": {owner} (" in error
                and f"{adapter} (Entry), a higher layer" in error
                for error in errors
            )
        if original is None:
            file.unlink()
        else:
            file.write_text(original)
        assert structure.check(nested_repository) == []


@pytest.mark.integration
def test_the_command_reports_every_disagreement_after_a_clean_check(structure: ModuleType, repository: Path) -> None:
    assert structure.check(repository) == []
    write(repository / "reef/__init__.py", '"""Reef."""\ndef load():\n    import recipes.sao\n')
    write(repository / "reef/execution/__init__.py", '"""Workers."""\n')
    shutil.rmtree(repository / "reef/api/routes")
    write(repository / "reef/api/pages/__init__.py", "")
    write(repository / "reef/core/upward.py", "def load():\n    from reef.api import pages\n")
    write(repository / "reef/core/facade.py", "from reef import Scenario\nimport recipes.sao\n")

    errors = structure.check(repository)
    result = run_check(structure, repository)
    assert result.returncode == 1
    assert result.stderr.splitlines() == "\n".join(errors).splitlines()

    assert [error for error in errors if not error.startswith("Reef package dependency cycle:")] == [
        f"reef/execution/ is missing from {structure.PAGE}",
        f"{structure.PAGE} is missing reef/api/pages/",
        f"{structure.PAGE} names reef/api/routes/, which is not a subpackage",
        "reef/__init__.py imports recipes.sao: reef never imports a method or an example",
        "reef/api/pages/__init__.py has no docstring: give the package's responsibility and contract",
        "reef/core/facade.py imports reef.Scenario: import the owning module, not the reef facade or the CLI",
        "reef/core/facade.py imports recipes.sao: reef never imports a method or an example",
        "reef/core/upward.py imports reef.api.pages: core (Foundation) imports from api (Entry), a higher layer",
    ]
    assert sum(error.startswith("Reef package dependency cycle:") for error in errors) == 1


@pytest.mark.integration
def test_redraw_repairs_stale_diagrams_and_is_idempotent(structure: ModuleType, repository: Path) -> None:
    write(repository / structure.PAGE, PAGE.replace("the HTTP process.", "the HTTP process of each service."))
    reworded = structure.check(repository)
    moved = PAGE.replace("The shared mechanisms.\n\n- **`core/`**: shared values.\n", "The shared mechanisms.\n")
    write(
        repository / structure.PAGE,
        moved.replace("The capabilities.\n", "The capabilities.\n\n- **`core/`**: shared values.\n"),
    )
    stale = structure.check(repository)

    assert reworded == []
    assert stale == [
        f"{diagram} is not the drawing of {structure.PAGE}; run: {structure.COMMAND}"
        for diagram in structure.DIAGRAMS.values()
    ]

    assert run_check(structure, repository, "--write").returncode == 0
    fixed = {path: (repository / path).read_bytes() for path in structure.DIAGRAMS.values()}
    assert run_check(structure, repository, "--write").returncode == 0
    assert structure.check(repository) == []
    assert all((repository / path).read_bytes() == data for path, data in fixed.items())


@pytest.mark.integration
def test_malformed_pages_never_replace_working_diagrams(structure: ModuleType, repository: Path) -> None:
    with pytest.raises(structure.PageFormatError, match="must have the headings ### Entry, ### Control"):
        structure.read_structure(PAGE.replace("### Control\n", ""))
    with pytest.raises(structure.PageFormatError, match="write a package as"):
        structure.read_structure(PAGE.replace("- **`api/`**:", "- `api/`:"))

    before = {path: (repository / path).read_bytes() for path in structure.DIAGRAMS.values()}
    for text in (PAGE.replace("### Control\n", ""), PAGE.replace("- **`api/`**:", "- `api/`:")):
        write(repository / structure.PAGE, text)
        result = run_check(structure, repository, "--write")
        assert result.returncode == 1 and result.stderr.strip() == structure.check(repository)[0]
        assert all((repository / path).read_bytes() == data for path, data in before.items())


#: Protocol modules that declare all queues consumed by the corresponding service.
QUEUE_CONTRACT_MODULES = {
    "inference": "reef/core/work/inference.py",
    "training": "reef/core/work/training.py",
    "evaluation": "reef/core/work/evaluation.py",
}
#: The module of each role that every serving engine under ``reef/inference/engines/`` has.
ENGINE_ROLES = {"chat", "config", "engine", "launch", "process", "service", "worker"}

#: The modules that every weight-training backend has, each with the same name (RFC #1867).
WEIGHT_BACKEND_ROLES = {
    "checkpoints",
    "component",
    "facts",
    "launch",
    "objectives",
    "parameters",
    "preparation",
    "rollouts",
    "schedule",
    "settings",
}


def package_names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir() if (path / "__init__.py").is_file()}


@pytest.mark.integration
def test_service_contracts_match_the_runtime_catalog_without_duplicate_queue_names() -> None:
    from reef.core.work.catalog import QUEUES

    assert len({queue.name for queue in QUEUES}) == len(QUEUES)
    for service, path in QUEUE_CONTRACT_MODULES.items():
        tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
        defined = {
            target.id
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "QueueContract"
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Name)
        }
        module = importlib.import_module(path.removesuffix(".py").replace("/", "."))
        queues = {getattr(module, name).name: getattr(module, name) for name in defined}
        expected = {queue.name: queue for queue in QUEUES if service in queue.consumers}
        assert len(defined) == len(queues)
        assert queues.keys() == expected.keys(), service
        assert all(queues[name] is contract for name, contract in expected.items()), service


@pytest.mark.property
def test_sql_stores_engines_and_training_backends_resolve_each_declared_role() -> None:
    storage = REPO_ROOT / "reef/storage"
    stores = package_names(storage) - {"sql"}
    assert package_names(storage / "sql") == stores
    requirements = {storage / "sql": stores}
    for engine in ("sglang", "vllm"):
        requirements[REPO_ROOT / "reef/inference/engines" / engine] = ENGINE_ROLES
    for backend in ("slime_backend", "tinker_backend"):
        requirements[REPO_ROOT / "reef/train" / backend] = WEIGHT_BACKEND_ROLES
    for directory, roles in requirements.items():
        for role in roles:
            files = [directory / f"{role}.py", directory / role / "__init__.py"]
            candidates = [path for path in files if path.is_file()]
            assert len(candidates) == 1, (directory, role)
            if directory.parent.name == "engines":
                assert candidates == files[:1]
            found = PathFinder.find_spec(role, [str(directory)])
            assert found is not None and found.origin == str(candidates[0])

"""``reef/README.md`` maps every package of ``reef/``, and its diagram is the drawing of its table.

Parts of the same kind keep the same layout: each queue service, each SQL store, each serving engine and each
weight-training backend.
"""

import ast
import importlib
import shutil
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


@pytest.mark.unit
def test_the_page_and_the_diagrams_agree_with_the_code(structure: ModuleType) -> None:
    assert structure.check(REPO_ROOT) == []


@pytest.mark.unit
def test_a_tree_that_agrees_with_its_page_passes(structure: ModuleType, repository: Path) -> None:
    assert structure.check(repository) == []


@pytest.mark.unit
def test_each_disagreement_with_the_code_is_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / "reef/execution/__init__.py", '"""Workers."""\n')
    shutil.rmtree(repository / "reef/api/routes")
    write(repository / "reef/api/pages/__init__.py", "")
    write(repository / "reef/core/upward.py", "def load():\n    from reef.api import pages\n")
    write(repository / "reef/core/facade.py", "from reef import Scenario\nimport recipes.sao\n")

    errors = structure.check(repository)

    assert errors == [
        f"reef/execution/ is missing from {structure.PAGE}",
        f"{structure.PAGE} is missing reef/api/pages/",
        f"{structure.PAGE} names reef/api/routes/, which is not a subpackage",
        "reef/api/pages/__init__.py has no docstring: give the package's responsibility and contract",
        "reef/core/facade.py imports reef.Scenario: import the owning module, not the reef facade or the CLI",
        "reef/core/facade.py imports recipes.sao: reef never imports a method or an example",
        "reef/core/upward.py imports reef.api.pages: core (Foundation) imports from api (Entry), a higher layer",
    ]


@pytest.mark.unit
def test_a_stale_diagram_is_reported(structure: ModuleType, repository: Path) -> None:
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


@pytest.mark.unit
def test_a_page_with_a_missing_layer_or_a_malformed_line_is_refused(structure: ModuleType) -> None:
    with pytest.raises(structure.PageFormatError, match="must have the headings ### Entry, ### Control"):
        structure.read_structure(PAGE.replace("### Control\n", ""))
    with pytest.raises(structure.PageFormatError, match="write a package as"):
        structure.read_structure(PAGE.replace("- **`api/`**:", "- `api/`:"))


#: The modules ``<package>/service/worker.py`` that run queues, each with the service that runs it. The training and
#: evaluation services run every queue that they take there; control runs its samples worker there and its other
#: queues from ``reef/control``.
SERVICE_WORKERS = {
    "reef/samples/service/worker.py": "control",
    "reef/train/service/worker.py": "training",
    "reef/evaluation/service/worker.py": "evaluation",
}
#: The module of each role that every serving engine under ``reef/inference/engines/`` has.
ENGINE_ROLES = {"backend", "chat", "config", "control", "engine", "launch", "process", "service", "worker"}

#: The modules that every weight-training backend has, each with the same name (RFC #1867).
WEIGHT_BACKEND_ROLES = {
    "checkpoints",
    "component",
    "facts",
    "launch",
    "objectives",
    "parameters",
    "rollouts",
    "schedule",
    "signals",
}


def package_names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir() if (path / "__init__.py").is_file()}


@pytest.mark.unit
def test_each_queue_service_defines_the_contracts_of_its_queues_in_its_service_worker() -> None:
    from reef.api.contracts import QUEUES

    for path, service in SERVICE_WORKERS.items():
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
        queues = {getattr(module, name).name for name in defined}
        consumed = {queue.name for queue in QUEUES if service in queue.consumers}
        assert queues and queues <= consumed, path
        assert service == "control" or queues == consumed, path


@pytest.mark.unit
def test_the_sql_package_has_one_subpackage_for_each_store() -> None:
    storage = REPO_ROOT / "reef/storage"
    assert package_names(storage / "sql") == package_names(storage) - {"sql"}


@pytest.mark.unit
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_each_serving_engine_has_a_module_for_each_role(engine: str) -> None:
    modules = {path.stem for path in (REPO_ROOT / "reef/inference/engines" / engine).glob("*.py")}
    assert ENGINE_ROLES - modules == set()


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["slime_backend", "tinker_backend"])
def test_each_weight_backend_has_a_module_for_each_role(backend: str) -> None:
    directory = REPO_ROOT / "reef/train" / backend
    modules = {path.stem for path in directory.glob("*.py")} | package_names(directory)
    assert WEIGHT_BACKEND_ROLES - modules == set()

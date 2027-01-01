"""``reef/README.md`` maps every package of ``reef/``, and its diagram is the drawing of its table.

Parts of the same kind keep the same layout: each queue service, each SQL store, each serving engine and each
weight-training backend.
"""

import ast
import importlib
import re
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


@pytest.mark.acceptance
def test_the_page_and_the_diagrams_agree_with_the_code(structure: ModuleType) -> None:
    assert structure.check(REPO_ROOT) == []


@pytest.mark.integration
def test_a_tree_that_agrees_with_its_page_passes(structure: ModuleType, repository: Path) -> None:
    assert structure.check(repository) == []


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


@pytest.mark.integration
def test_nested_http_adapters_can_import_lower_domains(structure: ModuleType, nested_repository: Path) -> None:
    assert structure.check(nested_repository) == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("control/domain.py", "reef.control.api.routes"),
        ("inference/domain.py", "reef.inference.api.routes"),
        ("control/api/routes.py", "reef.inference.api.routes"),
    ],
)
def test_nested_http_ownership_keeps_reverse_edges_in_the_cycle_graph(
    structure: ModuleType, nested_repository: Path, source: str, target: str
) -> None:
    source_module = "reef." + source.removesuffix(".py").replace("/", ".")
    target_path = nested_repository / (target.replace(".", "/") + ".py")
    target_path.write_text(f"import {source_module}\n")
    assert structure.check(nested_repository) == []
    (nested_repository / "reef" / source).write_text(f"def load():\n    import {target}\n")
    (error,) = (message for message in structure.check(nested_repository) if "dependency cycle" in message)
    assert target in error and source_module in error
    assert ".api" in error


@pytest.mark.integration
def test_nested_http_adapter_labels_fit_their_diagram_boxes(structure: ModuleType, nested_repository: Path) -> None:
    page = structure.read_structure((nested_repository / structure.PAGE).read_text())
    for theme in structure.DIAGRAMS:
        drawing = structure.render(page, theme)
        assert drawing.count("api/ (Entry)</text>") == 2
        widths = re.findall(r'<rect x="\d+" y="\d+" width="(\d+)" height="\d+" rx="6"', drawing)
        assert widths
        label_width = round(len("api/ (Entry)") * structure.PART_SIZE * structure.GLYPH_WIDTH + 28)
        assert min(map(int, widths)) >= label_width


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source", "statement", "owner", "adapter"),
    [
        ("control/domain.py", "from .api import routes", "control", "control.api"),
        ("inference/domain.py", "from .api import routes", "inference", "inference.api"),
        ("control/domain.py", "from reef.inference.api import routes", "control", "inference.api"),
        ("routing/domain.py", "from reef.inference import api", "routing", "inference.api"),
        ("control/api_helpers.py", "from reef.control.api import routes", "control", "control.api"),
    ],
)
def test_domain_imports_of_nested_http_adapters_remain_upward(
    structure: ModuleType, nested_repository: Path, source: str, statement: str, owner: str, adapter: str
) -> None:
    write(nested_repository / "reef" / source, "def load():\n    " + statement + "\n")
    errors = structure.check(nested_repository)
    assert any(
        f"reef/{source} imports " in error
        and f": {owner} (" in error
        and f"{adapter} (Entry), a higher layer" in error
        for error in errors
    )


@pytest.mark.integration
def test_each_disagreement_with_the_code_is_reported(structure: ModuleType, repository: Path) -> None:
    write(repository / "reef/__init__.py", '"""Reef."""\ndef load():\n    import recipes.sao\n')
    write(repository / "reef/execution/__init__.py", '"""Workers."""\n')
    shutil.rmtree(repository / "reef/api/routes")
    write(repository / "reef/api/pages/__init__.py", "")
    write(repository / "reef/core/upward.py", "def load():\n    from reef.api import pages\n")
    write(repository / "reef/core/facade.py", "from reef import Scenario\nimport recipes.sao\n")

    errors = structure.check(repository)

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


@pytest.mark.integration
def test_a_page_with_a_missing_layer_or_a_malformed_line_is_refused(structure: ModuleType) -> None:
    with pytest.raises(structure.PageFormatError, match="must have the headings ### Entry, ### Control"):
        structure.read_structure(PAGE.replace("### Control\n", ""))
    with pytest.raises(structure.PageFormatError, match="write a package as"):
        structure.read_structure(PAGE.replace("- **`api/`**:", "- `api/`:"))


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


@pytest.mark.acceptance
def test_each_service_declares_its_queues_in_the_designated_contract_module() -> None:
    from reef.core.work.catalog import QUEUES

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
        assert queues.keys() == expected.keys(), service
        assert all(queues[name] is contract for name, contract in expected.items()), service


@pytest.mark.acceptance
def test_the_sql_package_has_one_subpackage_for_each_store() -> None:
    storage = REPO_ROOT / "reef/storage"
    assert package_names(storage / "sql") == package_names(storage) - {"sql"}


@pytest.mark.acceptance
@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_each_serving_engine_has_a_module_for_each_role(engine: str) -> None:
    modules = {path.stem for path in (REPO_ROOT / "reef/inference/engines" / engine).glob("*.py")}
    assert ENGINE_ROLES - modules == set()


@pytest.mark.acceptance
@pytest.mark.parametrize("backend", ["slime_backend", "tinker_backend"])
def test_each_weight_backend_has_a_module_for_each_role(backend: str) -> None:
    directory = REPO_ROOT / "reef/train" / backend
    modules = {path.stem for path in directory.glob("*.py")} | package_names(directory)
    assert WEIGHT_BACKEND_ROLES - modules == set()

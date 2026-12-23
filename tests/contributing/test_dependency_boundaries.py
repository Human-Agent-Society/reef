from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_isolated_import(code: str) -> None:
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        text=True,
        capture_output=True,
    )


def _imported_modules(tree: ast.AST, *, package: str = "", module_scope_only: bool = False) -> list[str]:
    """Absolute module targets of every import statement in *tree*.

    A full AST walk over Import/ImportFrom nodes: a module path in a comment
    or docstring cannot false-fail, and an aliased import cannot slip.
    ``from pkg import name`` contributes ``pkg.name`` so submodule imports
    (``from reef.train import slime``) are caught too. Relative imports are
    resolved against *package* (the dotted package containing the module).

    With ``module_scope_only`` imports inside function bodies are excluded —
    that is the lazy-import escape hatch the layering rules allow. Class
    bodies and conditional blocks still execute at import time and count.
    """
    targets: list[str] = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if module_scope_only and isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                continue
            if isinstance(child, ast.Import):
                targets.extend(alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    parts = package.split(".")
                    base = ".".join(parts[: len(parts) - child.level + 1])
                    module = f"{base}.{child.module}" if child.module else base
                else:
                    module = child.module or ""
                targets.extend(f"{module}.{alias.name}" for alias in child.names)
            visit(child)

    visit(tree)
    return targets


def _imports_of(targets: list[str], forbidden_prefix: str) -> list[str]:
    return [target for target in targets if target == forbidden_prefix or target.startswith(forbidden_prefix + ".")]


METHOD_PACKAGES = ("harness_evolve", "openclawrl", "sao", "tttd")


def test_control_services_do_not_import_the_dispatcher() -> None:
    """Only assembly and public entry points need the dispatcher to construct these services."""
    control = REPO_ROOT / "reef/control"
    paths = [
        *(control / name for name in ("artifacts.py", "candidates.py", "serving.py")),
        *control.glob("dispatcher_*.py"),
        *control.glob("evaluation_*.py"),
        control / "data_access.py",
        REPO_ROOT / "reef/data/worker.py",
        control / "operations/samples.py",
        control / "operations/sample_processing.py",
        control / "operations/recipe_rounds.py",
        control / "operations/data.py",
        control / "operations/data_sets.py",
        control / "operations/data_tasks.py",
        control / "api/routes/samples.py",
        *(control / "evaluations").glob("*.py"),
    ]
    for directory in ("scenario", "trainers", "workers"):
        paths.extend((control / directory).rglob("*.py"))
    for path in paths:
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imports = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        assert not _imports_of(imports, "reef.control.dispatcher"), path
        assert not _imports_of(imports, "reef.control.assembly"), path


@pytest.mark.parametrize(
    ("operation", "orchestrator"),
    [
        ("control.scenario.registration", "control.scenario.factory"),
        ("control.scenario.factory_recovery", "control.scenario.factory"),
        ("control.trainers.sample_selection", "control.trainers.pipeline"),
        ("control.trainers.pipeline_job_data", "control.trainers.pipeline"),
        ("evaluation.service.rollout_results", "evaluation.service.worker"),
        ("control.scenario.artifact_changes", "control.scenario.training_commits"),
        ("control.evaluation_reads", "control.scenario"),
        ("control.evaluations.artifact_evaluations", "control.dispatcher"),
        ("control.evaluation_reads_calls", "control.scenario"),
        ("control.evaluation_reads", "control.evaluations.results"),
        ("control.evaluation_reads_calls", "control.evaluations.results"),
        ("control.evaluations.settlement", "control.evaluations.results"),
        ("control.evaluations.retries", "control.evaluations.artifact_evaluations"),
        ("storage.data.item_writes", "storage.data.store"),
        ("storage.sql.coordination.work_queue", "storage.sql.coordination.request_receipts"),
    ],
)
def test_operations_do_not_import_their_orchestrator(operation: str, orchestrator: str) -> None:
    path = (REPO_ROOT / "reef").joinpath(*operation.split(".")).with_suffix(".py")
    package = "reef." + operation.rpartition(".")[0]
    imports = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
    assert not _imports_of(imports, "reef." + orchestrator)


def test_routing_never_imports_the_entry_layer() -> None:
    # Service HTTP adapters and process assembly import routing; routing uses only model-level inference.
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "reef" / "routing").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        offenders.extend(
            f"{path.relative_to(REPO_ROOT)} -> {target}"
            for layer in ("reef.deploy", "reef.data", "reef.control.api", "reef.inference.api")
            for target in _imports_of(imported, layer)
        )
    assert offenders == []


def control_import_violations(root: Path) -> list[str]:
    """Control domain code cannot depend on HTTP, and only operations and API routes may call operations."""
    control = root / "reef" / "control"
    errors: list[str] = []
    for path in sorted(control.rglob("*.py")):
        if control / "api" in path.parents:
            continue
        package = ".".join(path.parent.relative_to(root).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        forbidden = [
            "reef.deploy",
            "reef.data",
            "reef.control.api",
            "reef.inference.api",
            "aiohttp",
        ]
        if control / "operations" not in path.parents:
            forbidden.append("reef.control.operations")
        if control / "operations" not in path.parents and control / "evaluations" not in path.parents:
            forbidden.append("reef.control.evaluations")
        errors.extend(
            f"{path.relative_to(root)} -> {target}" for prefix in forbidden for target in _imports_of(imported, prefix)
        )
    return errors


def test_control_never_imports_the_entry_layer_or_aiohttp() -> None:
    assert control_import_violations(REPO_ROOT) == []


def test_control_http_exception_covers_only_the_api_subtree(tmp_path: Path) -> None:
    sources = {
        "control/api/routes.py": "from aiohttp import web\nfrom reef.control.operations import scenarios\n",
        "control/operations/scenarios.py": "from reef.control.operations import records\n",
        "control/scenario/http.py": "from aiohttp import web\nfrom ..api import routes\n",
        "control/workers/updates.py": "from reef.control.operations import records\n",
        "control/api_helpers.py": "from aiohttp import web\n",
    }
    for relative, code in sources.items():
        path = tmp_path / "reef" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)
    assert control_import_violations(tmp_path) == [
        "reef/control/api_helpers.py -> aiohttp.web",
        "reef/control/scenario/http.py -> reef.control.api.routes",
        "reef/control/scenario/http.py -> aiohttp.web",
        "reef/control/workers/updates.py -> reef.control.operations.records",
    ]


def test_scenario_domain_does_not_depend_on_recipes() -> None:
    module = importlib.import_module("reef.control.scenario.scenario")
    tree = ast.parse(inspect.getsource(module))

    imported = _imported_modules(tree, package="reef.control.scenario")
    for method in METHOD_PACKAGES:
        assert _imports_of(imported, f"reef.{method}") == []


def test_core_package_does_not_depend_on_artifacts() -> None:
    # The pure identity types (SnapshotRef and friends) live in reef.core;
    # reef.artifact builds on them, never the other way around.

    for name in (
        "reef.core",
        "reef.core.records_types",
        "reef.core.snapshot",
        "reef.core.errors",
    ):
        module = importlib.import_module(name)
        tree = ast.parse(inspect.getsource(module))
        imported = _imported_modules(tree, package="reef.core")
        assert _imports_of(imported, "reef.artifact") == [], name


def test_harbor_task_values_and_validation_do_not_depend_on_harness() -> None:
    for module_name in ("reef.core.tasks.harbor", "reef.samples.generator.harbor"):
        module = importlib.import_module(module_name)
        imported = _imported_modules(ast.parse(inspect.getsource(module)), package=module_name.rpartition(".")[0])
        assert _imports_of(imported, "reef.harness") == [], module_name


def test_artifact_repository_does_not_depend_on_scenario_or_trainer() -> None:
    module = importlib.import_module("reef.artifact.repository")
    tree = ast.parse(inspect.getsource(module))

    imported = _imported_modules(tree, package="reef.artifact")
    assert _imports_of(imported, "reef.control.scenario") == []
    assert _imports_of(imported, "reef.train") == []


def test_record_contracts_and_retention_policy_do_not_import_database_adapters() -> None:
    module = importlib.import_module("reef.storage.scenario.records")
    tree = ast.parse(inspect.getsource(module))

    imported = _imported_modules(tree, package="reef.storage.scenario")
    for dependency in (
        "reef.control.scenario",
        "reef.train",
        "reef.storage",
        "reef.artifact",
        "sqlite3",
        "sqlalchemy",
    ):
        assert _imports_of(imported, dependency) == []


def test_importing_record_contracts_does_not_load_database_adapters() -> None:
    _assert_isolated_import(
        "import sys; from reef.storage.scenario.records import RecordStore; "
        "from reef.storage.scenario.store import ScenarioStorage, ScenarioStore; "
        "assert not [name for name in sys.modules if name.startswith("
        "('sqlalchemy', 'psycopg', 'sqlite3', 'reef.storage.sql.scenario.sqlite', "
        "'reef.storage.sql.scenario.postgres', 'reef.storage.sql.scenario.database'))]; "
        "from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage; "
        "from reef.storage.sql.scenario.postgres import PostgresScenarioStorage; "
        "assert issubclass(SQLiteScenarioStorage, ScenarioStorage); "
        "assert issubclass(PostgresScenarioStorage, ScenarioStorage)"
    )


def test_sql_record_implementations_do_not_depend_on_scenario_or_training() -> None:
    for module_name in ("reef.storage.sql.scenario.database", "reef.storage.sql.scenario.sqlite"):
        module = importlib.import_module(module_name)
        tree = ast.parse(inspect.getsource(module))

        imported = _imported_modules(tree, package="reef.storage.sql")
        assert _imports_of(imported, "reef.control.scenario") == [], module_name
        assert _imports_of(imported, "reef.train") == [], module_name


def test_only_database_adapters_manage_sql_transactions() -> None:
    """Shared operations use the connection and transaction supplied by their database."""
    root = REPO_ROOT / "reef/storage/sql"
    adapters = {"coordination/database.py", "data/store.py", "scenario/postgres.py", "scenario/sqlite.py"}
    for path in root.rglob("*.py"):
        if path.relative_to(root).as_posix() in adapters:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        assert not _imports_of(_imported_modules(tree, package=package), "sqlalchemy.create_engine"), path
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {
                    "begin",
                    "begin_nested",
                    "commit",
                    "rollback",
                    "create_engine",
                }, f"{path}:{node.lineno} manages a transaction outside its database adapter"


def test_shared_sql_operations_do_not_select_sqlite() -> None:
    for module_name in (
        "reef.storage.sql.tables",
        "reef.storage.sql.data.trajectory_nodes",
        "reef.storage.sql.scenario.database",
    ):
        module = importlib.import_module(module_name)
        imported = _imported_modules(ast.parse(inspect.getsource(module)), package="reef.storage.sql")
        for dependency in ("reef.storage.sql.scenario.sqlite", "sqlite3", "sqlalchemy.dialects.sqlite"):
            assert _imports_of(imported, dependency) == [], module_name


def test_dispatcher_does_not_select_a_record_backend() -> None:
    module = importlib.import_module("reef.control.dispatcher")
    control = REPO_ROOT / "reef/control"
    # The dispatcher and its workers; ``reef/control/scenario`` has its own storage rules below.
    imported = [
        target
        for path in sorted([*control.glob("*.py"), *(control / "workers").glob("*.py")])
        for target in _imported_modules(
            ast.parse(path.read_text(encoding="utf-8")), package=".".join(path.parent.relative_to(REPO_ROOT).parts)
        )
    ]
    assert all(
        any(
            target == contract or target.startswith(contract + ".")
            for contract in (
                "reef.storage.data.artifact_items",
                "reef.storage.data.item_kinds",
                "reef.storage.scenario.evaluations",
                "reef.storage.coordination.control_lease",
                "reef.storage.coordination.store",
                "reef.storage.data.store",
                "reef.storage.data.task_collections",
                "reef.storage.data.items",
                "reef.storage.data.metadata",
                "reef.storage.data.queries",
                "reef.storage.data.sets",
                "reef.storage.data.sync",
                "reef.storage.data.job_data",
                "reef.storage.scenario.record_items",
                "reef.storage.scenario.records",
                "reef.storage.scenario.samples",
                "reef.storage.coordination.served_models",
                "reef.storage.scenario.store",
                "reef.storage.data.tasks",
                "reef.storage.coordination.work_queue",
            )
        )
        for target in _imports_of(imported, "reef.storage")
    )
    for dependency in ("sqlite3", "sqlalchemy", "psycopg"):
        assert _imports_of(imported, dependency) == []

    assembly = importlib.import_module("reef.control.assembly")
    parameter = inspect.signature(assembly.assemble_dispatcher).parameters["scenario_storage"]
    assert parameter.default is inspect.Parameter.empty
    dependencies = _imported_modules(ast.parse(inspect.getsource(module)), package="reef.control")
    assert not _imports_of(dependencies, "reef.control.assembly")


def test_http_app_requires_dispatcher_without_selecting_storage() -> None:
    module = importlib.import_module("reef.control.api.app")
    imported = _imported_modules(ast.parse(inspect.getsource(module)), package="reef.control.api")
    assert all(
        target == "reef.storage.scenario.records" or target.startswith("reef.storage.scenario.records.")
        for target in _imports_of(imported, "reef.storage")
    )
    assert _imports_of(imported, "reef.control.assembly.assemble_dispatcher") == []
    assert _imports_of(imported, "reef.deploy.server.startup") == []
    assert inspect.signature(module.create_app).parameters["dispatcher"].default is inspect.Parameter.empty


def test_implementation_modules_export_only_their_own_names() -> None:
    # Only the public catalogs collect names for callers outside Reef.
    root = REPO_ROOT / "reef"
    forwarded = []
    for path in root.rglob("*.py"):
        if path.parent == root / "plugins" or (
            path.name == "__init__.py" and path.relative_to(root).parts[0] in {"assembly", "protocol", "testing"}
        ):
            continue
        source = path.read_text(encoding="utf-8")
        if path.name != "__init__.py" and "__all__" not in unicodedata.normalize("NFKC", source):
            continue
        imported = set()
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("reef.")):
                imported.update(alias.asname or alias.name for alias in node.names)
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
            ):
                for name in ast.literal_eval(node.value):
                    if name in imported:
                        forwarded.append(f"{path.relative_to(root)} exports {name}")
        if path.name == "__init__.py":
            used = {
                node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            }
            for name in sorted(imported - used):
                forwarded.append(f"{path.relative_to(root)} imports unused {name}")
    assert not forwarded


def test_scenario_storage_contract_and_state_have_only_domain_dependencies() -> None:
    allowed_domains = {
        "reef.storage.scenario.commits": ("reef.core", "reef.protocol.base"),
        "reef.storage.data.tasks": ("reef.core", "reef.protocol.base", "reef.protocol.samples"),
        "reef.storage.durable_files": (),
        "reef.storage.data.segments": ("reef.core", "reef.protocol.base", "reef.storage.durable_files"),
        "reef.storage.scenario.samples": (
            "reef.core",
            "reef.protocol.samples",
            "reef.storage.data.items",
            "reef.storage.data.queries",
            "reef.storage.data.store",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.item_kinds": (
            "reef.core",
            "reef.protocol.base",
            "reef.protocol.records",
            "reef.protocol.samples",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.job_data": (
            "reef.core",
            "reef.protocol.samples",
            "reef.protocol.training.job_data",
            "reef.protocol.training.modalities",
        ),
        "reef.storage.data.training_job": (
            "reef.protocol.samples.SampleKind",
            "reef.protocol.training.job_data",
            "reef.core.training_request.SourceCounts",
            "reef.core.work.jobs",
            "reef.storage.data.job_data",
        ),
        "reef.storage.data.items": (
            "reef.core",
            "reef.core.work.data",
            "reef.protocol.base",
            "reef.storage.data.item_kinds",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.sets": ("reef.core", "reef.protocol.base", "reef.storage.data.tasks"),
        "reef.storage.data.metadata": (
            "reef.core",
            "reef.core.work.data.check_owner",
            "reef.protocol.base",
            "reef.storage.data.item_kinds",
            "reef.storage.data.sets",
            "reef.storage.data.task_collections",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.queries": (
            "reef.core",
            "reef.core.work.data",
            "reef.protocol.records",
            "reef.storage.data.sets",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.job_directories": (
            "reef.core",
            "reef.core.work.jobs",
            "reef.protocol.training.job_data",
            "reef.storage.data.job_data",
            "reef.storage.data.segments",
            "reef.storage.data.tasks",
            "reef.storage.data.training_job",
        ),
        "reef.storage.data.deleted_items": ("reef.core.work.data", "reef.storage.data.items"),
        "reef.storage.data.item_uses": ("reef.core.work.data", "reef.storage.data.items"),
        "reef.storage.data.call_totals": ("reef.storage.data.metadata",),
        "reef.storage.data.record_retention": ("reef.core.records_types",),
        "reef.storage.data.store": (
            "reef.core",
            "reef.protocol.samples",
            "reef.storage.data.call_totals",
            "reef.storage.data.deleted_items",
            "reef.storage.data.item_kinds",
            "reef.storage.data.item_uses",
            "reef.storage.data.items",
            "reef.storage.data.job_directories",
            "reef.storage.data.metadata",
            "reef.storage.data.queries",
            "reef.storage.data.record_retention",
            "reef.storage.data.sets",
            "reef.storage.data.task_collections",
            "reef.storage.data.tasks",
        ),
        "reef.storage.data.task_collections": ("reef.core",),
        "reef.storage.scenario.evaluations": ("reef.core", "reef.protocol.base"),
        "reef.storage.scenario.store": (
            "reef.core",
            "reef.protocol.base",
            "reef.storage.data.store",
            "reef.storage.data.tasks",
            "reef.storage.scenario.commits",
            "reef.storage.scenario.evaluations",
            "reef.storage.scenario.observer",
            "reef.storage.scenario.records",
            "reef.storage.scenario.samples",
        ),
    }
    for module_name, allowed in allowed_domains.items():
        module = importlib.import_module(module_name)
        tree = ast.parse(inspect.getsource(module))
        imported = _imported_modules(tree, package=module_name.rpartition(".")[0])
        for dependency in imported:
            assert dependency.partition(".")[0] in sys.stdlib_module_names or any(
                dependency == domain or dependency.startswith(domain + ".") for domain in allowed
            ), f"{module_name} imports {dependency}"


def test_scenario_state_enters_only_through_injected_storage() -> None:
    for path in sorted((REPO_ROOT / "reef/control/scenario").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        # Scenario state and served routes enter through injected storage readers. The data store of the job data
        # directories, the queue of the samples service and the data service's reads are injected too: the process
        # gives them in its ``LiveObjects``.
        storage_imports = set(_imports_of(imported, "reef.storage")) - set(
            _imports_of(imported, "reef.storage.scenario.records")
            + _imports_of(imported, "reef.storage.scenario.store")
            + _imports_of(imported, "reef.storage.scenario.commits")
            + [
                "reef.storage.coordination.served_models.ServedModels",
                "reef.storage.data.store.DataStore",
                "reef.storage.coordination.work_queue.WorkQueue",
                "reef.storage.scenario.data_service.DataServiceReads",
            ]
        )
        assert storage_imports == set(), str(path.relative_to(REPO_ROOT))
        for dependency in ("sqlite3", "sqlalchemy"):
            assert _imports_of(imported, dependency) == [], str(path.relative_to(REPO_ROOT))


def test_backend_agnostic_core_never_imports_slime_backend_at_module_scope() -> None:
    # The most-repeated layering rule: Reef's backend-agnostic core talks to
    # training through the abstract reef.train surface (types, trainer,
    # processors) and to the concrete runtime only through the runtime
    # registry / named Ray actors — it never imports reef.train.slime or
    # reef.train.slime_backend at module scope. A lazy import inside a
    # function (an adapter reaching for the backend it was configured with)
    # is the allowed escape hatch. A method package imports the backend only
    # in its ``slime/`` directory, where its algorithm class is.
    core_packages = (
        "reef/core",
        "reef/control",
        "reef/deploy/server",
        "reef/data",
        "reef/inference/api",
        "reef/storage",
        "reef/artifact",
        "reef/execution",
    )
    assert all((REPO_ROOT / package).is_dir() for package in core_packages)
    files = [path for package in core_packages for path in sorted((REPO_ROOT / package).rglob("*.py"))]
    # A method package's public half too; its ``slime`` subpackage is the
    # backend half, imported by the training driver and workers only.
    files += [
        path
        for method in METHOD_PACKAGES
        for path in sorted((REPO_ROOT / "recipes" / method).rglob("*.py"))
        if "slime" not in path.relative_to(REPO_ROOT / "recipes" / method).parts[:-1]
    ]
    files += [REPO_ROOT / "reef" / "__init__.py"]
    assert len(files) > 30, "core package sweep looks wrong"

    offenders: list[str] = []
    for path in files:
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = _imported_modules(tree, package=package, module_scope_only=True)
        for prefix in ("reef.train.slime", "reef.train.slime_backend"):
            offenders.extend(f"{path.relative_to(REPO_ROOT)}: {target}" for target in _imports_of(imported, prefix))
    assert offenders == []


def test_importing_reef_does_not_load_cookbook_or_slime_packages() -> None:
    _assert_isolated_import(
        "import sys; import reef; from reef.core.version import __version__; "
        "assert reef.__version__ == __version__; "
        "assert not [m for m in sys.modules if m == 'recipes' or m.startswith('recipes.')], "
        "[m for m in sys.modules if m == 'recipes' or m.startswith('recipes.')]; "
        "assert not [m for m in sys.modules if m.startswith('reef.train.slime_backend')], "
        "[m for m in sys.modules if m.startswith('reef.train.slime_backend')]"
    )


def test_scenario_factory_imports_without_a_cycle() -> None:
    # The factory bridges the scenario aggregate and the deployment recipe; a fresh
    # interpreter import in either direction must not deadlock on a cycle.
    _assert_isolated_import("from reef.control.scenario.factory import ScenarioFactory; assert ScenarioFactory")
    _assert_isolated_import("import reef; from reef.control.scenario.factory import ScenarioFactory")


def test_checkpoint_storage_import_does_not_require_ray() -> None:
    _assert_isolated_import(
        "import sys; sys.modules['ray'] = None; "
        "from reef.train.slime_backend.reef_adapters.training_job.storage import RetentionSettings; "
        "from reef.inference.engines import recovery; "
        "from reef.train.slime_backend.reef_adapters.training_job import storage"
    )


def test_slime_job_preparation_resolves_tttd_torch_lazily() -> None:
    _assert_isolated_import(
        "import sys; sys.modules['torch'] = None; "
        "from reef.train.slime_backend.preparation import prepare_slime_job; "
        "assert callable(prepare_slime_job)"
    )


def test_harness_training_backend_does_not_require_gpu_dependencies() -> None:
    _assert_isolated_import(
        "import sys; sys.modules['ray'] = None; sys.modules['torch'] = None; "
        "from reef.train.harness_backend.backend import HarnessBackend; "
        "assert HarnessBackend"
    )


def test_public_service_assembly_and_local_execution_do_not_load_cloud_sandbox_providers() -> None:
    _assert_isolated_import(
        "import sys\n"
        "providers = ('reef.execution.sandbox.e2b', 'reef.execution.sandbox.modal')\n"
        "sys.modules.update(dict.fromkeys(providers))\n"
        "from reef.deploy.server.startup import build_dispatcher\n"
        "from reef.execution.sandbox.config import REMOTE_EXECUTORS, build_executor, selects_remote_executor\n"
        "from reef.execution.sandbox.process import LocalExecutor\n"
        "assert set(REMOTE_EXECUTORS) == {'e2b', 'modal'} and selects_remote_executor('e2b')\n"
        "assert isinstance(build_executor({'provider': 'none'}), LocalExecutor)\n"
    )


def test_the_e2b_program_executor_loads_without_the_harbor_trial() -> None:
    # A deployment that runs programs on hosted E2B selects only the executor; trials load the rest on first use.
    _assert_isolated_import(
        "import sys\n"
        "from reef.execution.sandbox.config import REMOTE_EXECUTORS, remote_executor_class\n"
        "from reef.execution.sandbox.e2b.executor import E2BExecutor\n"
        "assert REMOTE_EXECUTORS['e2b'] is E2BExecutor is remote_executor_class('e2b', setting='sandbox')\n"
        "assert 'reef.execution.sandbox.e2b.trial' not in sys.modules\n"
    )


def test_executor_config_and_the_e2b_module_do_not_require_the_e2b_package() -> None:
    # Selecting E2B can read its settings on a base install. Its preflight names the missing SDK.
    _assert_isolated_import(
        "import sys\n"
        "sys.modules['e2b'] = None\n"
        "from reef.execution.sandbox.config import REMOTE_EXECUTORS, build_executor, remote_executor\n"
        "from reef.execution.sandbox.e2b.executor import E2BExecutor\n"
        "from reef.execution.sandbox.e2b.trial import E2BTrialEnvironment\n"
        "from reef.execution.sandbox.process import LocalExecutor, SandboxUnavailableError\n"
        "assert REMOTE_EXECUTORS['e2b'] is E2BExecutor and E2BTrialEnvironment.type() == 'e2b'\n"
        "assert isinstance(build_executor({'provider': 'none'}), LocalExecutor)\n"
        "executor = remote_executor('e2b', {'e2b_template': 'custom'}, {'E2B_API_KEY': 'key'})\n"
        "assert isinstance(executor, E2BExecutor) and executor.template == 'custom'\n"
        "try:\n"
        "    executor.preflight()\n"
        "except SandboxUnavailableError as error:\n"
        "    assert 'reef-infra[e2b]' in str(error), error\n"
        "else:\n"
        "    raise AssertionError('the E2B startup check passed without the e2b package')\n"
    )


def test_executor_config_and_the_modal_executor_do_not_require_the_modal_package() -> None:
    # Only Harbor's factory loads Reef's Modal trial environment, which imports Modal's SDK. The executor config and
    # the provider packages import without any provider SDK; only the Modal startup check names the missing extra.
    _assert_isolated_import(
        "import sys\n"
        "sys.modules.update(dict.fromkeys(('modal', 'e2b')))\n"
        "import reef.execution.sandbox.e2b\n"
        "import reef.execution.sandbox.modal\n"
        "from reef.execution.sandbox.config import REMOTE_EXECUTORS, remote_executor\n"
        "from reef.execution.sandbox.modal.executor import NODE_IMAGE, ModalExecutor, ModalSession\n"
        "from reef.execution.sandbox.process import SandboxUnavailableError\n"
        "assert REMOTE_EXECUTORS['modal'] is ModalExecutor and ModalSession and NODE_IMAGE\n"
        "assert 'reef.execution.sandbox.modal.trial' not in sys.modules\n"
        "executor = remote_executor('modal', {'modal_app': 'custom'}, {})\n"
        "assert isinstance(executor, ModalExecutor) and executor.app_name == 'custom'\n"
        "try:\n"
        "    executor.preflight()\n"
        "except SandboxUnavailableError as error:\n"
        "    assert 'reef-infra[modal]' in str(error), error\n"
        "else:\n"
        "    raise AssertionError('the Modal startup check passed without the modal package')\n"
    )


def test_prepared_images_need_no_provider_or_other_reef_module() -> None:
    # A template can be decoded without any provider or other Reef module.
    descriptor = REPO_ROOT / "reef/core/work/images.py"
    dependencies = _imported_modules(ast.parse(descriptor.read_text(encoding="utf-8")), package="reef.core.work")
    assert all(target.partition(".")[0] in sys.stdlib_module_names for target in dependencies)

    # The runtime also needs Core's JSON reader for task manifests.
    contract = REPO_ROOT / "reef/execution/sandbox/prepared_images.py"
    imported = _imported_modules(ast.parse(contract.read_text(encoding="utf-8")), package="reef.execution.sandbox")
    allowed = ("reef.core.values.strict_json_object", "reef.core.work.images.")
    assert [target for target in imported if target.startswith("reef.") and not target.startswith(allowed)] == []
    assert [target for module in ("aiohttp", "e2b", "harbor") for target in _imports_of(imported, module)] == []


def test_slime_training_component_import_does_not_load_megatron_stack() -> None:
    _assert_isolated_import(
        "import sys, types; "
        "ray = types.ModuleType('ray'); "
        "ray.remote = lambda **kwargs: lambda actor: actor; "
        "sys.modules['ray'] = ray; "
        "from reef.train.slime_backend.runner import SlimeJobRunner; "
        "assert 'reef.train.slime_backend.component' not in sys.modules; "
        "from reef.train.slime_backend.component import SlimeTrainingComponent; "
        "assert SlimeJobRunner and SlimeTrainingComponent; "
        "assert not [name for name in sys.modules if name.startswith(('megatron', 'torch', 'slime.ray'))]"
    )


def test_importing_evaluation_scores_does_not_load_rollout_or_request_code() -> None:
    _assert_isolated_import(
        "import sys; "
        "from reef.core.evaluation.scores import ROLLOUT_FAILURE_CAUSES; "
        "assert 'reef.core.evaluation.requests' not in sys.modules; "
        "assert 'reef.core.evaluation.policy' not in sys.modules; "
        "assert 'reef.core.evaluation.calls' not in sys.modules"
    )


def test_storage_subpackages_import_in_one_direction() -> None:
    # ``sql`` implements the contracts of the other three. ``scenario`` builds on ``data``, and ``data`` on
    # ``coordination``.
    allowed = {
        "coordination": ("reef.storage.coordination",),
        "data": ("reef.storage.coordination", "reef.storage.data", "reef.storage.durable_files"),
        "scenario": ("reef.storage.data", "reef.storage.scenario"),
        "sql": ("reef.storage",),
    }
    for owner, prefixes in allowed.items():
        for path in sorted((REPO_ROOT / "reef" / "storage" / owner).rglob("*.py")):
            package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
            imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
            for target in _imports_of(imported, "reef.storage"):
                assert any(
                    target == prefix or target.startswith(prefix + ".") for prefix in prefixes
                ), f"{path.relative_to(REPO_ROOT)} imports {target}"


def test_protocol_depends_only_on_itself_and_the_standard_library() -> None:
    for path in sorted((REPO_ROOT / "reef/protocol").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        for target in _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package):
            if target.partition(".")[0] in sys.stdlib_module_names:
                continue
            assert target == "reef.protocol" or target.startswith("reef.protocol."), f"{path} imports {target}"


def test_protocol_imports_without_site_packages_or_service_implementations() -> None:
    # Exercise package initializers too. A normal test process already has the server dependencies installed.
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-c",
            (
                "import importlib, pkgutil, reef.protocol, sys; "
                "from reef.protocol.samples import SampleKind, SampleResult, TaskSample, TrajectorySample; "
                "from reef.protocol.samples.generator import TaskGenerationRequest; "
                "from reef.protocol.training import JobData, JobDataKind, JobOutcome, TrainingRequest, trajectories; "
                "from reef.protocol.evaluation import Evaluation, VersionScores; "
                "assert JobDataKind is SampleKind; "
                "job = JobData('demo', request=TrainingRequest('fit', '', '')); "
                "assert JobData.from_dict(job.to_dict()) == job; "
                "modules = pkgutil.walk_packages(reef.protocol.__path__, 'reef.protocol.'); "
                "[importlib.import_module(m.name) for m in modules]; "
                "loaded = {m for m in sys.modules if m.startswith('reef.')}; "
                "assert all(m == 'reef.protocol' or m.startswith('reef.protocol.') for m in loaded), loaded"
            ),
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def test_work_registry_is_independent_of_http_and_service_implementations() -> None:
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-c",
            (
                "import sys; "
                "from reef.core.work.catalog import QUEUES, CONTRACTS; "
                "assert not any(m.startswith('reef.core.http') for m in sys.modules); "
                "from reef.core.http import data, generator, public, records, remote, scenarios; "
                "assert tuple(CONTRACTS.values()) == QUEUES; "
                "assert not set(sys.modules).intersection({'reef.storage', 'reef.data', 'reef.execution', "
                "'reef.control', 'reef.inference', 'reef.samples', 'reef.train', 'reef.evaluation', 'reef.harness', "
                "'reef.observability', 'torch', 'ray', 'sqlalchemy', 'aiohttp', 'harbor'})"
            ),
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def test_core_storage_and_sandbox_only_depend_on_lower_layers() -> None:
    allowed = {
        "core": (
            "reef.core",
            "reef.protocol.evaluation",
            "reef.protocol.reports",
            "reef.protocol.records",
            "reef.protocol.base",
            "reef.protocol.samples",
            "reef.protocol.training",
        ),
        "storage": (
            "reef.core",
            "reef.protocol.base",
            "reef.protocol.records",
            "reef.protocol.samples",
            "reef.protocol.training.job_data",
            "reef.protocol.training.modalities",
            "reef.storage",
        ),
        "execution/sandbox": (
            "reef.core",
            "reef.execution.lifecycle",
            "reef.execution.owner_guard",
            "reef.execution.processes",
            "reef.execution.sandbox",
            "reef.protocol.base",
        ),
    }
    for owner, prefixes in allowed.items():
        for path in sorted((REPO_ROOT / "reef" / owner).rglob("*.py")):
            package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
            for target in _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package):
                if target == "reef" or target.startswith("reef."):
                    assert any(
                        target == prefix or target.startswith(prefix + ".") for prefix in prefixes
                    ), f"{path.relative_to(REPO_ROOT)} imports {target}"


def test_package_scan_includes_relative_local_and_facade_imports() -> None:
    tree = ast.parse(
        "from ...storage.scenario import commits\ndef load():\n    import reef\n    from reef import Scenario\n"
    )
    assert _imported_modules(tree, package="reef.control.scenario") == [
        "reef.storage.scenario.commits",
        "reef",
        "reef.Scenario",
    ]


def test_training_jobs_and_serving_import_require_no_model_framework() -> None:
    _assert_isolated_import(
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron'))); "
        "from reef.train.component import TrainingComponent; "
        "from reef.storage.data.training_job import TrainingJob; "
        "from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime; "
        "from reef.control.trainers.job_loop import JobLoop; "
        "from reef.train.local_jobs import LocalJobComponent"
    )


def test_inference_recovery_requires_no_model_framework() -> None:
    _assert_isolated_import(
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron'))); "
        "from reef.inference.engines.recovery import InferenceControl"
    )


def test_inference_contracts_import_only_lower_contracts_and_no_backend() -> None:
    # Include imports inside functions: delaying an import does not make a
    # contract depend on an integration or on a module above it.
    allowed = {
        "connections.py": (),
        "replicas.py": (),
        "types.py": (),
        "contracts.py": ("reef.inference.connections", "reef.inference.replicas", "reef.inference.types"),
        "engine_contracts.py": ("reef.inference.contracts", "reef.inference.types"),
        "engines/recovery.py": (),
        "residency.py": ("reef.inference.contracts", "reef.inference.engine_contracts", "reef.inference.types"),
        "deployment.py": ("reef.inference.contracts", "reef.inference.engine_contracts", "reef.inference.types"),
        "registry.py": ("reef.inference.contracts", "reef.inference.types"),
        "serving.py": (
            "reef.inference.contracts",
            "reef.inference.engine_contracts",
            "reef.inference.residency",
            "reef.inference.types",
        ),
    }
    for name, prefixes in allowed.items():
        path = REPO_ROOT / "reef/inference" / name
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package="reef.inference")
        for dependency in ("reef.train", "slime", "sglang", "vllm", "megatron"):
            assert _imports_of(imported, dependency) == [], name
        for target in _imports_of(imported, "reef.inference"):
            assert any(target == prefix or target.startswith(prefix + ".") for prefix in prefixes), f"{name}: {target}"


def test_training_contracts_and_executors_never_import_model_backends() -> None:
    paths = [REPO_ROOT / "reef/train/component.py", *sorted((REPO_ROOT / "reef/execution/executor").rglob("*.py"))]
    for path in paths:
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        for dependency in ("reef.inference", "reef.train", "slime", "sglang", "megatron"):
            assert _imports_of(imported, dependency) == [], str(path.relative_to(REPO_ROOT))


def test_inference_backends_never_import_training_implementations() -> None:
    for path in sorted((REPO_ROOT / "reef/inference").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        for dependency in ("reef.train", "slime", "slime_plugins", "megatron"):
            assert _imports_of(imported, dependency) == [], str(path.relative_to(REPO_ROOT))


def test_inference_and_training_contracts_import_without_loading_backends() -> None:
    _assert_isolated_import(
        "import sys; "
        "sys.modules.update(dict.fromkeys(('ray', 'torch', 'slime', 'sglang', 'megatron', 'reef.inference.engines.sglang'))); "
        "import reef.inference; from reef.inference import registry, serving; from reef.train import component; "
        "assert not [name for name in sys.modules "
        "if name.startswith(('reef.inference.engines.sglang.', 'reef.train.slime_backend'))]"
    )


def test_only_the_training_service_builds_a_training_component() -> None:
    """One place builds a weight component and one a harness component, each only for a process that runs the
    training service. Every other process holds the backend's facts and the jobs queue."""
    builders = ("build_training_component", "from_settings")
    built: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "reef").rglob("*.py")):
        if path == REPO_ROOT / "reef/train/component.py":
            continue
        source = path.read_text(encoding="utf-8")
        normalized = unicodedata.normalize("NFKC", source)
        if not any(name in normalized for name in builders):
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            called = node.func
            if isinstance(called, ast.Name) and called.id == "build_training_component":
                built.setdefault(str(path.relative_to(REPO_ROOT)), []).append(called.id)
            if (
                isinstance(called, ast.Attribute)
                and called.attr == "from_settings"
                and isinstance(called.value, ast.Name)
                and called.value.id == "HarnessTrainingComponent"
            ):
                built.setdefault(str(path.relative_to(REPO_ROOT)), []).append(called.attr)
    assert built == {"reef/deploy/server/startup_recipes.py": list(builders)}
    assembly = ast.parse((REPO_ROOT / "reef/deploy/server/startup_recipes.py").read_text(encoding="utf-8"))
    guarded = [
        ast.unparse(node.test)
        for node in ast.walk(assembly)
        if isinstance(node, ast.IfExp)
        and any(name in ast.unparse(node.body) for name in ("build_training_component(", "from_settings("))
    ]
    assert guarded == ["runs_training", "runs_training"]
    # Control's view of a backend holds its facts: it has no component to call.
    from reef.train.service.job_queue import JobQueueComponent

    assert list(inspect.signature(JobQueueComponent).parameters)[:2] == ["facts", "queue"]


def test_training_backends_never_import_inference_implementations() -> None:
    for path in sorted((REPO_ROOT / "reef/train").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        assert _imports_of(imported, "reef.inference") == [], str(path.relative_to(REPO_ROOT))


def test_the_tinker_pieces_that_training_shares_never_import_inference_or_training() -> None:
    # Training imports reef.integration.tinker, so what Tinker's sampler and the inference handlers share, such as the
    # reasoning split, is in reef.core.
    for path in sorted((REPO_ROOT / "reef/integration/tinker").rglob("*.py")):
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        imported = _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package)
        for dependency in ("reef.inference", "reef.train"):
            assert _imports_of(imported, dependency) == [], str(path.relative_to(REPO_ROOT))


def test_task_generation_contracts_do_not_depend_on_their_consumers() -> None:
    # The protocol owns generator inputs. The generated-task recipe owns the generator interface.
    for module_name, package, consumers in (
        (
            "reef.protocol.samples.generator",
            "reef.protocol.samples",
            ("reef.train", "reef.control.recipe", "recipes"),
        ),
        ("reef.samples.generated_tasks.generator", "reef.samples.generated_tasks", ("reef.train", "recipes")),
    ):
        module = importlib.import_module(module_name)
        imported = _imported_modules(ast.parse(inspect.getsource(module)), package=package)
        for dependency in consumers:
            assert _imports_of(imported, dependency) == [], module_name


def test_execution_package_has_no_legacy_entry_points() -> None:
    for name in ("sandbox", "background_jobs.py", "processes.py"):
        assert not (REPO_ROOT / "reef" / name).exists()
    tree = ast.parse((REPO_ROOT / "reef/execution/__init__.py").read_text(encoding="utf-8"))
    assert _imported_modules(tree, package="reef.execution") == []


def test_execution_jobs_depend_only_on_processes_and_lifecycle() -> None:
    # Keep the shared worker independent of the sandbox subsystem.
    tree = ast.parse((REPO_ROOT / "reef/execution/jobs.py").read_text(encoding="utf-8"))
    targets = _imported_modules(tree, package="reef.execution")
    assert all(
        target.split(".")[0] in sys.stdlib_module_names
        or target.startswith(("reef.execution.processes.", "reef.execution.lifecycle."))
        for target in targets
    )


def test_processes_depend_only_on_the_standard_library_lifecycle_and_the_base_error() -> None:
    tree = ast.parse((REPO_ROOT / "reef/execution/processes.py").read_text(encoding="utf-8"))
    imports = _imported_modules(tree, package="reef.execution")
    assert all(
        target.split(".")[0] in sys.stdlib_module_names
        or target.startswith("reef.execution.lifecycle.")
        or target == "reef.core.errors.InternalError"
        for target in imports
    )
    tree = ast.parse((REPO_ROOT / "reef/execution/lifecycle.py").read_text(encoding="utf-8"))
    imports = _imported_modules(tree, package="reef.execution")
    assert all(target.split(".")[0] in sys.stdlib_module_names for target in imports)


def test_record_to_sample_stage_depends_only_on_contracts_below_training() -> None:
    # The trainer and the recipes import the stage, so it never imports them or the generator.
    allowed = (
        "reef.core",
        "reef.execution.jobs",
        "reef.protocol.records",
        "reef.protocol.reports",
        "reef.protocol.samples.Sample",
        "reef.protocol.samples.SampleResult",
        "reef.protocol.samples.SampleStatus",
        "reef.protocol.samples.TaskSample",
        "reef.protocol.samples.TrajectorySample",
        "reef.protocol.training.job_data",
        "reef.samples.context",
        "reef.samples",
    )
    for path in sorted((REPO_ROOT / "reef" / "samples").glob("*.py")):
        if path.name == "context.py":
            # The pipeline context serves both stages; the next test holds its rule.
            continue
        for target in _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package="reef.samples"):
            if target.startswith("reef.samples.generator"):
                raise AssertionError(f"{path.relative_to(REPO_ROOT)} imports the generator: {target}")
            if target == "reef" or target.startswith("reef."):
                assert any(
                    target == prefix or target.startswith(prefix + ".") for prefix in allowed
                ), f"{path.relative_to(REPO_ROOT)} imports {target}"


def test_task_to_job_stage_depends_only_on_contracts_below_training() -> None:
    # The pipeline and the recipes import the stage, so it never imports them.
    allowed = (
        "reef.core",
        "reef.observability",
        "reef.protocol.records",
        "reef.protocol.reports",
        "reef.protocol.samples.SAMPLE_KINDS",
        "reef.protocol.samples.Sample",
        "reef.protocol.samples.SampleKind",
        "reef.protocol.samples.TrajectorySample",
        "reef.protocol.training.job_data",
        "reef.samples.context",
        "reef.samples",
        "reef.storage.scenario.samples",
        "reef.storage.data.tasks",
        "reef.train.jobs",
    )
    paths = [
        *sorted((REPO_ROOT / "reef" / "train" / "jobs").rglob("*.py")),
        REPO_ROOT / "reef" / "samples" / "context.py",
    ]
    for path in paths:
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        for target in _imported_modules(ast.parse(path.read_text(encoding="utf-8")), package=package):
            if target == "reef" or target.startswith("reef."):
                assert any(
                    target == prefix or target.startswith(prefix + ".") for prefix in allowed
                ), f"{path.relative_to(REPO_ROOT)} imports {target}"


def test_a_recipe_declares_configuration_without_loading_or_building_components() -> None:
    # RFC #1390 assigns loading to the recipe loader and construction to the services.
    forbidden = {
        "build",
        "build_trainers",
        "build_pipeline",
        "_build_trainer",
        "from_environment",
        "from_resolved_config",
        "service_config",
        "select_weight_training",
        "resolve_training_component",
        "build_backend",
        "build_evaluator",
        "build_policy",
        "built_fields",
        "config_with_defaults",
    }
    found: set[tuple[str, str, str]] = set()
    paths = [*(REPO_ROOT / "reef" / "control" / "recipe").rglob("*.py"), *(REPO_ROOT / "recipes").rglob("*.py")]
    for path in sorted(paths):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            is_recipe = node.name == "Recipe" or any(
                (base.attr if isinstance(base, ast.Attribute) else base.id).endswith("Recipe")
                for base in node.bases
                if isinstance(base, ast.Attribute | ast.Name)
            )
            for item in node.body:
                if not isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                special = item.name.startswith("__") and item.name.endswith("__")
                if item.name in forbidden or (is_recipe and item.name.startswith("_") and not special):
                    found.add((str(path.relative_to(REPO_ROOT)), node.name, item.name))
    assert not found


#: The classes of the objects that run a harness job: the component, the backend, the evaluator and the policies.
HARNESS_JOB_CLASSES = frozenset(
    {
        "HarnessTrainingComponent",
        "HarnessBackend",
        "HarnessTaskEvaluator",
        "ComparePolicy",
        "FloorPolicy",
        "NoEvaluationPolicy",
    }
)


def test_a_recipe_builds_no_harness_backend_evaluator_or_policy() -> None:
    called: set[str] = set()
    module = ast.parse((REPO_ROOT / "reef" / "control" / "recipe" / "harness.py").read_text(encoding="utf-8"))
    for node in ast.walk(module):
        if isinstance(node, ast.Call):
            function = node.func
            name = (
                function.id
                if isinstance(function, ast.Name)
                else function.attr if isinstance(function, ast.Attribute) else None
            )
            if name in HARNESS_JOB_CLASSES:
                called.add(name)
    assert not called


#: The types of the objects that run, and of the values that are built from a live runtime: a recipe class has no
#: field and no method that holds or returns one (RFC #1390). A name that ends in ``TrainingComponent`` counts too.
LIVE_OBJECT_TYPES = frozenset(
    {
        "InferenceRuntime",
        "TrainingComponent",
        "DataStore",
        "RecordStore",
        "ServedEndpoint",
        "ModelBinding",
        "ModelBindings",
        "HarnessModels",
    }
)

#: The methods that held, swapped or asked a live object on a recipe before RFC #1390 gave the live objects to
#: ``reef.control.scenario.live_objects.LiveObjects``, and the three methods that a recipe may only define as a pure
#: function of its configuration. The deployment declares the components (``scenario_components``), so no recipe
#: defines ``build_components``.
LIVE_OBJECT_METHODS = frozenset(
    {
        "job_components",
        "with_job_components",
        "with_served_endpoint",
        "harness_served_model",
        "harness_models",
        "build_components",
        "default_start",
        "check_root_start",
    }
)

#: ``(file, class, method)`` of each such method that is kept on purpose, with the reason. Each one reads the
#: recipe's configuration fields alone; ``reef.control.scenario.live_objects`` adds what a live object knows.
KEPT_LIVE_OBJECT_METHODS: dict[tuple[str, str, str], str] = {
    ("reef/control/recipe/base.py", "Recipe", "default_start"): (
        "pure configuration: the empty start; a tree recipe overrides it with the seed of its configuration"
    ),
    ("reef/control/recipe/harness.py", "HarnessEvolutionRecipe", "default_start"): (
        "pure configuration: the seed tree that evolution.seed names"
    ),
}


def test_a_recipe_class_holds_and_returns_no_live_object() -> None:
    # A recipe is configuration (RFC #1390): the process holds the runtime, the training components, the stores and
    # the served endpoint in ``reef.control.scenario.live_objects.LiveObjects``. No class of the recipe packages has a field
    # annotation or a method return annotation that names a live object type, and none defines a method that held
    # or asked one, apart from the kept methods.
    def live_names(annotation: ast.expr | None) -> set[str]:
        names: set[str] = set()
        if annotation is None:
            return names
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            annotation = ast.parse(annotation.value, mode="eval").body
        for node in ast.walk(annotation):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
            if name is not None and (name in LIVE_OBJECT_TYPES or name.endswith("TrainingComponent")):
                names.add(name)
        return names

    annotated: set[tuple[str, str, str]] = set()
    methods: set[tuple[str, str, str]] = set()
    paths = [*(REPO_ROOT / "reef" / "control" / "recipe").rglob("*.py"), *(REPO_ROOT / "recipes").rglob("*.py")]
    for path in sorted(paths):
        relative = str(path.relative_to(REPO_ROOT))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if live_names(item.annotation):
                        annotated.add((relative, node.name, item.target.id))
                elif isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    if live_names(item.returns):
                        annotated.add((relative, node.name, item.name))
                    if item.name in LIVE_OBJECT_METHODS:
                        methods.add((relative, node.name, item.name))
    assert not annotated
    assert methods == set(KEPT_LIVE_OBJECT_METHODS)


#: The methods that ``CompositeRecipe`` defines. ``__post_init__`` checks the invariants of the mapping.
COMPOSITE_RECIPE_METHODS = frozenset({"__post_init__"})

#: The members that answered for the recipes of a composite before RFC #1390 made the composite a mapping. No
#: recipe class of ``reef/control/recipe`` defines one: ``reef.control.recipe.composite.component_recipes`` gives the recipes of a
#: deployment, and the owner of each result asks them.
COMPOSITE_FAN_OUT_MEMBERS = frozenset(
    {
        "harness_adapter",
        "scenario_state_dirs",
        "for_record2sample_configs",
        "report_contract",
    }
)


def test_a_composite_recipe_is_a_mapping_of_child_recipes() -> None:
    # A composite computes nothing from its children (RFC #1390): the class defines ``__post_init__`` alone, and
    # no recipe class keeps a member that existed to give a caller the composite's answer.
    fan_out: set[tuple[str, str]] = set()
    composite_methods: set[str] | None = None
    for path in sorted((REPO_ROOT / "reef" / "control" / "recipe").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)}
            fan_out.update((node.name, name) for name in methods & COMPOSITE_FAN_OUT_MEMBERS)
            if node.name == "CompositeRecipe":
                composite_methods = methods
    assert composite_methods == COMPOSITE_RECIPE_METHODS
    assert fan_out == set()


def test_only_configuration_writes_a_default_start() -> None:
    # A new scenario's root comes from configuration (RFC #1390): a recipe's own ``default_start`` or the
    # ``default_start`` of a training backend's facts. No training component, and no other class of ``reef``,
    # defines the method, so no running component makes a root.
    recipes = {("reef/control/recipe/base.py", "Recipe"), ("reef/control/recipe/harness.py", "HarnessEvolutionRecipe")}
    others: list[tuple[str, str]] = []
    for path in sorted((REPO_ROOT / "reef").rglob("*.py")):
        relative = str(path.relative_to(REPO_ROOT))
        source = path.read_text(encoding="utf-8")
        if "default_start" not in unicodedata.normalize("NFKC", source):
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ClassDef):
                continue
            defines = any(isinstance(item, ast.FunctionDef) and item.name == "default_start" for item in node.body)
            if defines and not node.name.endswith("Facts") and (relative, node.name) not in recipes:
                others.append((relative, node.name))
    assert others == []


def test_package_exports_only_the_version_without_loading_services() -> None:
    _assert_isolated_import(
        "import sys; import reef.core.config; "
        "assert not any(name in sys.modules for name in ('reef.control', 'reef.train', 'reef.storage')); "
        "assert reef.__all__ == ['__version__']; assert isinstance(reef.__version__, str); "
        "assert not any(name in sys.modules for name in ('reef.control', 'reef.train', 'reef.storage'))"
    )


@pytest.mark.unit
def test_dispatcher_callers_use_the_owning_services() -> None:
    """Reject removed dispatcher attributes in production and in tests that assemble a real deployment."""
    retired = {"registry", "access", "data_store", "candidates", "errors", "local_workers"}
    violations = []
    for directory in ("reef", "tests", "recipes"):
        for path in (REPO_ROOT / directory).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "dispatcher" not in source or not any(f".{name}" in source for name in retired):
                continue
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.Attribute) or node.attr not in retired:
                    continue
                obj = node.value
                if (isinstance(obj, ast.Name) and obj.id == "dispatcher") or (
                    isinstance(obj, ast.Attribute) and obj.attr == "dispatcher"
                ):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} {ast.unparse(node)}")
    assert not violations, "\n".join(violations)

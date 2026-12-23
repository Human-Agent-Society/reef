from __future__ import annotations

import ast
import builtins
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

import reef
from reef.control.recipe.errors import RecipeConfigError
from reef.core.errors import ConfigError, DeployConfigError, RuntimeConfigError
from reef.core.plugins import PluginConfigError
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import RecordConflictError, RecordStore


@pytest.mark.unit
def test_record_types_live_in_protocol_and_storage() -> None:
    assert tuple(RequestType) == (RequestType.INFERENCE, RequestType.REPORT)
    assert AgentRecord.__module__ == "reef.protocol.records"
    assert RecordStore.__module__ == "reef.storage.scenario.records"
    assert inspect.isabstract(RecordStore)
    assert issubclass(ItemRecordStore, RecordStore)
    assert all(symbol is not None for symbol in (RecordConflictError,))


@pytest.mark.unit
def test_extension_types_are_identical_at_runtime_and_in_author_imports() -> None:
    from reef.core import weight_layout
    from reef.inference import engine_contracts
    from reef.protocol.training import job_data
    from reef.samples import base as stage

    assert engine_contracts.InferenceBackend.__module__ == "reef.inference.engine_contracts"
    assert engine_contracts.WeightFiles is weight_layout.WeightFiles
    assert stage.JobOutcome is job_data.JobOutcome


@pytest.mark.unit
@pytest.mark.parametrize("module", ["reef.headers", "reef.runtime", "reef.wire"])
def test_non_public_modules_are_not_shipped(module: str) -> None:
    assert importlib.util.find_spec(module) is None


@pytest.mark.unit
def test_every_exception_class_derives_from_reef_error_and_ends_in_error() -> None:
    builtin_errors = {
        name for name, value in vars(builtins).items() if isinstance(value, type) and issubclass(value, Exception)
    }
    bases_of: dict[str, set[str]] = {}
    for path in Path(reef.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                bases_of.setdefault(node.name, set()).update(ast.unparse(base).split(".")[-1] for base in node.bases)

    def ancestors(name: str) -> set[str]:
        found = set(bases_of.get(name, ()))
        for base in tuple(found):
            found |= ancestors(base)
        return found

    exception_classes = {name for name in bases_of if ancestors(name) & builtin_errors}
    assert "ReefError" in exception_classes
    assert {name for name in exception_classes if not name.endswith("Error")} == set()
    assert {name for name in exception_classes - {"ReefError"} if "ReefError" not in ancestors(name)} == set()
    # A ``RuntimeError`` is never the caller's fault, so the HTTP layer must not answer it as a refused request.
    runtime_errors = {name for name in exception_classes if "RuntimeError" in ancestors(name)}
    assert {name for name in runtime_errors if "InternalError" not in ancestors(name)} == set()


@pytest.mark.unit
def test_every_configuration_error_is_a_config_error_and_a_value_error() -> None:
    assert issubclass(ConfigError, ReefError) and issubclass(ConfigError, ValueError)
    for error_type in (DeployConfigError, RuntimeConfigError, RecipeConfigError, PluginConfigError):
        assert issubclass(error_type, ConfigError)


@pytest.mark.unit
def test_wire_imports_only_stdlib_and_protocol() -> None:
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-c",
            (
                "import sys, reef.core.http.wire as wire; "
                "loaded = {m for m in sys.modules if m.startswith('reef.')}; "
                "assert loaded <= {'reef.core', 'reef.core.http', 'reef.core.http.wire', "
                "'reef.protocol', 'reef.protocol.base', 'reef.protocol.records'}, loaded; "
                "assert wire.SCENARIO_HEADER == 'x-reef-scenario'"
            ),
        ],
        cwd=Path(reef.__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

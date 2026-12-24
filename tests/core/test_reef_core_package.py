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
from reef.protocol.records import RequestType
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import RecordStore


@pytest.mark.unit
def test_the_record_types_keep_their_stored_values_and_the_record_store_is_an_interface() -> None:
    assert [request_type.value for request_type in RequestType] == ["inference", "report"]
    assert inspect.isabstract(RecordStore) and issubclass(ItemRecordStore, RecordStore)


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
                "'reef.protocol', 'reef.protocol.base', 'reef.protocol.headers', 'reef.protocol.records'}, loaded; "
                "assert wire.SCENARIO_HEADER == 'x-reef-scenario'"
            ),
        ],
        cwd=Path(reef.__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.unit
def test_protocol_headers_import_alone_and_are_reexported_identically() -> None:
    subprocess.run(
        [
            sys.executable,
            "-E",
            "-S",
            "-c",
            (
                "import sys, reef.protocol.headers as headers; "
                "loaded = {m for m in sys.modules if m.startswith('reef.')}; "
                "assert loaded == {'reef.protocol', 'reef.protocol.headers'}, loaded; "
                "request_headers = {"
                "headers.SCENARIO_HEADER: 'demo', "
                "headers.ROLLOUT_HEADER: '1', "
                "headers.PARENT_HEADER: 'record-1', "
                "headers.SESSION_KEY_HEADER: 'session-1', "
                "headers.BINDING_HEADER: 'binding-1', "
                "headers.ATTEMPT_HEADER: 'attempt-1', "
                "headers.SERVED_MODEL_HEADER: 'model-1', "
                "headers.CLIENT_RECORDS_CUT_HEADER: '1', "
                "f'{headers.TAG_HEADER_PREFIX}trial': 't1', "
                "}; "
                "assert request_headers['x-reef-scenario'] == 'demo'; "
                "assert request_headers['x-reef-tag-trial'] == 't1'; "
                "assert headers.ARTIFACT_HEADER == 'x-reef-artifact-id'; "
                "assert headers.RECORD_HEADER == 'x-reef-agent-record-id'"
            ),
        ],
        cwd=Path(reef.__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    from reef.core.http import wire
    from reef.plugins import inference_runtime
    from reef.protocol import headers

    assert set(headers.__all__) <= set(inference_runtime.__all__)
    for name in headers.__all__:
        value = getattr(headers, name)
        assert getattr(wire, name) is value
        assert getattr(inference_runtime, name) is value

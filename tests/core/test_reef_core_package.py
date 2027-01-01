from __future__ import annotations

import ast
import builtins
import inspect
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

import reef
from reef.control.recipe.errors import RecipeConfigError
from reef.core.errors import ConfigError, DeployConfigError, RuntimeConfigError
from reef.core.plugins import PluginConfigError
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.record_items import ItemRecordStore
from reef.storage.scenario.records import RecordStore
from reef.storage.sql.data.store import SQLiteDataStore


@pytest.mark.integration
def test_all_record_types_survive_storage_and_replay(tmp_path: Path) -> None:
    assert inspect.isabstract(RecordStore) and issubclass(ItemRecordStore, RecordStore)
    with closing(LocalTaskFileStore(tmp_path)) as files, closing(SQLiteDataStore(None, files)) as data:
        store = ItemRecordStore(data, "org", "math", data.scenario_generation("org", "math"))
        for i, kind in enumerate(RequestType):
            record = AgentRecord.create(
                agent_record_id=str(i), scenario="math", request_type=kind, created_at=float(i + 1), payload={"i": i}
            )
            assert store.append_result(record).inserted
            assert not store.append_result(record).inserted
        records = store.replay("math")
        assert [r.request_type.value for r in records] == ["inference", "report"]
        assert [r.payload for r in records] == [{"i": 0}, {"i": 1}]


@pytest.mark.acceptance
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

    # Discover new configuration exceptions as well as the public classes imported here.
    config_errors = {name for name in exception_classes if name.endswith("ConfigError")} - {"ConfigError"}
    assert {name for name in config_errors if "ConfigError" not in ancestors(name)} == set()
    assert issubclass(ConfigError, ReefError) and issubclass(ConfigError, ValueError)
    for error_type in (DeployConfigError, RuntimeConfigError, RecipeConfigError, PluginConfigError):
        assert issubclass(error_type, ConfigError)


@pytest.mark.acceptance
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


@pytest.mark.acceptance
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

"""The services reference is the output of its generator, and the contracts cover every service and every queue."""

import ast
import importlib
import json
import re
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest
import yaml

from reef.control.dispatcher import Dispatcher
from reef.core.http.auth import QUEUE_ROUTES
from reef.core.http.resources import RESOURCES
from reef.core.http.web import service_application
from reef.core.messages import EmptyMessage, Message
from reef.core.training_request import TrainingRequest
from reef.core.work import catalog
from reef.core.work.catalog import QUEUES
from reef.core.work.inference import SERVING_KIND
from reef.data.routes import register_internal_routes
from reef.deploy.server.service_contracts import SERVICES
from reef.execution.workers import SERVICE_NAMES
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_API = REPO_ROOT / "docs/reference/data-service-rest"


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
    return importlib.import_module("check_service_reference")


@pytest.mark.integration
def test_service_docs_regenerate_both_files_and_refuse_a_stale_sibling_without_changes(
    reference, monkeypatch, tmp_path, capsys
):
    expected = {name: getattr(reference, name).read_bytes() for name in ("PAGE", "HTTP_ROUTES")}
    monkeypatch.setattr(reference, "ROOT", tmp_path)
    files = {name: tmp_path / getattr(reference, name).name for name in expected}
    for key, path in files.items():
        monkeypatch.setattr(reference, key, path)
    for path in files.values():
        path.write_text("stale")
        before = {f: f.read_bytes() for f in tmp_path.iterdir()}
        monkeypatch.setattr(sys, "argv", ["check_service_reference.py"])
        assert reference.main() == 1
        error = capsys.readouterr().err
        assert path.name in error and reference.COMMAND in error
        assert {f: f.read_bytes() for f in tmp_path.iterdir()} == before
        monkeypatch.setattr(sys, "argv", ["check_service_reference.py", "--write"])
        assert reference.main() == 0
        assert {k: f.read_bytes() for k, f in files.items()} == expected
        monkeypatch.setattr(sys, "argv", ["check_service_reference.py"])
        assert reference.main() == 0


@pytest.mark.property
def test_queue_metadata_precedes_every_item_subsection(reference: ModuleType) -> None:
    for queue in QUEUES:
        plain = reference.queue_section(replace(queue, metadata={}))
        assert "Metadata keys:" not in plain
        headings = [f"``{kind.kind}`` items" for kind in queue.kinds]
        start = plain.index(headings[0])
        assert [line for line in plain if line in headings] == headings
        for metadata in (queue.metadata, {"z_field": "Last key.", "a_field": "First key."}):
            lines = reference.queue_section(replace(queue, metadata=metadata))
            if not metadata:
                assert lines == plain
                continue
            assert lines.count("Metadata keys:") == 1
            assert lines[:start] == plain[:start]
            assert lines[lines.index(headings[0]) :] == plain[start:]
            for key, text in metadata.items():
                entry = f"- ``{key}``: {text}"
                assert lines.count(entry) == 1
                assert lines.index("Metadata keys:") < lines.index(entry) < lines.index(headings[0])


@pytest.mark.integration
def test_every_declared_queue_has_one_registered_service_contract_and_appears_in_both_diagrams():
    assert tuple(service.name for service in SERVICES) == SERVICE_NAMES
    assert len(SERVICE_NAMES) == len(set(SERVICE_NAMES))
    assert tuple(catalog.CONTRACTS) == tuple(queue.name for queue in QUEUES)
    assert all(catalog.CONTRACTS[queue.name] is queue for queue in QUEUES)
    declared = []
    for path in sorted((REPO_ROOT / "reef").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "QueueContract" not in source:
            continue
        for node in ast.parse(source).body:
            if not isinstance(node, ast.Assign | ast.AnnAssign) or not isinstance(node.value, ast.Call):
                continue
            constructor = node.value.func
            if not (
                (isinstance(constructor, ast.Name) and constructor.id == "QueueContract")
                or (isinstance(constructor, ast.Attribute) and constructor.attr == "QueueContract")
            ):
                continue
            assert path.is_relative_to(REPO_ROOT / "reef/core/work"), path
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            assert isinstance(target, ast.Name), path
            module = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            queue = vars(importlib.import_module(module))[target.id]
            assert catalog.CONTRACTS.get(queue.name) is queue, f"{module}.{target.id}"
            declared.append(queue.name)
    assert sorted(declared) == sorted(catalog.CONTRACTS)
    for queue in QUEUES:
        assert set(queue.producers) <= set(SERVICE_NAMES), queue.name
        assert set(queue.consumers) <= set(SERVICE_NAMES), queue.name
    for theme in ("light", "dark"):
        diagram = ElementTree.parse(REPO_ROOT / f"docs/assets/services-{theme}.svg")
        words = " ".join(diagram.getroot().itertext())
        labels = set(re.findall(r"[A-Za-z_-]+", words))
        assert set(declared).union(SERVICE_NAMES) <= labels


@pytest.mark.integration
def test_the_runtime_advertises_each_registered_queue_route_once_and_only_for_declared_operations():
    for queue in QUEUES:
        for kind in queue.kinds:
            for message in (kind.payload, kind.result, kind.progress):
                assert issubclass(message, Message)
                if message not in (EmptyMessage, TrainingRequest):
                    assert message.__module__.startswith("reef.core.work."), (queue.name, kind.kind, message)
        resource = RESOURCES[queue.name]
        if resource.prefix:
            assert not resource.operations
            assert [kind.prefix for kind in queue.kinds] == [resource.prefix]
        else:
            assert sorted(resource.operations.values()) == sorted(kind.kind for kind in queue.kinds)
    operations = [
        (method.upper(), path)
        for spec in (DATA_API / "runtime").glob("*.yaml")
        for path, item in yaml.safe_load(spec.read_text(encoding="utf-8"))["paths"].items()
        for method in item
        if method != "parameters"
    ]
    assert RESOURCES.keys() == {contract.name for contract in QUEUES}
    assert len(set(operations)) == len(operations)
    with closing(SQLiteCoordinationDatabase(None)) as database:
        app = service_application("public")
        register_internal_routes(
            app, SQLWorkQueue(database), "example", {"control": "control-secret"}, dispatcher=Mock(spec=Dispatcher)
        )
        registered = {(route.method, route.resource.canonical) for route in app[QUEUE_ROUTES]}
        assert len(registered) == len(app[QUEUE_ROUTES])
    assert set(operations) == registered


def message_schemas() -> dict[str, dict]:
    return json.loads((DATA_API / "messages.schema.json").read_text(encoding="utf-8"))["$defs"]


def schema_keys(name: str, schemas: dict[str, dict]) -> set[str]:
    """The keys that the schema ``name`` declares, in any of its forms."""
    keys: set[str] = set()
    pending = [schemas[name]]
    while pending:
        schema = pending.pop()
        keys |= schema.get("properties", {}).keys()
        pending += schema.get("oneOf", [])
        if "$ref" in schema:
            pending.append(schemas[schema["$ref"].removeprefix("#/$defs/")])
    return keys


@pytest.mark.integration
def test_every_queue_message_agrees_across_docstrings_schemas_and_submit_and_return_operations(
    reference: ModuleType,
) -> None:
    assert reference.undocumented() == []
    schemas = message_schemas()
    for message in {
        message for queue in QUEUES for kind in queue.kinds for message in (kind.payload, kind.result, kind.progress)
    }:
        # A key in angle brackets stands for any name.
        documented = {key for key, _, _ in reference.json_keys(message) if not key.startswith("<")}
        assert schema_keys(message.__name__, schemas) == documented, message.__name__
    specs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in (DATA_API / "runtime").glob("*.yaml")]
    components = {
        spec["x-reef-resource"]: spec["components"]["schemas"] for spec in specs if "x-reef-resource" in spec
    }
    assert set(components) == {resource.path for resource in RESOURCES.values()}
    for queue in QUEUES:
        resource = RESOURCES[queue.name]
        returned = components[resource.path]["Resource"]["allOf"][1]
        submitted = components[resource.path]["Submit"]
        for kind in queue.kinds:
            payload = kind.payload.__name__
            operation = None if resource.prefix else resource.operation(kind.kind)
            forms = [
                form["properties"]
                for form in returned.get("oneOf", [returned])
                if form["properties"]["operation"].get("const", operation) == operation
            ]
            assert [form[resource.input_field]["$ref"] for form in forms] == [
                f"../messages.schema.json#/$defs/{payload}"
            ], (resource.path, kind.kind)
            forms = [
                form["properties"]
                for form in submitted.get("oneOf", [submitted])
                if form["properties"].get("operation", {}).get("const", operation) == operation
            ]
            # Control adds a serve item through POST /serving/request, which the collection does not accept.
            if kind.kind == SERVING_KIND:
                assert not forms
            else:
                assert schema_keys(payload, schemas) <= set().union(*forms), (resource.path, kind.kind)

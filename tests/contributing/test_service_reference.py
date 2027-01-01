"""The services reference is the output of its generator, and the contracts cover every service and every queue."""

import ast
import importlib
import json
import re
from contextlib import closing
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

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


@pytest.mark.unit
def test_the_page_is_the_generator_output(reference: ModuleType) -> None:
    assert reference.HTTP_ROUTES.read_text(encoding="utf-8") == reference.http_routes(), f"run: {reference.COMMAND}"
    assert reference.PAGE.read_text(encoding="utf-8") == reference.render(), f"run: {reference.COMMAND}"


@pytest.mark.unit
def test_queue_metadata_precedes_every_item_subsection(reference: ModuleType) -> None:
    for queue in QUEUES:
        if queue.metadata:
            lines = reference.queue_section(queue)
            first_kind = min(lines.index(f"``{kind.kind}`` items") for kind in queue.kinds)
            for key, text in queue.metadata.items():
                assert lines.index(f"- ``{key}``: {text}") < first_kind


@pytest.mark.unit
def test_every_message_lists_its_json_keys(reference: ModuleType) -> None:
    assert reference.undocumented() == []


@pytest.mark.unit
def test_there_is_one_contract_for_each_service_in_the_order_of_the_service_names() -> None:
    assert tuple(service.name for service in SERVICES) == SERVICE_NAMES


@pytest.mark.unit
def test_every_queue_contract_in_the_code_is_registered() -> None:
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


@pytest.mark.unit
def test_data_operations_cover_exactly_the_registered_kinds() -> None:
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


@pytest.mark.unit
def test_each_queue_names_real_roles() -> None:
    for queue in QUEUES:
        assert set(queue.producers) <= set(SERVICE_NAMES), queue.name
        assert set(queue.consumers) <= set(SERVICE_NAMES), queue.name


@pytest.mark.unit
def test_the_services_diagram_names_every_queue_and_every_service() -> None:
    """The page shows docs/assets/services-light.svg; a new queue or service is drawn there too
    (docs/assets/render_service_architecture.py)."""
    words = re.sub(r"<[^>]+>", " ", (REPO_ROOT / "docs/assets/services-light.svg").read_text(encoding="utf-8"))
    names = set(re.findall(r"[A-Za-z_-]+", words))
    missing = sorted({queue.name for queue in QUEUES} - names) + sorted(set(SERVICE_NAMES) - names)
    assert missing == [], f"the services diagram does not name {missing}"


@pytest.mark.unit
def test_runtime_openapi_covers_the_exact_authenticated_domain_routes() -> None:
    """Every publicized verb and path has one handler and every internal route has one contract."""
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


@pytest.mark.unit
def test_message_schemas_declare_the_documented_json_keys(reference: ModuleType) -> None:
    schemas = message_schemas()
    for message in {
        message for queue in QUEUES for kind in queue.kinds for message in (kind.payload, kind.result, kind.progress)
    }:
        # A key in angle brackets stands for any name.
        documented = {key for key, _, _ in reference.json_keys(message) if not key.startswith("<")}
        assert schema_keys(message.__name__, schemas) == documented, message.__name__


@pytest.mark.unit
def test_runtime_openapi_submits_and_returns_every_payload_key() -> None:
    schemas = message_schemas()
    specs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in (DATA_API / "runtime").glob("*.yaml")]
    components = {
        spec["x-reef-resource"]: spec["components"]["schemas"] for spec in specs if "x-reef-resource" in spec
    }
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

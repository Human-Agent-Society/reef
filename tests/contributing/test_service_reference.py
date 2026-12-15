"""The services reference is the output of its generator, and the contracts cover every service and every queue."""

import importlib
import re
from contextlib import closing
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import yaml

from reef.control.dispatcher import Dispatcher
from reef.core.http.auth import QUEUE_ROUTES
from reef.core.http.web import service_application
from reef.data.contracts import QUEUES, SERVICES
from reef.data.resources import RESOURCES
from reef.data.routes import register_internal_routes
from reef.execution.workers import SERVICE_NAMES
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

REPO_ROOT = Path(__file__).resolve().parents[2]
#: A module-level queue contract: ``NAME = QueueContract(``.
CONTRACT_DEFINITION = re.compile(r"^(?P<name>[A-Z][A-Z0-9_]*) = QueueContract\(", re.MULTILINE)


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REPO_ROOT / ".github/scripts"))
    return importlib.import_module("check_service_reference")


@pytest.mark.unit
def test_the_page_is_the_generator_output(reference: ModuleType) -> None:
    assert reference.PAGE.read_text(encoding="utf-8") == reference.render(), f"run: {reference.COMMAND}"


@pytest.mark.unit
def test_every_message_lists_its_json_keys(reference: ModuleType) -> None:
    assert reference.undocumented() == []


@pytest.mark.unit
def test_there_is_one_contract_for_each_service_in_the_order_of_the_service_names() -> None:
    assert tuple(service.name for service in SERVICES) == SERVICE_NAMES


@pytest.mark.unit
def test_every_queue_contract_in_the_code_is_registered() -> None:
    registered = {id(queue) for queue in QUEUES}
    unregistered = []
    for path in sorted((REPO_ROOT / "reef").rglob("*.py")):
        for match in CONTRACT_DEFINITION.finditer(path.read_text(encoding="utf-8")):
            module = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            if id(getattr(importlib.import_module(module), match["name"])) not in registered:
                unregistered.append(f"{module}.{match['name']}")
    assert unregistered == [], "add these to reef.data.contracts.QUEUES"


@pytest.mark.unit
def test_queue_names_are_unique_and_each_queue_names_real_services() -> None:
    names = [queue.name for queue in QUEUES]
    assert len(names) == len(set(names))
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
    directory = REPO_ROOT / "docs/reference/data-service-rest/runtime"
    operations = [
        (method.upper(), path)
        for spec in directory.glob("*.yaml")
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

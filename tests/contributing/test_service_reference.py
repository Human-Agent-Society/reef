"""The services reference is the output of its generator, and the contracts cover every service and every queue."""

import importlib
import re
from pathlib import Path
from types import ModuleType

import pytest

from reef.api.contracts import QUEUES, SERVICES
from reef.execution.workers import SERVICE_NAMES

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
    assert unregistered == [], "add these to reef.api.contracts.QUEUES"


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

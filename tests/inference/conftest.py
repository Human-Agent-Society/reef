"""Fixtures that several test modules of this directory share."""

import pytest

from reef.control.workers import serving as serving_worker
from reef.inference import deployment as deployment_module
from reef.inference.remote import engine_group as engine_group_module
from reef.inference.remote.server import RemoteInferenceServer
from reef.inference.serving import AdapterServingRuntime
from tests.support import remote_inference
from tests.support.inference_startup import startup_history
from tests.support.remote_inference import (
    CONTROL_TOKEN,
    INFERENCE_TOKEN,
    FakeReservation,
    FakeService,
    engine_app,
)
from tests.support.runtime_stubs import (
    RunningEngines,
)
from tests.support.serving import Engines
from tests.support.serving_runtimes import Handler, opened


@pytest.fixture
def engine_name():
    """The built-in engine of the component's server; a test parametrizes ``engine_name`` to select the other one."""
    return "sglang"


@pytest.fixture
def server(tmp_path, engine_name):
    """The component's server, which a test can restart (``restart``)."""
    return RemoteInferenceServer(
        engine=engine_name, control_token=CONTROL_TOKEN, inference_token=INFERENCE_TOKEN, work_dir=tmp_path / "work"
    )


@pytest.fixture
def component(server, tmp_path, monkeypatch):
    """A running component whose engines are fakes, and the events they record."""
    events: list = []
    services = []
    with remote_inference.serving(engine_app(services)) as engine_url:

        def create_service(name, config):
            services.append(FakeService({"backend": name, **config}, events, engine_url))
            return services[-1]

        monkeypatch.setattr(engine_group_module, "inference_service_for", create_service)
        monkeypatch.setattr(deployment_module, "reserve_model_gpus", lambda layout: FakeReservation(layout, events))
        with remote_inference.serving(server.application(), handler_cancellation=True) as url:
            yield url, events, tmp_path / "work", services


@pytest.fixture
def engines():
    return Engines()


@pytest.fixture
def serving(engines):
    return opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))


@pytest.fixture
def startup():
    with startup_history() as services:
        yield services


@pytest.fixture
def stoppable(monkeypatch, request):
    monkeypatch.setattr(serving_worker, "REPLACED_CHECK_SECONDS", 0.05)
    with startup_history(slots=getattr(request, "param", 1)) as services:
        yield services[:3]

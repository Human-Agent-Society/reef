"""An application that embeds Reef: an injected inference handler, dispatcher access and an artifact backend."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_backend_plugin import MemoryArtifactBackend
from tests.support.inference import wait_for_inference

from reef.artifact import git_lfs
from reef.artifact.backend import RepositoryBackendContext
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.config.layout import translate_layout
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.scenario.registration import ModelStart
from reef.deploy.server import startup as assembly
from reef.deploy.server.services import build_app
from reef.inference.contracts import InferenceHandler
from reef.storage.scenario.observer import RecordObserver
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"
UNREACHABLE_BACKEND = "tests.support.artifact_backend_plugin:UnreachableArtifactBackend"


class EchoHandler(InferenceHandler):
    def __init__(self) -> None:
        self.paths: list[str] = []

    async def inference(self, artifact, path, payload):
        self.paths.append(path)
        return {"model": payload["model"]}


def _settings(tmp_path: Path, **overrides) -> ServiceSettings:
    values = {
        "agent_record_dir": str(tmp_path / "records"),
        "artifact_work_dir": str(tmp_path / "work"),
        "artifact_cache_dir": str(tmp_path / "cache"),
        "artifact_backend": {"module": MEMORY_BACKEND, "config": {"label": "memory"}},
    }
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.fixture
def no_git_lfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if the service builds the Git LFS backend or checks its tools."""

    def refuse(*args, **kwargs):
        raise AssertionError("a plugin artifact backend must not build Git LFS")

    monkeypatch.setattr(GitLFSArtifactBackend, "from_config", refuse)
    monkeypatch.setattr(git_lfs, "check_tools", refuse)


@pytest.mark.integration
def test_build_app_serves_through_an_injected_handler_and_exposes_its_dispatcher(tmp_path, no_git_lfs) -> None:
    handler = EchoHandler()
    # The upstream gives the recipe a runtime with an HTTP engine, and the scenario names the model that it serves; the
    # injected handler answers for that engine.
    settings = _settings(tmp_path, tokens=("secret",), upstream_url="http://upstream.test")
    app = build_app(settings, inference_handler=handler)
    dispatcher = get_dispatcher(app)
    # An inference call never creates a scenario.
    dispatcher.lifecycle.create_scenario("math", ModelStart("reef"))

    async def scenario_names(request: web.Request) -> web.Response:
        return web.json_response(get_dispatcher(request.app).scenarios.list())

    app.router.add_get("/extension/scenarios", scenario_names)

    async def run() -> None:
        authorization = {"Authorization": "Bearer secret"}
        async with TestClient(TestServer(app)) as client:
            await wait_for_inference(client, "math", headers=authorization)
            response = await client.post(
                "/v1/chat/completions",
                headers={**authorization, "x-reef-scenario": "math"},
                json={"model": "reef", "messages": []},
            )
            assert response.status == 200, await response.text()
            assert (await response.json())["model"] == "reef"
            # The service tokens also protect the routes that the application adds.
            assert (await client.get("/extension/scenarios")).status == 401
            extension = await client.get("/extension/scenarios", headers=authorization)
            assert "math" in await extension.text()

    asyncio.run(run())
    assert handler.paths == ["/v1/chat/completions"]
    # The app owns the dispatcher it built and closed it on cleanup.
    assert dispatcher.lifecycle.local_workers.closed.is_set()


@pytest.mark.integration
def test_a_plugin_artifact_backend_gets_its_config_and_the_deployment_context(tmp_path, no_git_lfs) -> None:
    dispatcher = assembly.build_dispatcher(_settings(tmp_path), environ={})
    try:
        factory = dispatcher.backend_factory
        assert isinstance(factory, MemoryArtifactBackend)
        assert factory.label == "memory"
        assert factory.context == RepositoryBackendContext(work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
        scenario = dispatcher.lifecycle.registry.get_or_create("math")
        assert scenario.repository.current_artifact is not None
        assert factory.list_registrations() == ("math",)
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_service_config_reads_the_artifact_backend_from_the_storage_section() -> None:
    backend = {"module": MEMORY_BACKEND, "config": {"label": "memory"}}
    layout = translate_layout({"storage": {"artifact_backend": backend}})

    assert service_config_from_mapping(layout).artifact_backend == backend
    assert service_config_from_mapping({"reef": {}}).artifact_backend == "git_lfs"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"artifact_backend": "s3"}, "git_lfs or 'package.module:ClassName'"),
        (
            {"artifact_backend": "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage"},
            "ArtifactBackend",
        ),
        ({"artifact_backend": MEMORY_BACKEND, "artifact_repository": "/srv/artifacts.git"}, "requires"),
    ],
)
def test_service_config_refuses_an_unusable_artifact_backend(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        service_config_from_mapping({"reef": overrides})


@pytest.mark.integration
def test_a_failed_artifact_backend_names_itself_and_releases_the_storage(tmp_path, monkeypatch, no_git_lfs) -> None:
    closed = []

    class RecordedStorage(SQLiteScenarioStorage):
        def close(self) -> None:
            closed.append(True)
            super().close()

    monkeypatch.setattr(assembly, "SQLiteScenarioStorage", RecordedStorage)

    with pytest.raises(ConnectionError, match="unreachable") as raised:
        assembly.build_app(_settings(tmp_path, artifact_backend=UNREACHABLE_BACKEND), inference_handler=EchoHandler())

    assert raised.value.__notes__ == ["while building storage.artifact-backend UnreachableArtifactBackend"]
    assert closed == [True]


@pytest.mark.integration
def test_a_failed_app_closes_the_dispatcher_and_keeps_the_original_error(tmp_path, monkeypatch, no_git_lfs) -> None:
    dispatcher = assembly.build_dispatcher(_settings(tmp_path), environ={})
    closed = []
    close_dispatcher = dispatcher.close

    def close() -> None:
        close_dispatcher()
        closed.append(True)
        raise RuntimeError("close failed")

    def create_app(*args, **kwargs):
        raise ValueError("bad route")

    monkeypatch.setattr(dispatcher, "close", close)
    monkeypatch.setattr(assembly, "build_dispatcher", lambda *args, **kwargs: dispatcher)
    monkeypatch.setattr(assembly, "create_app", create_app)

    with pytest.raises(ValueError, match="bad route"):
        assembly.build_app(_settings(tmp_path))
    assert closed == [True]


@pytest.mark.integration
@pytest.mark.parametrize("service", [None, "control", "data"])
@pytest.mark.parametrize("failure", [None, "context", "startup"])
def test_embedded_service_owns_its_dispatcher_until_extensions_stop(tmp_path, service, failure, monkeypatch):
    app = build_app(_settings(tmp_path), service=service, environ={})
    dispatcher = get_dispatcher(app)
    if service is not None:
        assert dispatcher.services.names == {service}
    events = []
    close = dispatcher.close

    def close_dispatcher():
        events.append("dispatcher")
        close()

    async def extension(app):
        events.append("start")
        yield
        events.append("stop")

    async def another_extension(app):
        if failure == "context":
            raise RuntimeError("extension failed")
        yield

    async def start(app):
        if failure == "startup":
            raise RuntimeError("extension failed")

    async def run():
        runner = web.AppRunner(app)
        try:
            if failure is None:
                await runner.setup()
            else:
                with pytest.raises(RuntimeError, match="extension failed"):
                    await runner.setup()
        finally:
            await runner.cleanup()

    monkeypatch.setattr(dispatcher, "close", close_dispatcher)
    app.cleanup_ctx.extend([extension, another_extension])
    app.on_startup.append(start)
    try:
        asyncio.run(run())
        assert events == ["start", "stop", "dispatcher"]
        assert dispatcher.lifecycle.local_workers.closed.is_set()
    finally:
        if not dispatcher.lifecycle.local_workers.closed.is_set():
            close()


@pytest.mark.integration
def test_split_app_rejects_combined_options_before_opening_storage(tmp_path):
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="combined app"):
        build_app(settings, service="control", inference_handler=EchoHandler())
    with pytest.raises(ValueError, match="combined app"):
        build_app(settings, service="data", components=frozenset({"control"}))
    with pytest.raises(ValueError, match="unknown service"):
        build_app(settings, service="unknown")


@pytest.mark.integration
def test_scenario_storage_closes_its_observers_when_it_cannot_open(tmp_path, monkeypatch):
    closed = []

    class Observer(RecordObserver):
        def close(self):
            closed.append(self)

    def fail_data_store(settings, task_files):
        raise RuntimeError("data store failed")

    observer = Observer()
    monkeypatch.setattr(assembly, "build_data_store", fail_data_store)

    with pytest.raises(RuntimeError, match="data store failed"):
        assembly.open_scenario_storage(_settings(tmp_path), (observer,))
    assert closed == [observer]


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["routes", "startup"])
def test_inference_releases_stores_when_an_extension_fails(tmp_path, monkeypatch, failure):
    from reef.deploy.server import services

    events = []
    open_stores = services.open_scenario_storage

    class Observer(RecordObserver):
        def close(self):
            events.append("observer")

    def track_stores(settings, observers=()):
        storage, data = open_stores(settings, observers)
        close_storage, close_data = storage.close, data.close

        def close_scenarios():
            events.append("scenarios")
            close_storage()

        def close_items():
            events.append("data")
            close_data()

        monkeypatch.setattr(storage, "close", close_scenarios)
        monkeypatch.setattr(data, "close", close_items)
        return storage, data

    def fail_routes(*args, **kwargs):
        raise RuntimeError("routes failed")

    async def fail_startup(app):
        raise RuntimeError("startup failed")

    async def run():
        app = build_app(_settings(tmp_path), service="inference", environ={})
        app.on_startup.append(fail_startup)
        runner = web.AppRunner(app)
        try:
            await runner.setup()
        finally:
            await runner.cleanup()

    monkeypatch.setattr(services, "open_scenario_storage", track_stores)
    monkeypatch.setattr(services, "build_record_observer", lambda *args, **kwargs: Observer())
    if failure == "routes":
        monkeypatch.setattr(services, "add_inference_routes", fail_routes)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        asyncio.run(run())
    assert events == ["data", "scenarios", "observer"]

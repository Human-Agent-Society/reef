"""An application that embeds Reef: an injected inference handler, dispatcher access and an artifact backend."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from reef.artifact import git_lfs
from reef.artifact.backend import RepositoryBackendContext
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.config.layout import translate_layout
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import get_dispatcher
from reef.control.scenario.registration import ModelStart
from reef.data.worker import ArtifactCopy
from reef.deploy.server import startup as assembly
from reef.deploy.server.services import build_app
from reef.inference.contracts import InferenceHandler
from reef.storage.scenario.observer import RecordObserver
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.artifact_backend_plugin import MemoryArtifactBackend
from tests.support.inference import wait_for_inference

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
def test_storage_plugin_from_the_layout_serves_the_same_scenario_through_embedding_and_http(
    tmp_path, no_git_lfs
) -> None:
    backend = {"module": MEMORY_BACKEND, "config": {"label": "memory"}}
    layout = translate_layout({"storage": {"artifact_backend": backend}})

    assert service_config_from_mapping(layout).artifact_backend == backend
    assert service_config_from_mapping({"reef": {}}).artifact_backend == "git_lfs"
    handler = EchoHandler()
    # The upstream gives the recipe a runtime with an HTTP engine, and the scenario names the model that it serves; the
    # injected handler answers for that engine.
    settings = _settings(
        tmp_path,
        artifact_backend=service_config_from_mapping(layout).artifact_backend,
        tokens=("secret",),
        upstream_url="http://upstream.test",
    )
    app = build_app(settings, inference_handler=handler)
    dispatcher = get_dispatcher(app)
    # An inference call never creates a scenario.
    dispatcher.lifecycle.create_scenario("math", ModelStart("reef"))
    factory = dispatcher.backend_factory
    assert isinstance(factory, MemoryArtifactBackend)
    assert factory.label == "memory"
    assert factory.context == RepositoryBackendContext(work_dir=tmp_path / "work", cache_dir=tmp_path / "cache")
    scenario = dispatcher.lifecycle.registry.get_or_create("math")
    assert scenario is not None and scenario.repository.current_artifact is not None
    assert factory.list_registrations() == ("math",)
    dispatcher.settings.set_scenario_owner("math", "acme")
    sync = ArtifactCopy(dispatcher.lifecycle.access, dispatcher.data, None)
    sync.copy("math")
    assert sync.copy("math") == 0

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
def test_rejected_options_then_backend_and_route_failures_release_the_same_storage_for_a_retry(
    tmp_path, monkeypatch, no_git_lfs
) -> None:
    closed = []

    class RecordedStorage(SQLiteScenarioStorage):
        def close(self) -> None:
            closed.append("storage")
            super().close()

    monkeypatch.setattr(assembly, "SQLiteScenarioStorage", RecordedStorage)

    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="combined app"):
        build_app(settings, service="control", inference_handler=EchoHandler())
    with pytest.raises(ValueError, match="combined app"):
        build_app(settings, service="data", components=frozenset({"control"}))
    with pytest.raises(ValueError, match="unknown service"):
        build_app(settings, service="unknown")
    assert not closed and not (tmp_path / "records").exists()
    with pytest.raises(ConnectionError, match="unreachable") as raised:
        assembly.build_app(_settings(tmp_path, artifact_backend=UNREACHABLE_BACKEND), inference_handler=EchoHandler())

    assert raised.value.__notes__ == ["while building storage.artifact-backend UnreachableArtifactBackend"]
    assert closed == ["storage"]
    dispatcher = assembly.build_dispatcher(_settings(tmp_path), environ={})
    close_dispatcher = dispatcher.close

    def close() -> None:
        close_dispatcher()
        closed.append("dispatcher")
        raise RuntimeError("close failed")

    def create_app(*args, **kwargs):
        raise ValueError("bad route")

    with monkeypatch.context() as failing:
        failing.setattr(dispatcher, "close", close)
        failing.setattr(assembly, "build_dispatcher", lambda *args, **kwargs: dispatcher)
        failing.setattr(assembly, "create_app", create_app)

        with pytest.raises(ValueError, match="bad route"):
            assembly.build_app(_settings(tmp_path))
    assert closed == ["storage", "storage", "dispatcher"]
    assert dispatcher.lifecycle.local_workers.closed.is_set()
    retry = assembly.build_dispatcher(settings, environ={})
    try:
        retry.lifecycle.create_scenario("math", ModelStart("reef"))
        assert retry.scenarios.has("math")
    finally:
        retry.close()
    assert closed == ["storage", "storage", "dispatcher", "storage"]


@pytest.mark.integration
@pytest.mark.parametrize("service", [None, "control", "data"])
def test_embedded_service_restarts_after_each_failed_start_and_unwinds_extensions_before_its_dispatcher(
    tmp_path, service, monkeypatch
):
    settings = _settings(tmp_path)
    events = []

    async def attempt(failure):
        app = build_app(settings, service=service, environ={})
        dispatcher = get_dispatcher(app)
        if service is not None:
            assert dispatcher.services.names == {service}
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
            events.append("ready")
            yield
            events.append("retired")

        async def start(app):
            if failure == "startup":
                raise RuntimeError("extension failed")

        monkeypatch.setattr(dispatcher, "close", close_dispatcher)
        app.cleanup_ctx.extend([extension, another_extension])
        app.on_startup.append(start)
        runner = web.AppRunner(app)
        try:
            if failure is None:
                await runner.setup()
                assert not dispatcher.lifecycle.local_workers.closed.is_set()
            else:
                with pytest.raises(RuntimeError, match="extension failed"):
                    await runner.setup()
        finally:
            await runner.cleanup()
        assert dispatcher.lifecycle.local_workers.closed.is_set()

    async def run():
        await attempt("context")
        assert events == ["start", "stop", "dispatcher"]
        await attempt("startup")
        complete = ["start", "ready", "retired", "stop", "dispatcher"]
        await attempt(None)
        assert events == ["start", "stop", "dispatcher"] + complete * 2

    asyncio.run(run())


@pytest.mark.integration
def test_inference_releases_each_resource_once_across_partial_failures_and_normal_shutdown(tmp_path, monkeypatch):
    from reef.deploy.server import services

    events = []
    open_stores = services.open_scenario_storage

    class Observer(RecordObserver):
        def close(self):
            events.append("observer")

    def fail_data_store(settings, task_files):
        raise RuntimeError("data store failed")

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

    async def run(*, startup=False):
        app = build_app(_settings(tmp_path), service="inference", environ={})
        if startup:
            app.on_startup.append(fail_startup)
        runner = web.AppRunner(app)
        try:
            await runner.setup()
        finally:
            await runner.cleanup()

    monkeypatch.setattr(services, "open_scenario_storage", track_stores)
    monkeypatch.setattr(services, "build_record_observer", lambda *args, **kwargs: Observer())
    with monkeypatch.context() as failing:
        failing.setattr(assembly, "build_data_store", fail_data_store)
        with pytest.raises(RuntimeError, match="data store failed"):
            asyncio.run(run())
    assert events == ["observer"]
    with monkeypatch.context() as failing:
        failing.setattr(services, "add_inference_routes", fail_routes)
        with pytest.raises(RuntimeError, match="routes failed"):
            asyncio.run(run())
    expected = ["data", "scenarios", "observer"]
    assert events == ["observer", *expected]
    with pytest.raises(RuntimeError, match="startup failed"):
        asyncio.run(run(startup=True))
    assert events == ["observer"] + 2 * expected
    asyncio.run(run())
    assert events == ["observer"] + 3 * expected

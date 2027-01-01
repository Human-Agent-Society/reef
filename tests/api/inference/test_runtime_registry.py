from __future__ import annotations

import asyncio
from contextlib import closing

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tests.api.inference.served_artifacts import ArtifactEcho
from tests.support.coordination import memory_coordination
from tests.support.inference import wait_for_inference
from tests.support.runtime_stubs import StubInferenceRuntime
from tests.support.serving import wait_for_serving

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registration import ModelStart
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_objects import deployment_objects
from reef.inference.http import InferenceProxyRuntime
from reef.inference.local_engine import LocalEngineRuntime
from reef.inference.registry import RuntimeFactory, RuntimeRegistry
from reef.inference.types import InferenceArtifact
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.mark.integration
def test_runtime_registry_builds_the_configured_proxy_and_local_engine() -> None:
    repository = RuntimeRegistry()
    proxy = repository.build(
        {"type": "inference_proxy", "base_url": "http://provider", "api_key": "secret"},
        model_path="Qwen/Qwen3.5-27B",
    )

    local = repository.build(
        {
            "type": "local_engine",
            "command": ["engine", "{model_path}", "{served_model_name}"],
            "base_url": "http://127.0.0.1:30000",
        },
        model_path="",
    )

    assert isinstance(proxy, InferenceProxyRuntime)
    assert (proxy.base_url, proxy.model_path, proxy.provider_key) == ("http://provider", "Qwen/Qwen3.5-27B", "secret")
    assert isinstance(local, LocalEngineRuntime) and local.serving_model is None


@pytest.mark.property
def test_injected_factory_uses_only_the_selected_environment_and_its_model(monkeypatch) -> None:
    class CustomProxy(RuntimeFactory):
        kind = "capture"

        def __call__(self, config, model_path, environ):
            assert set(config) == {"type", "replicas"}
            return InferenceProxyRuntime(
                model_path=model_path, base_url=f"http://{environ['KEY']}/{config['replicas']}"
            )

    registry = RuntimeRegistry({"capture": CustomProxy()})
    monkeypatch.setenv("KEY", "inherited")
    for replicas in (1, 2, 4):
        config = {"type": "capture", "replicas": replicas}
        for environment in (None, {"KEY": "value"}):
            for model in ("model", "second"):
                proxy = registry.build(config, model_path=model, environ=environment)
                expected_host = "inherited" if environment is None else "value"
                assert proxy.base_url == f"http://{expected_host}/{replicas}"
                assert proxy.endpoint_model_name("math") == model


def deployment_settings(tmp_path, runtime):
    """The settings of a deployment whose ``inference.runtime`` section is ``runtime``."""
    raw = {"inference": {"runtime": runtime}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    return service_config_from_mapping(config)


@pytest.mark.integration
def test_deployment_rejects_unknown_runtime_before_scenario_is_created(tmp_path) -> None:
    with pytest.raises(RuntimeConfigError, match="unknown runtime type 'missing'"):
        RuntimeRegistry().build({"type": "missing"}, model_path="Qwen/Qwen3.5-27B")
    with pytest.raises(DeployConfigError, match="unknown runtime type 'missing'"):
        deployment_settings(tmp_path, {"type": "missing", "base_url": "http://runtime"})
    settings = service_config_from_mapping({"reef": {"runtime": {"type": "missing"}}})
    with pytest.raises(RuntimeConfigError, match="unknown runtime type 'missing'"):
        deployment_objects(settings, {}, runs_training=False)


@pytest.mark.integration
def test_runtime_resolution_does_not_probe_runtime(tmp_path, monkeypatch) -> None:
    settings = deployment_settings(
        tmp_path, {"type": "inference_proxy", "base_url": "http://provider", "api_key": "secret"}
    )

    def unexpected_probe(*args, **kwargs):
        del args, kwargs
        raise AssertionError("runtime resolution must not probe the runtime")

    monkeypatch.setattr("aiohttp.ClientSession", unexpected_probe)
    live = deployment_objects(settings, {}, runs_training=False)
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            live=live,
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    ) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("math", ModelStart("Qwen/Qwen3.5-27B"))

        assert scenario.runtime is not None
        wait_for_serving(dispatcher)
        # The deployment names no model: each scenario names its own.
        assert live.runtime.model_path == ""


@pytest.mark.integration
def test_the_app_answers_through_the_handler_of_the_deployments_runtime() -> None:
    async def run() -> None:
        runtime, handler = StubInferenceRuntime(), ArtifactEcho()
        runtime.handler = handler
        with closing(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                live=LiveObjects(runtime=runtime),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
            ).start()
        ) as dispatcher:
            scenario = dispatcher.lifecycle.registry.get_or_create("math")
            async with TestClient(TestServer(create_app(dispatcher))) as client:
                await wait_for_inference(client, "math")
                response = await client.post(
                    "/v1/chat/completions", headers={"x-reef-scenario": "math"}, json={"messages": []}
                )
                assert response.status == 200, await response.text()
            assert handler.artifact_ids == [scenario.serving_artifact_id()]

    asyncio.run(run())


@pytest.mark.integration
def test_a_deployment_without_an_inference_engine_serves_no_model() -> None:
    """The ``none`` runtime schedules no inference startup and serves no model."""

    async def run() -> None:
        runtime = RuntimeRegistry().build({"type": "none"}, model_path="model")
        with closing(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                live=LiveObjects(runtime=runtime),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
            ).start()
        ) as dispatcher:
            dispatcher.lifecycle.registry.get_or_create("roleplay")
            async with TestClient(TestServer(create_app(dispatcher))) as client:
                # The scenario exists and serves nothing; another name is no scenario.
                status = await client.get("/reef/scenarios/roleplay/inference/status")
                assert status.status == 200
                assert (await status.json())["state"] == "not_serving"
                missing = await client.get("/reef/scenarios/nowhere/inference/status")
                assert missing.status == 404
                assert (await missing.json())["error"]["code"] == "scenario_not_found"
                for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    response = await client.post(path, headers={"x-reef-scenario": "roleplay"}, json={"messages": []})
                    assert response.status == 404, await response.text()
                    assert "has no inference startup request" in await response.text()

    asyncio.run(run())


@pytest.mark.integration
def test_proxy_runtime_proxies_the_provider_api(tmp_path) -> None:
    async def run() -> None:
        received = {}

        async def upstream(request):
            received["path"] = request.path
            received["payload"] = await request.json()
            received["version"] = request.headers["x-reef-artifact-id"]
            received["artifact_path"] = request.headers.get("x-reef-artifact-path")
            received["authorization"] = request.headers["Authorization"]
            return web.json_response({"provider": "ok"})

        upstream_app = web.Application()
        upstream_app.router.add_post("/v1/chat/completions", upstream)
        upstream_server = TestServer(upstream_app)
        await upstream_server.start_server()
        runtime = InferenceProxyRuntime(
            model_path="Qwen/Qwen3.5-27B",
            base_url=str(upstream_server.make_url("")).rstrip("/"),
            api_key="secret",
        )
        try:
            response = await runtime.inference_handler.inference(
                InferenceArtifact("version-1", local_path=tmp_path),
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            assert response == {"provider": "ok"}
            assert received == {
                "path": "/v1/chat/completions",
                "payload": {"messages": [{"role": "user", "content": "hi"}]},
                "version": "version-1",
                "artifact_path": str(tmp_path),
                "authorization": "Bearer secret",
            }

            stream = await runtime.inference_handler.inference_stream(
                InferenceArtifact("version-1"),
                "/v1/chat/completions",
                {"messages": [], "stream": True},
            )
            try:
                streamed_body = b"".join([chunk async for chunk in stream.chunks])
            finally:
                await stream.close()
            assert stream.status == 200
            assert stream.headers["Content-Type"].startswith("application/json")
            assert streamed_body == b'{"provider": "ok"}'
            assert received["payload"] == {"messages": [], "stream": True}
        finally:
            await upstream_server.close()

    asyncio.run(run())


@pytest.mark.integration
def test_proxy_runtime_proxies_anthropic_auth_and_version() -> None:
    async def run() -> None:
        received = {}

        async def upstream(request):
            received["payload"] = await request.json()
            received["api_key"] = request.headers["x-api-key"]
            received["version"] = request.headers["anthropic-version"]
            return web.json_response({"content": []})

        upstream_app = web.Application()
        upstream_app.router.add_post("/v1/messages", upstream)
        upstream_server = TestServer(upstream_app)
        await upstream_server.start_server()
        runtime = InferenceProxyRuntime(
            model_path="claude-compatible",
            base_url=str(upstream_server.make_url("")).rstrip("/"),
            api_key="anthropic-secret",
        )
        try:
            response = await runtime.inference_handler.inference(
                InferenceArtifact("rev"),
                "/v1/messages",
                {"model": "claude-compatible", "messages": []},
            )
            assert response == {"content": []}
            assert received == {
                "payload": {"model": "claude-compatible", "messages": []},
                "api_key": "anthropic-secret",
                "version": "2023-06-01",
            }
        finally:
            await upstream_server.close()

    asyncio.run(run())


@pytest.mark.property
def test_an_inference_proxy_runtime_refuses_an_empty_url_and_a_bad_timeout() -> None:
    with pytest.raises(ValueError, match="base_url must be non-empty"):
        InferenceProxyRuntime(
            model_path="Qwen/Qwen3.5-27B",
            base_url="",
            api_key="secret",
        )
    # Registry construction and direct construction must reject the same invalid budgets.
    for timeout in (0, -1, float("nan"), float("-inf")):
        with pytest.raises((RuntimeConfigError, ValueError), match="timeout"):
            RuntimeRegistry().build(
                {"type": "inference_proxy", "base_url": "http://provider", "timeout_s": timeout},
                model_path="Qwen/Qwen3.5-27B",
            )
        with pytest.raises(ValueError, match="inference_timeout_s must be positive"):
            InferenceProxyRuntime(
                model_path="Qwen/Qwen3.5-27B",
                base_url="http://provider",
                api_key="secret",
                inference_timeout_s=timeout,
            )


@pytest.mark.integration
def test_an_inference_proxy_binds_no_weights_and_names_its_configured_model(tmp_path) -> None:
    runtime = InferenceProxyRuntime(model_path="mutable-model-alias", base_url="https://provider.invalid")
    # Nothing ties a Reef artifact's weights to what the provider serves under its model name.
    assert runtime.served_artifact("never-activated-artifact", "never-seen-scenario") is None
    # The proxy loads no weights, so no activation establishes a binding either.
    artifact = Artifact.local(tmp_path)
    with pytest.raises(ValueError, match="loads no weights"):
        runtime.activate_checkpoint(artifact)
    assert runtime.served_artifact(artifact.artifact_id, "math") is None
    # A snapshot without weights is answered by the configured model; a proxy that names no model answers none.
    assert runtime.endpoint_model_name("math") == "mutable-model-alias"
    assert InferenceProxyRuntime(base_url="https://provider.invalid").endpoint_model_name("math") is None


@pytest.mark.property
def test_registry_and_environment_agree_on_ordered_proxy_dialects() -> None:
    from itertools import product

    from reef.inference.http import resolve_proxy_runtime

    registry = RuntimeRegistry()
    dialects = ("openai", "responses", "anthropic")
    for supplied in product(dialects, repeat=3):
        for preferred in (None, *dict.fromkeys(supplied)):
            config = {"type": "inference_proxy", "base_url": "http://gateway", "apis": list(supplied)}
            environment = {"REEF_UPSTREAM_URL": "http://gateway", "REEF_UPSTREAM_APIS": ", ".join(supplied)}
            if preferred:
                config["api"] = preferred
                environment["REEF_UPSTREAM_API"] = preferred
            built = registry.build(config, model_path="demo")
            resolved = resolve_proxy_runtime(environment, None)
            assert resolved is not None
            ordered = tuple(dict.fromkeys([preferred or supplied[0], *supplied]))
            assert built.apis == resolved.apis == ordered
            assert built.api == resolved.api == ordered[0]
            assert config["apis"] == list(supplied)

    with pytest.raises(ValueError, match="must appear in"):
        InferenceProxyRuntime(base_url="http://gateway", api="anthropic", apis=("openai", "responses"))
    with pytest.raises(ValueError, match="must list at least one dialect"):
        InferenceProxyRuntime(base_url="http://gateway", apis=())
    with pytest.raises(ValueError, match="entries must be in"):
        InferenceProxyRuntime(base_url="http://gateway", apis=("openai", "grpc"))

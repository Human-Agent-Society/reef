from __future__ import annotations

import asyncio
from contextlib import closing

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.inference import wait_for_inference

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registration import ModelStart
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.core.serving import ServedArtifact
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_recipes import deployment_objects
from reef.inference.contracts import InferenceArtifact, InferenceHandler, InferenceRuntime
from reef.inference.http import InferenceProxyRuntime
from reef.inference.local_engine import LocalEngineRuntime
from reef.inference.registry import RuntimeFactory, RuntimeRegistry
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.mark.unit
def test_runtime_repository_builds_all_available_runtime_types() -> None:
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
    assert isinstance(local, LocalEngineRuntime) and local.serving_model is None
    assert repository.names == ("inference_proxy", "local_engine", "none", "remote_serving", "tinker")


@pytest.mark.unit
def test_runtime_repository_rejects_unknown_recipe_runtime() -> None:
    with pytest.raises(RuntimeConfigError, match="unknown runtime type 'missing'"):
        RuntimeRegistry().build({"type": "missing"}, model_path="Qwen/Qwen3.5-27B")


@pytest.mark.unit
def test_runtime_repository_preserves_optional_recipe_context() -> None:
    contexts = []

    class CaptureFactory(RuntimeFactory):
        kind = "capture"

        def __call__(self, config, model_path, recipe_config, environ):
            contexts.append(recipe_config)
            return InferenceProxyRuntime(model_path=model_path, base_url="http://provider")

    repository = RuntimeRegistry({"capture": CaptureFactory()})
    repository.build({"type": "capture"}, model_path="model", environ={})
    configured = {"data": {"temperature": 0.5}}
    repository.build({"type": "capture"}, model_path="model", recipe_config=configured, environ={})

    assert contexts[0] == {}
    assert contexts[1] is configured


def deployment_settings(tmp_path, runtime):
    """The settings of a deployment whose ``inference.runtime`` section is ``runtime``."""
    raw = {"inference": {"runtime": runtime}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    return service_config_from_mapping(config)


@pytest.mark.unit
def test_deployment_rejects_unknown_runtime_before_scenario_is_created(tmp_path) -> None:
    with pytest.raises(DeployConfigError, match="unknown runtime type 'missing'"):
        deployment_settings(tmp_path, {"type": "missing", "base_url": "http://runtime"})
    settings = service_config_from_mapping({"reef": {"runtime": {"type": "missing"}}})
    with pytest.raises(RuntimeConfigError, match="unknown runtime type 'missing'"):
        deployment_objects(settings, {}, runs_training=False)


@pytest.mark.unit
def test_runtime_resolution_does_not_probe_runtime(tmp_path, monkeypatch) -> None:
    settings = deployment_settings(
        tmp_path, {"type": "inference_proxy", "base_url": "http://provider", "api_key": "secret"}
    )

    def unexpected_probe(*args, **kwargs):
        del args, kwargs
        raise AssertionError("runtime resolution must not probe the runtime")

    monkeypatch.setattr("urllib.request.urlopen", unexpected_probe)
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
        # The deployment names no model: each scenario names its own.
        assert live.runtime.model_path == ""


@pytest.mark.unit
def test_http_app_routes_scenarios_to_runtime_specific_inference_services(dispatcher_stack, tmp_path) -> None:
    async def run() -> None:
        class RoutingRuntime(InferenceRuntime):
            """The runtime of the recipe ``recipe``: its handler answers each call with the recipe's name.

            It loads no weights, so it binds no artifact (``served_artifact`` is None), and an activation returns
            the snapshot's revision. Its model ``<recipe>-model`` answers snapshots without weights.
            """

            def __init__(self, recipe: str) -> None:
                super().__init__(base_url="http://recipe-runtime")
                self.recipe = recipe

            @property
            def model_path(self) -> str:
                # A served model name: control writes a scenario's served_models row only for a named model.
                return f"{self.recipe}-model"

            @property
            def inference_handler(self) -> InferenceHandler:
                class _Backend(InferenceHandler):
                    async def inference(self, artifact, path, payload):
                        del artifact, path, payload
                        return {"runtime": recipe}

                return _Backend()

            def activate_checkpoint(self, artifact, *, scenario=None) -> str:
                return artifact.ref.revision

            def served_artifact(self, artifact_id: str, scenario: str) -> ServedArtifact | None:
                # It loads no weights, so it binds no artifact's weights.
                return None

            def endpoint_model_name(self, scenario: str, model: str | None = None) -> str | None:
                # A record-only snapshot loads no weights: this runtime's model answers it.
                return self.model_path

        backend_factory = InMemoryRepositoryBackend.factory()
        dispatchers = {
            recipe: dispatcher_stack.enter_context(
                assemble_dispatcher(
                    backend_factory,
                    live=LiveObjects(runtime=RoutingRuntime(recipe)),
                    scenario_storage=SQLiteScenarioStorage(),
                    coordination=memory_coordination(),
                    recipes=FixedRecipe(Recipe(name=recipe)),
                ).start()
            )
            for recipe in ("qwen", "gemma")
        }

        try:
            for scenario, recipe in (("math", "qwen"), ("code", "gemma")):
                dispatcher = dispatchers[recipe]
                dispatcher.lifecycle.registry.get_or_create(scenario)
                client = TestClient(TestServer(create_app(dispatcher)))
                await client.start_server()
                try:
                    await wait_for_inference(client, scenario)
                    response = await client.post(
                        "/v1/chat/completions",
                        headers={"x-reef-scenario": scenario},
                        json={"messages": []},
                    )
                    assert response.status == 200
                    assert await response.json() == {"runtime": recipe}
                finally:
                    await client.close()
        finally:
            for dispatcher in dispatchers.values():
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses", "/v1/messages"])
def test_a_deployment_without_an_inference_engine_serves_no_model(tmp_path, path) -> None:
    """The ``none`` runtime schedules no inference startup and serves no model."""

    async def run() -> None:
        runtime = RuntimeRegistry().build({"type": "none"}, model_path="model")
        with closing(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                live=LiveObjects(runtime=runtime),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
                recipes=FixedRecipe(Recipe(name="sft")),
            ).start()
        ) as dispatcher:
            dispatcher.lifecycle.registry.get_or_create("roleplay")
            client = TestClient(TestServer(create_app(dispatcher)))
            await client.start_server()
            try:
                # The scenario exists and serves nothing; another name is no scenario.
                status = await client.get("/reef/scenarios/roleplay/inference/status")
                assert status.status == 200
                assert (await status.json())["state"] == "not_serving"
                missing = await client.get("/reef/scenarios/nowhere/inference/status")
                assert missing.status == 404
                assert (await missing.json())["error"]["code"] == "scenario_not_found"
                response = await client.post(path, headers={"x-reef-scenario": "roleplay"}, json={"messages": []})
                assert response.status == 404, await response.text()
                assert "has no inference startup request" in await response.text()
            finally:
                await client.close()

    asyncio.run(run())


@pytest.mark.unit
def test_recipe_runtime_advertises_itself_and_proxies_provider_api() -> None:
    async def run() -> None:
        received = {}

        async def upstream(request):
            received["path"] = request.path
            received["payload"] = await request.json()
            received["version"] = request.headers["x-reef-artifact-id"]
            received["authorization"] = request.headers["Authorization"]
            return __import__("aiohttp").web.json_response({"provider": "ok"})

        from aiohttp import web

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
                InferenceArtifact("version-1"),
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
            )
            assert response == {"provider": "ok"}
            assert received == {
                "path": "/v1/chat/completions",
                "payload": {"messages": [{"role": "user", "content": "hi"}]},
                "version": "version-1",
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


@pytest.mark.unit
def test_recipe_runtime_proxies_anthropic_auth_and_version() -> None:
    async def run() -> None:
        received = {}

        async def upstream(request):
            received["payload"] = await request.json()
            received["api_key"] = request.headers["x-api-key"]
            received["version"] = request.headers["anthropic-version"]
            return __import__("aiohttp").web.json_response({"content": []})

        from aiohttp import web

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


@pytest.mark.unit
def test_inference_proxy_runtime_inherits_runtime_base() -> None:
    runtime = InferenceProxyRuntime(
        model_path="Qwen/Qwen3.5-27B",
        base_url="http://provider",
        api_key="secret",
    )

    assert isinstance(runtime, InferenceRuntime)
    assert runtime.model_path == "Qwen/Qwen3.5-27B"
    assert runtime.base_url == "http://provider"
    assert runtime.inference_timeout_s == 300.0

    with pytest.raises(ValueError, match="base_url must be non-empty"):
        InferenceProxyRuntime(
            model_path="Qwen/Qwen3.5-27B",
            base_url="",
            api_key="secret",
        )
    for timeout in (0, float("nan")):
        with pytest.raises(ValueError, match="inference_timeout_s must be positive"):
            InferenceProxyRuntime(
                model_path="Qwen/Qwen3.5-27B",
                base_url="http://provider",
                api_key="secret",
                inference_timeout_s=timeout,
            )


@pytest.mark.unit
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


@pytest.mark.unit
def test_inference_proxy_supports_multiple_api_dialects_via_config_and_env() -> None:
    from reef.inference.http import resolve_proxy_runtime

    built = RuntimeRegistry().build(
        {
            "type": "inference_proxy",
            "base_url": "http://gateway",
            "apis": ["responses", "anthropic", "responses"],
        },
        model_path="demo",
    )
    assert built.api == "responses"
    assert built.apis == ("responses", "anthropic")

    ordered = RuntimeRegistry().build(
        {
            "type": "inference_proxy",
            "base_url": "http://gateway",
            "api": "anthropic",
            "apis": ["openai", "responses", "anthropic"],
        },
        model_path="demo",
    )
    assert ordered.api == "anthropic"
    assert ordered.apis == ("anthropic", "openai", "responses")

    from_env = resolve_proxy_runtime(
        {
            "REEF_UPSTREAM_URL": "http://gateway",
            "REEF_UPSTREAM_APIS": "openai, responses, anthropic",
        },
        None,
    )
    assert from_env is not None
    assert from_env.api == "openai"
    assert from_env.apis == ("openai", "responses", "anthropic")

    with pytest.raises(ValueError, match="must appear in"):
        InferenceProxyRuntime(base_url="http://gateway", api="anthropic", apis=("openai", "responses"))
    with pytest.raises(ValueError, match="must list at least one dialect"):
        InferenceProxyRuntime(base_url="http://gateway", apis=())
    with pytest.raises(ValueError, match="entries must be in"):
        InferenceProxyRuntime(base_url="http://gateway", apis=("openai", "grpc"))

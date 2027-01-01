from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
from tests.api.inference.served_artifacts import ArtifactEcho
from tests.support.coordination import memory_coordination
from tests.support.inference import wait_for_inference
from tests.support.runtime_stubs import StubInferenceRuntime
from tests.support.serving import wait_for_serving


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(alias=st.text("abcde-123", min_size=1, max_size=10))
@example(alias="mutable-model-alias")
def test_registry_builds_isolated_models_and_proxy_activation_never_creates_a_binding(alias):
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

    config = {"type": "inference_proxy", "base_url": "https://provider.invalid"}
    runtime = repository.build(config, model_path=alias)
    assert runtime.served_artifact("never-activated-artifact", "never-seen-scenario") is None
    with TemporaryDirectory() as tmp:
        artifact = Artifact.local(Path(tmp))
        with pytest.raises(ValueError, match="loads no weights"):
            runtime.activate_checkpoint(artifact)
        assert runtime.served_artifact(artifact.artifact_id, "math") is None
    assert runtime.endpoint_model_name("math") == alias
    assert InferenceProxyRuntime(base_url="https://provider.invalid").endpoint_model_name("math") is None
    assert proxy.endpoint_model_name("math") == "Qwen/Qwen3.5-27B" and local.serving_model is None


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
def test_resolving_two_scenarios_never_probes_the_provider_or_sets_a_deployment_default(tmp_path, monkeypatch) -> None:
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

        assert scenario is not None and scenario.runtime is not None
        wait_for_serving(dispatcher)
        # The deployment names no model: each scenario names its own.
        assert isinstance(live.runtime, InferenceProxyRuntime) and live.runtime.model_path == ""
        other = dispatcher.lifecycle.registry.get_or_create("second", ModelStart("model-2"))
        wait_for_serving(dispatcher, "second")
        assert other is not None and other.runtime is not None
        assert live.runtime.model_path == ""
        table = dispatcher.coordination.served_models
        assert table.read_scenario("math")["active"].model_name == "Qwen/Qwen3.5-27B"
        assert table.read_scenario("second")["active"].model_name == "model-2"


@pytest.mark.integration
def test_runtime_selection_controls_status_and_delivery_on_every_dialect():
    async def run(enabled):
        runtime = StubInferenceRuntime() if enabled else RuntimeRegistry().build({"type": "none"}, model_path="model")
        handler = ArtifactEcho()
        if enabled:
            runtime.handler = handler
        with closing(
            assemble_dispatcher(
                InMemoryRepositoryBackend.factory(),
                live=LiveObjects(runtime=runtime),
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
            ).start()
        ) as dispatcher:
            name = "math" if enabled else "roleplay"
            scenario = dispatcher.lifecycle.registry.get_or_create(name)
            async with TestClient(TestServer(create_app(dispatcher))) as client:
                if enabled:
                    await wait_for_inference(client, name)
                status = await client.get(f"/reef/scenarios/{name}/inference/status")
                assert status.status == 200 and (await status.json())["state"] == (
                    "ready" if enabled else "not_serving"
                )
                missing = await client.get("/reef/scenarios/nowhere/inference/status")
                assert missing.status == 404 and (await missing.json())["error"]["code"] == "scenario_not_found"
                for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    response = await client.post(path, headers={"x-reef-scenario": name}, json={"messages": []})
                    if enabled:
                        assert response.status == 200, await response.text()
                        assert response.headers["x-reef-artifact-id"] == scenario.serving_artifact_id()
                    else:
                        assert response.status == 404 and "has no inference startup request" in await response.text()
                assert handler.artifact_ids == ([scenario.serving_artifact_id()] * 3 if enabled else [])

    async def compare():
        await asyncio.gather(run(True), run(False))

    asyncio.run(compare())


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(prompt=st.text(max_size=28), revision=st.text("abcd0123", min_size=1, max_size=8))
@example(prompt="hi", revision="version-1")
def test_proxy_calls_keep_authentication_and_local_artifact_paths_isolated_across_dialects(prompt, revision):
    chat, messages = "/v1/chat/completions", "/v1/messages"
    received = []

    async def upstream(request):
        headers = request.headers
        received.append(
            (
                request.path,
                await request.json(),
                headers.get("x-reef-artifact-id"),
                headers.get("x-reef-artifact-path"),
                headers.get("Authorization"),
                headers.get("x-api-key"),
                headers.get("anthropic-version"),
            )
        )
        return web.json_response({"provider": "ok"} if request.path == chat else {"content": []})

    async def run(tmp_path):
        app = web.Application()
        app.router.add_post(chat, upstream)
        app.router.add_post(messages, upstream)
        async with TestServer(app) as server:
            url = str(server.make_url("")).rstrip("/")
            proxy = InferenceProxyRuntime(
                model_path="Qwen/Qwen3.5-27B", base_url=url, api_key="secret"
            ).inference_handler
            claude = InferenceProxyRuntime(
                model_path="claude-compatible", base_url=url, api_key="anthropic-secret"
            ).inference_handler
            import copy

            body = {"messages": [{"role": "user", "content": prompt}]}
            other = {"model": "claude-compatible", "messages": []}
            stream_body = {"messages": [], "stream": True}
            expected = copy.deepcopy((body, other, stream_body))
            assert await proxy.inference(InferenceArtifact(revision, local_path=tmp_path), chat, body) == {
                "provider": "ok"
            }
            assert await claude.inference(InferenceArtifact("rev"), messages, other) == {"content": []}
            stream = await proxy.inference_stream(InferenceArtifact(revision), chat, stream_body)
            try:
                assert stream.status == 200 and stream.headers["Content-Type"].startswith("application/json")
                assert b"".join([chunk async for chunk in stream.chunks]) == b'{"provider": "ok"}'
            finally:
                await stream.close()
        assert received == [
            (chat, expected[0], revision, str(tmp_path), "Bearer secret", None, None),
            (messages, expected[1], "rev", None, None, "anthropic-secret", "2023-06-01"),
            (chat, expected[2], revision, None, "Bearer secret", None, None),
        ]

    with TemporaryDirectory() as folder:
        asyncio.run(run(Path(folder)))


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

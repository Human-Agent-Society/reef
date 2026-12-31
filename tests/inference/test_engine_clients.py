"""How a separate inference service picks the handler of each ``served_models`` row."""

from __future__ import annotations

from reef.core.serving import ServedArtifact
from reef.inference.contracts import InferenceHandler
from reef.inference.engine_clients import DeploymentEngineClients
from reef.inference.http import InferenceProxyRuntime, resolve_proxy_runtime


def test_proxy_uses_only_the_upstream_key_for_the_provider() -> None:
    values = {"REEF_UPSTREAM_URL": "https://provider.example", "REEF_API_KEY": "client-key"}
    runtime = resolve_proxy_runtime(values, None)
    assert isinstance(runtime, InferenceProxyRuntime) and runtime.provider_key is None

    runtime = resolve_proxy_runtime({**values, "REEF_UPSTREAM_API_KEY": "provider-key"}, None)
    assert isinstance(runtime, InferenceProxyRuntime) and runtime.provider_key == "provider-key"


class EndpointsRuntime(InferenceProxyRuntime):
    """A runtime that serves artifacts at several URLs, each with its own handler."""

    def __init__(self, urls: tuple[str, ...]) -> None:
        super().__init__(base_url="https://engine.example/base", inference_timeout_s=5)
        self.handlers = {
            url: InferenceProxyRuntime(base_url=url, api_key="engine-key").inference_handler for url in urls
        }

    def handler_for(self, url: str) -> InferenceHandler | None:
        return self.handlers.get(url)


def test_each_url_that_the_runtime_serves_uses_its_handler_and_other_urls_a_proxy() -> None:
    runtime = EndpointsRuntime(("https://engine.example/artifact-1",))
    clients = DeploymentEngineClients(runtime, provider_key=None, timeout_seconds=5)

    served = ServedArtifact("a1", "https://engine.example/artifact-1", "model")
    assert clients.handler(served) is runtime.handlers["https://engine.example/artifact-1"]

    elsewhere = ServedArtifact("a2", "https://provider.example/v1", "model")
    proxy = clients.handler(elsewhere)
    assert proxy not in runtime.handlers.values()
    assert clients.handler(elsewhere) is proxy


def test_by_default_only_the_base_url_uses_the_runtime_handler() -> None:
    runtime = InferenceProxyRuntime(base_url="https://engine.example/base", inference_timeout_s=5)
    assert runtime.handler_for("https://engine.example/base") is not None
    assert runtime.handler_for("https://engine.example/other") is None


def test_only_engines_with_converted_calls_load_the_converter():
    def clients(runtime):
        return DeploymentEngineClients(runtime, provider_key=None, timeout_seconds=1.0)

    assert clients(InferenceProxyRuntime(base_url="http://engine", apis=("openai",))).converts_calls
    assert not clients(InferenceProxyRuntime(base_url="http://provider")).converts_calls
    assert not clients(None).converts_calls

"""How inference reaches the engine of each ``served_models`` row.

``DeploymentEngineClients`` holds the deployment's serving runtime. It changes no engine.
A row at a URL that the runtime serves uses the runtime's own handler for
that URL (``InferenceRuntime.handler_for``), with its dialect and its credentials. A row at another URL uses a
provider proxy with the deployment's provider key.
"""

from __future__ import annotations

from reef.core.serving import ServedArtifact
from reef.inference.contracts import InferenceHandler, InferenceRuntime
from reef.inference.engine_contracts import EngineClients
from reef.inference.http import InferenceProxyRuntime


class DeploymentEngineClients(EngineClients):
    """The engines of a separate inference service.

    Values: ``runtime`` is the deployment's serving runtime, or None for a deployment without one;
    ``provider_key`` is the deployment's provider key, or None; ``timeout_seconds`` bounds each call of a proxy
    handler; ``proxies`` holds the proxy handler of each other URL, made on first use.

    Purpose: service assembly gives it to the replica of the inference service.
    """

    def __init__(self, runtime: InferenceRuntime | None, *, provider_key: str | None, timeout_seconds: float) -> None:
        self.runtime = runtime
        self.provider_key = provider_key
        self.timeout_seconds = timeout_seconds
        self.proxies: dict[str, InferenceHandler] = {}

    @property
    def converts_calls(self) -> bool:
        return self.runtime is not None and self.runtime.client_apis != self.runtime.apis

    def handler(self, served: ServedArtifact) -> InferenceHandler:
        if self.runtime is not None:
            own = self.runtime.handler_for(served.url)
            if own is not None:
                return own
        found = self.proxies.get(served.url)
        if found is None:
            found = InferenceProxyRuntime(
                base_url=served.url, api_key=self.provider_key, inference_timeout_s=self.timeout_seconds
            ).inference_handler
            self.proxies[served.url] = found
        return found


__all__ = ["DeploymentEngineClients"]

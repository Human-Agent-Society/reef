"""Routed chat completions in the inference service, beside a Semantic Router that another system runs.

``reef.routing_deployment.lifecycle: external`` selects this mode. Each inference replica calls one router on its own
loopback. The replica serves a request of a manifest Scenario under the routing rules, and every other request on the
ordinary inference routes. A policy change is a new replica: the replica reads its manifest once.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace

from aiohttp import web
from aiohttp.typedefs import Handler

from reef.config.settings import ServiceSettings
from reef.core.errors import ServiceUnavailableError
from reef.core.http.web import add_public_route
from reef.core.http.wire import SCENARIO_HEADER, decode_header_value
from reef.inference.api.routed_chat import serve_routed_chat
from reef.inference.api.routed_inference import InferenceRetryPolicy, RoutedInference, RoutedRecords, RoutedScenario
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.startup_status import KnownScenarios
from reef.inference.connections import ProviderConnections
from reef.observability.operations import OperationMetrics
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle import PendingWrites
from reef.routing.managed.policy import RouterManagementClient, RouterPolicyError
from reef.routing.managed.renderer import EXTERNAL_IMAGE_MESSAGE, MANAGEMENT_TOKEN_ENV, SELECTION_TOKEN_ENV
from reef.routing.manifest import RoutingRequestError, RoutingSnapshot, is_router_config_hash
from reef.routing.preview import PreviewSettings, RoutingPreviewClient
from reef.routing.selection import TargetSelector
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)

#: How often a replica reads its router's health and runtime hash.
ROUTER_CHECK_INTERVAL_SECONDS = 5.0


class ReplicaRecords(RoutedRecords):
    """The Scenarios and records of an inference replica, which reads ``cache`` and appends to ``storage``.

    The replica registers no Scenario, as for its ordinary records. ``scenarios`` tells which Scenarios are registered:
    a manifest can name one that is not, or that was deleted. ``operations`` measures the replica's routed requests over
    all Scenarios.

    ``open_scenario`` ignores ``create``: a request that must create nothing asks ``has_scenario`` first, because the
    append of a record opens the storage of any name.
    """

    def __init__(self, cache: ServedModelsCache, storage: ScenarioStorage, scenarios: KnownScenarios) -> None:
        self.cache = cache
        self.storage = storage
        self.scenarios = scenarios
        self.operations = OperationMetrics(("serve/request",))

    def open_scenario(self, name: str, model: str, *, create: bool) -> RoutedScenario:
        return RoutedScenario(self.operations, self.cache.serving_config(name))

    def has_scenario(self, name: str) -> bool:
        # Read for each call: a kept answer would let calls reach a provider after the Scenario's deletion.
        try:
            return self.scenarios.has(name)
        except (ReefError, OSError) as exc:
            logger.warning("Could not check scenario registration for %s: %s", name, type(exc).__name__)
            raise ServiceUnavailableError("The registration of the scenario could not be read.") from exc

    def accept_record(self, item: AgentRecord) -> AgentRecord:
        return self.storage.append_record(item).item


class ReplicaRouter:
    """One replica's view of its router: the policy that requests use, and whether the replica can take traffic.

    Values: ``routing`` is the adapter of the replica's manifest. Its ``router_config_hash`` is the runtime that
    ``check`` last verified, or None before the first success. ``ready`` is true exactly when the last ``check``
    succeeded. Purpose: ``add_replica_routing`` makes it; its middleware and ``/readyz`` read it.

    ``check`` accepts a new runtime hash only after every enabled target and one selection per Scenario pass,
    so a router restart does not need a new replica.
    """

    def __init__(
        self,
        routing: RoutingAdapter,
        routed: RoutedInference,
        selector: TargetSelector,
        management: RouterManagementClient,
    ) -> None:
        self.routing = routing
        self.routed = routed
        self.selector = selector
        self.management = management
        self.ready = False

    async def verified_runtime_hash(self) -> str | None:
        """The hash of the runtime that the router serves, or None when it is not ready or not active."""
        runtime, is_ready = await asyncio.gather(
            asyncio.to_thread(self.management.runtime_hashes),
            asyncio.to_thread(self.management.ready),
        )
        if (
            not is_ready
            or runtime.activation_status != "active"
            or runtime.active_runtime_hash != runtime.generated_runtime_hash
            or runtime.active_runtime_hash is None
            or not is_router_config_hash(runtime.active_runtime_hash)
        ):
            return None
        return runtime.active_runtime_hash

    async def check(self) -> None:
        """Set ``ready`` from one reading of the router; publish a new runtime only after it passes."""
        try:
            runtime_hash = await self.verified_runtime_hash()
            if runtime_hash is not None and runtime_hash != self.routing.router_config_hash:
                candidate = replace(self.routing, router_config_hash=runtime_hash)
                await candidate.check_ready()
                await self.selector.check_ready(candidate)
                self.routing = candidate
                logger.info("routing uses router runtime %s", runtime_hash)
        except (RouterPolicyError, RoutingRequestError) as exc:
            logger.warning("routing check failed: %s", exc)
            runtime_hash = None
        ready = runtime_hash is not None
        if self.ready and not ready:
            logger.error("the router is not ready; this replica stops taking traffic")
        self.ready = ready

    async def watch(self) -> None:
        while True:
            await self.check()
            await asyncio.sleep(ROUTER_CHECK_INTERVAL_SECONDS)


def add_replica_routing(
    app: web.Application,
    settings: ServiceSettings,
    records: ReplicaRecords,
    *,
    stream_rewrites: tuple[str, ...],
    environ: Mapping[str, str] | None = None,
) -> None:
    """Serve the Scenarios of ``settings.routing_manifest`` through their router on ``app``, and add ``/readyz``.

    Assembly verifies that this deployment trains neither weights nor a harness before calling this function.
    ``stream_rewrites`` are the names of the changes to its streams (``run.stream_rewrites`` of the adapter).

    Raise ``ValueError`` when the deployment cannot route: no service token, an invalid manifest or one that does
    not name its router image (Reef builds an image only for a managed
    deployment), or a missing router token or provider credential.
    """
    if settings.routing_manifest is None:
        raise ValueError("replica routing requires reef.routing-manifest")
    environment = os.environ if environ is None else environ
    if not settings.tokens:
        raise ValueError("routing requires a service token")
    for name in (MANAGEMENT_TOKEN_ENV, SELECTION_TOKEN_ENV):
        if not environment.get(name):
            raise ValueError(f"external routing requires environment variable {name}")
    policy = settings.routing_deployment
    if settings.port == policy.sr_management_port:
        raise ValueError("reef.port must differ from routing sr_management_port")
    snapshot = RoutingSnapshot.load(settings.routing_manifest)
    if snapshot.semantic_router_image is None:
        raise ValueError(EXTERNAL_IMAGE_MESSAGE)
    routing = RoutingAdapter.from_snapshot(
        snapshot, router_config_hash=None, credential_environment=environment, timeout_s=settings.inference_timeout_s
    )
    selector = RoutingPreviewClient(
        PreviewSettings(
            f"http://127.0.0.1:{policy.sr_management_port}",
            environment[SELECTION_TOKEN_ENV],
            policy.selection_timeout_seconds,
            policy.preview_max_concurrency,
        )
    )
    writes = PendingWrites()
    connections = ProviderConnections(settings.inference_connection_limit)
    retry = InferenceRetryPolicy(
        initial_s=settings.inference_retry_initial_s,
        max_s=settings.inference_retry_max_s,
        timeout_s=settings.inference_retry_timeout_s,
    )
    router = ReplicaRouter(
        routing,
        RoutedInference(records, selector, retry, writes, connections),
        selector,
        RouterManagementClient(policy.sr_management_port, environment[MANAGEMENT_TOKEN_ENV]),
    )

    @web.middleware
    async def route_manifest_scenarios(request: web.Request, handler: Handler) -> web.StreamResponse:
        names = (decode_header_value(name).strip() for name in request.headers.getall(SCENARIO_HEADER, ()))
        if (
            request.method == "POST"
            and request.path == "/v1/chat/completions"
            and any(name in routing.snapshot.scenarios for name in names)
        ):
            return await serve_routed_chat(request, router.routing, router.routed, stream_rewrites=stream_rewrites)
        return await handler(request)

    async def readiness(request: web.Request) -> web.Response:
        return web.json_response({"ready": router.ready}, status=200 if router.ready else 503)

    async def run_router_checks(app: web.Application) -> AsyncIterator[None]:
        await selector.start()
        watch = asyncio.create_task(router.watch())
        try:
            yield
        finally:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
            # All requests have ended, so a write that has not finished is the last write of a cancelled request.
            if not await writes.wait(policy.finalization_timeout_seconds):
                logger.error("routed record writes did not finish; %d are still pending", len(writes.tasks))
            await selector.close()

    # After authentication and error translation, so a routed request gets both.
    app.middlewares.append(route_manifest_scenarios)
    add_public_route(app, "inference.get_readiness", readiness)
    # Cleanup contexts end in reverse order: the routed calls' connections close after their writes end.
    app.cleanup_ctx.append(connections.while_app_runs)
    app.cleanup_ctx.append(run_router_checks)


__all__ = ["ROUTER_CHECK_INTERVAL_SECONDS", "ReplicaRecords", "ReplicaRouter", "add_replica_routing"]

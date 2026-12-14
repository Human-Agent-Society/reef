from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web

from reef.api.auth import normalize_tokens
from reef.api.cors import configure_browser_access
from reef.api.inference.routed_chat import register_routed_chat
from reef.api.inference.service import adapter_stream_rewrites, deployment_replica
from reef.api.lifecycle import (
    LifecycleSettings,
    PendingWrites,
    RequestAcceptance,
    RoutingPublisher,
    configure_owner_watch,
    create_acceptance_middleware,
    create_control_app,
    register_admission,
)
from reef.api.request_handling import InferenceRetryPolicy, RequestHandling
from reef.api.routes import register_data_service_routes, register_routes
from reef.api.routes.harness import register_harness_routes
from reef.api.routes.records import register_record_routes
from reef.api.web import service_application
from reef.artifact.sources import ArtifactSources
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.operations.harness_imports import QueuedImports
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.control.scenario.live_objects import harness_adapter
from reef.inference.interfaces import InferenceHandler
from reef.routing.manifest import RoutingAdapter, RoutingRequestError, RoutingSnapshot, check_policy_change
from reef.routing.preview import PreviewSettings, RoutingPreviewClient
from reef.storage.scenario.records import RecordRetention

logger = logging.getLogger(__name__)
_RECORD_RETENTION_INTERVAL_SECONDS = 60.0
#: How often the data service calls ``DataStore.maintain``.
DATA_STORE_MAINTENANCE_SECONDS = 300.0
REQUEST_HANDLING_KEY = web.AppKey("reef_request_handling", RequestHandling)
#: The private lifecycle application of a managed child; ``serve_managed`` serves it on the control socket.
CONTROL_APPLICATION = web.AppKey("reef_control_application", web.Application)
#: The runner of the recipes' calls, in an app that makes them (``get_recipe_calls``).
RECIPE_CALLS_KEY = web.AppKey("reef_recipe_calls", RecipeCallRunner)
#: The only public routes of a routed deployment: chat completions, feedback, and liveness.
ROUTED_PUBLIC_ROUTES = frozenset({("POST", "/v1/chat/completions"), ("POST", "/reef/report"), ("GET", "/healthz")})


def get_recipe_calls(app: web.Application) -> RecipeCallRunner | None:
    """The runner of the recipes' calls of a Reef app, or None for an app that makes none. A deployment gives it its
    trajectory processor before the app starts (``RecipeCallRunner.use_processor``)."""
    return app.get(RECIPE_CALLS_KEY)


def get_dispatcher(app: web.Application) -> Dispatcher:
    """The dispatcher that a Reef app serves; extension routes read scenario state through it.

    Raises ``KeyError`` for an app that ``create_app`` did not build.
    """
    return app[REQUEST_HANDLING_KEY].dispatcher


@web.middleware
async def routed_routes_only(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    """Answer 404 for every route a routed deployment does not serve, before the route runs."""
    if (request.method, request.path) not in ROUTED_PUBLIC_ROUTES:
        raise web.HTTPNotFound(text=f"{request.method} {request.path} is not served by a routed deployment")
    return await handler(request)


async def _maintain_records(dispatcher: Dispatcher, retention: RecordRetention, stopped: asyncio.Event) -> None:
    while not stopped.is_set():
        try:
            purged = await asyncio.to_thread(dispatcher.prune_record_archives, retention)
            if purged:
                logger.warning("record capacity limit evicted %d bodies; training data may be incomplete", purged)
        except Exception:
            logger.exception("record retention failed; will retry on the next sweep")
        try:
            await asyncio.wait_for(stopped.wait(), timeout=_RECORD_RETENTION_INTERVAL_SECONDS)
        except TimeoutError:
            continue


class RoutingPublication(RoutingPublisher):
    """Replace the service's routing policy, router runtime and per-target handlers together.

    It holds ``request_handling`` and reads and replaces only its ``routing`` adapter.
    ``current`` returns it, None without routing. ``candidate`` refuses when routing is off, loads the
    manifest, and refuses one whose digest is not ``snapshot_version`` or that ``check_policy_change``
    refuses (a changed classifier, automatic model or set of Scenario names). Otherwise it builds the
    candidate's adapter with ``RoutingAdapter.from_snapshot`` from the current adapter's credential
    environment and inference timeout, which refuses a target whose credential variable is missing there.
    ``publish`` assigns that adapter in one step; a refusal leaves the adapter unchanged. ``check_ready``
    refuses a missing or unpublished runtime, then checks every provider and selects once for every Scenario.
    """

    def __init__(self, request_handling: RequestHandling) -> None:
        self.request_handling = request_handling

    def current(self) -> RoutingAdapter | None:
        return self.request_handling.routing

    async def check_ready(self) -> None:
        routing = self.request_handling.routing
        selector = self.request_handling.selector
        if routing is None or routing.router_config_hash is None or selector is None:
            raise RoutingRequestError("routing has no verified router runtime", code="routing_unpublished", status=503)
        await routing.check_ready()
        await selector.check_ready(routing)

    def candidate(self, manifest_path: str, snapshot_version: str, router_config_hash: str | None) -> RoutingAdapter:
        current = self.request_handling.routing
        if current is None:
            raise ValueError("routing is not enabled")
        snapshot = RoutingSnapshot.load(manifest_path)
        if snapshot.version != snapshot_version:
            raise ValueError("manifest does not have the requested snapshot version")
        # The owner checked this before changing the router; the child keeps its own boundary.
        check_policy_change(current.snapshot, snapshot)
        return RoutingAdapter.from_snapshot(
            snapshot,
            router_config_hash=router_config_hash,
            credential_environment=current.credential_environment,
            timeout_s=current.inference_timeout_s,
        )

    def publish(self, manifest_path: str, snapshot_version: str, router_config_hash: str) -> None:
        # One assignment: a request admitted later captures the new manifest, runtime hash and handlers together.
        self.request_handling.routing = self.candidate(manifest_path, snapshot_version, router_config_hash)


def maintain_data_store(app: web.Application, dispatcher: Dispatcher) -> None:
    """While ``app`` runs, call ``DataStore.maintain`` every ``DATA_STORE_MAINTENANCE_SECONDS``, when ``dispatcher``
    runs the data service and has a data store. A failed call is logged, and the next call tries again.

    Every call runs on one thread that only the maintenance uses. The C allocator keeps the memory that a thread
    frees for the next allocation of that thread. So calls on the threads that answer the routes would keep the
    memory of a call once for each of those threads."""
    data_store = dispatcher.data_store
    if not dispatcher.services.runs_data or data_store is None:
        return

    async def maintain(app: web.Application):
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        maintenance_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-data-maintenance")

        async def run() -> None:
            while not stopped.is_set():
                try:
                    await loop.run_in_executor(maintenance_thread, data_store.maintain)
                except Exception:
                    logger.exception("data store maintenance failed; will retry on the next run")
                try:
                    await asyncio.wait_for(stopped.wait(), timeout=DATA_STORE_MAINTENANCE_SECONDS)
                except TimeoutError:
                    continue

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            # Let a running call finish before the dispatcher closes the data store.
            stopped.set()
            await task
            maintenance_thread.shutdown()

    app.cleanup_ctx.append(maintain)


def create_data_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    console_origins: Iterable[str] = (),
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
) -> web.Application:
    """The HTTP app of the data service: the data routes and the reads of what each scenario stores.

    ``dispatcher`` runs the data service and no control (``reef serve --service data``): it loads each scenario
    on demand, for the checks of a data write and for the reads. The app closes it on cleanup.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the body of a task archive.
    """
    if not dispatcher.services.runs_data:
        raise ValueError("the data app runs the data service: build its dispatcher with the data service")
    request_handling = RequestHandling(dispatcher)
    app = service_application(tokens)
    configure_browser_access(app, console_origins)
    app[REQUEST_HANDLING_KEY] = request_handling
    register_data_service_routes(
        app,
        request_handling=request_handling,
        evaluation_reads=EvaluationReads(dispatcher, EvaluationResults(dispatcher)),
        max_task_archive_bytes=max_task_archive_bytes,
    )
    maintain_data_store(app, dispatcher)

    async def cleanup(app: web.Application) -> None:
        await asyncio.to_thread(dispatcher.close)

    app.on_cleanup.append(cleanup)
    return app


def create_harness_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    console_origins: Iterable[str] = (),
    inference_url: str | None = None,
) -> web.Application:
    """The HTTP app of the harness service: the routes that a harness client calls (RFC #1048, harness supplement).

    ``dispatcher`` runs the harness service and no control (``reef serve --service harness``): it loads each
    scenario on demand, without activating it, and reads its commits and artifacts. An import goes to control as a
    ``harness_sync`` item (``QueuedImports``). ``inference_url`` is ``harness.inference_url``. The app closes the
    dispatcher on cleanup.
    """
    if not dispatcher.services.runs_harness or dispatcher.services.runs_control:
        raise ValueError("the harness app runs the harness service without control")
    request_handling = RequestHandling(dispatcher, inference_url=inference_url)
    app = service_application(tokens)
    configure_browser_access(app, console_origins)
    app[REQUEST_HANDLING_KEY] = request_handling
    register_harness_routes(app, request_handling=request_handling, imports=QueuedImports(dispatcher.queue))

    async def cleanup(app: web.Application) -> None:
        await asyncio.to_thread(dispatcher.close)

    app.on_cleanup.append(cleanup)
    return app


def create_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    evaluation_tokens: str | Iterable[str] | None = None,
    console_origins: Iterable[str] = (),
    inference_handler: InferenceHandler | None = None,
    inference_retry_policy: InferenceRetryPolicy | None = None,
    close_dispatcher: bool = False,
    record_retention: RecordRetention | None = None,
    open_local_cycles_at: str | None = None,
    routing: RoutingAdapter | None = None,
    lifecycle: LifecycleSettings | None = None,
    preview: PreviewSettings | None = None,
    evaluations: ArtifactEvaluations | None = None,
    recipe_calls: RecipeCallRunner | None = None,
    artifact_imports: ArtifactImports | None = None,
    harness_inference_url: str | None = None,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
    upstream_api_key: str | None = None,
    inference_timeout_s: float = 300.0,
    inference_connection_limit: int | None = None,
) -> web.Application:
    """Build the HTTP app around an existing dispatcher; close it only when requested.

    ``open_local_cycles_at``: the address this app answers at; once it accepts
    a connection, the dispatcher's held local cycles open (see
    ``Dispatcher(hold_local_cycles=True)``). ``evaluation_tokens`` open the
    evaluation routes only (see ``create_authentication_middleware``).
    ``routing`` serves chat completions through scenario-scoped targets; its
    automatic requests are selected by the Semantic Router's routing preview
    that ``preview`` names, and the app owns that client's session. A routed
    app serves only chat completions, reports and ``/healthz``.

    Without ``lifecycle``, startup checks every enabled target and one preview
    per Scenario. A managed child (``lifecycle``) instead starts closed, with
    no verified router runtime; its owner publishes one and opens admission
    through the control application stored under ``CONTROL_APPLICATION``.

    ``evaluations`` runs the artifact evaluations of the evaluation write routes,
    and the automatic ones while the app runs; None runs the routes' evaluations
    with reef-eval's Harbor lab and evaluates no new artifact. The evaluation
    read routes read through an ``EvaluationReads`` that the app makes with the
    ``results`` of ``evaluations``.
    ``recipe_calls`` makes the calls that the recipes ask control for while the app runs; None makes none.
    ``artifact_imports`` reads and holds artifact imports; None reads the
    built-in sources into the system's temporary directory.
    ``harness_inference_url`` is ``harness.inference_url``: where a client's harness layer sends its model calls.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the body of a task archive, when
    the app serves the data routes.
    ``record_retention`` runs ``Dispatcher.prune_record_archives`` with it when the app starts and every 60 seconds
    after that; None runs no record retention.

    Without routing, the app serves control's routes and the routes of each other service that ``dispatcher`` runs
    (``register_routes``). When it runs the inference service, the model routes answer through the replica of
    ``deployment_replica``, with ``upstream_api_key`` and ``inference_timeout_s`` (``inference.upstream_api_key``,
    ``inference.timeout_s``), or through ``inference_handler`` when the caller gives one. The replica, and routed calls
    with routing, share provider connections while the app runs; each pool opens at most
    ``inference_connection_limit`` connections at once (``inference.connection_limit``), or any number when it is None.
    """
    # Read ``tokens`` once: an iterator is empty after one pass, and no tokens would turn authentication off.
    accepted_tokens = normalize_tokens(tokens)
    if routing is not None:
        if not accepted_tokens:
            raise ValueError("routing requires a service token")
        if dispatcher.live.training_facts is not None or dispatcher.live.harness_facts is not None:
            raise ValueError(
                "routing requires a deployment that trains nothing: no training.backend and no harness section"
            )
        if preview is None:
            raise ValueError("routing requires the Semantic Router preview settings")
    elif preview is not None:
        raise ValueError("Semantic Router preview settings require a routing manifest")
    if lifecycle is not None and (
        routing is None
        or lifecycle.snapshot_version != routing.snapshot.version
        or (lifecycle.router_config_hash or None) != routing.router_config_hash
    ):
        raise ValueError("managed lifecycle requires its exact routing snapshot and router runtime")
    if lifecycle is None and routing is not None and routing.router_config_hash is None:
        raise ValueError("an unmanaged routed app needs a verified router runtime hash")
    writes = None if lifecycle is None else PendingWrites()
    selector = None if preview is None else RoutingPreviewClient(preview)
    publisher = dispatcher.publisher
    if publisher is None:
        raise ValueError("the Reef app runs control: build its dispatcher with the control service")
    request_handling = RequestHandling(
        dispatcher,
        inference_url=harness_inference_url,
        retry_policy=inference_retry_policy,
        routing=routing,
        writes=writes,
        selector=selector,
        connection_limit=inference_connection_limit,
    )
    app = service_application(accepted_tokens, evaluation_tokens=evaluation_tokens)
    app[REQUEST_HANDLING_KEY] = request_handling
    if close_dispatcher:

        async def stop_taking_work(app: web.Application) -> None:
            # The first shutdown hook, before any later hook waits, such as the finalization of managed requests:
            # the workers take no new work from now on, and a stop deadline starts here.
            app[REQUEST_HANDLING_KEY].dispatcher.workers.begin_stop()

        app.on_shutdown.append(stop_taking_work)
    if routing is not None:
        app.middlewares.insert(1, routed_routes_only)
        app.cleanup_ctx.append(request_handling.routed.connections.while_app_runs)
    if lifecycle is not None and writes is not None:
        managed = RequestAcceptance(lifecycle, writes, publisher=RoutingPublication(request_handling))
        # Inside authentication, outside error translation, so generated error
        # responses for admitted requests also complete within their root lease.
        app.middlewares.insert(len(app.middlewares) - 1, create_acceptance_middleware(managed))
        register_admission(app, managed)
        app[CONTROL_APPLICATION] = create_control_app(managed)
        owner_fd = os.environ.get("REEF_ROUTING_OWNER_FD")
        if owner_fd is not None:
            configure_owner_watch(app, managed, int(owner_fd))

        async def finalize_requests(app: web.Application) -> None:
            managed.owner_lost()
            if not await writes.wait(lifecycle.finalization_timeout_seconds):
                logger.error(
                    "managed request finalization deadline exceeded with %d pending writes", len(writes.tasks)
                )

        app.on_shutdown.append(finalize_requests)
    configure_browser_access(app, console_origins)
    artifact_evaluations = ArtifactEvaluations(dispatcher) if evaluations is None else evaluations
    if routing is None:
        register_routes(
            app,
            request_handling=request_handling,
            replica=(
                deployment_replica(
                    dispatcher.coordination.served_models,
                    dispatcher.record_storage,
                    dispatcher.live.runtime,
                    upstream_api_key=upstream_api_key,
                    inference_timeout_s=inference_timeout_s,
                    stream_rewrites=adapter_stream_rewrites(harness_adapter(dispatcher.live)),
                    inference_handler=inference_handler,
                    connection_limit=inference_connection_limit,
                )
                if dispatcher.services.runs_inference
                else None
            ),
            evaluations=artifact_evaluations,
            evaluation_reads=EvaluationReads(dispatcher, artifact_evaluations.results),
            imports=(
                ArtifactImports(
                    ArtifactSources.from_setting(()), Path(tempfile.gettempdir()) / "reef-artifact-imports"
                )
                if artifact_imports is None
                else artifact_imports
            ),
            max_task_archive_bytes=max_task_archive_bytes,
        )
    else:
        register_routed_chat(app, request_handling=request_handling)
        register_record_routes(app, request_handling=request_handling)
    if routing is not None and selector is not None:

        async def run_selection(app: web.Application) -> AsyncIterator[None]:
            # One selector for the app's lifetime, closed after requests have drained.
            await selector.start()
            try:
                if lifecycle is None:
                    await routing.check_ready()
                    await selector.check_ready(routing)
                # A managed child checks both later, before each open, under the runtime its owner publishes.
                yield
            finally:
                await selector.close()

        app.cleanup_ctx.append(run_selection)

    async def evaluate_new_artifacts(app: web.Application):
        artifact_evaluations.open()
        try:
            yield
        finally:
            await asyncio.to_thread(artifact_evaluations.close)

    app.cleanup_ctx.append(evaluate_new_artifacts)
    if recipe_calls is not None:
        app[RECIPE_CALLS_KEY] = recipe_calls

        async def make_recipe_calls(app: web.Application):
            recipe_calls.open()
            try:
                yield
            finally:
                await asyncio.to_thread(recipe_calls.close)

        app.cleanup_ctx.append(make_recipe_calls)
    maintain_data_store(app, request_handling.dispatcher)
    if record_retention is not None:

        async def maintain_records(app: web.Application):
            stopped = asyncio.Event()
            task = asyncio.create_task(_maintain_records(request_handling.dispatcher, record_retention, stopped))
            try:
                yield
            finally:
                # Let an in-flight retention sweep finish before closing the dispatcher.
                stopped.set()
                await task

        app.cleanup_ctx.append(maintain_records)
    if open_local_cycles_at is not None:
        address = urlsplit(open_local_cycles_at)
        host, port = address.hostname or "127.0.0.1", address.port or 80

        async def open_local_cycles(app: web.Application):
            async def once_listening() -> None:
                while True:
                    try:
                        _reader, writer = await asyncio.open_connection(host, port)
                    except OSError:
                        await asyncio.sleep(0.1)
                        continue
                    writer.close()
                    break
                await asyncio.to_thread(app[REQUEST_HANDLING_KEY].dispatcher.open_local_cycles)

            # on_startup runs before the site listens: wait for the socket, off the startup path.
            task = asyncio.create_task(once_listening())
            try:
                yield
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        app.cleanup_ctx.append(open_local_cycles)
    if close_dispatcher:

        async def stop_local_cycles(app: web.Application) -> None:
            # The listening socket is closed by now: a harness cycle's calls through Reef fail from here on.
            app[REQUEST_HANDLING_KEY].dispatcher.stop_local_cycles()

        async def cleanup(app: web.Application) -> None:
            await asyncio.to_thread(app[REQUEST_HANDLING_KEY].dispatcher.close)

        app.on_shutdown.append(stop_local_cycles)
        app.on_cleanup.append(cleanup)
    return app


__all__ = [
    "RequestHandling",
    "create_app",
    "create_data_app",
    "get_dispatcher",
]

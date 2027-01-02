"""The HTTP apps of control and of the harness service: ``create_app`` builds the app of a Reef deployment around a
dispatcher, and ``create_harness_app`` the app of the harness service alone."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web

from reef.artifact.sources import ArtifactSources
from reef.control.api.request_handling import RequestHandling
from reef.control.api.routes import register_routes
from reef.control.api.routes.harness import register_harness_routes
from reef.control.api.routes.records import register_record_routes
from reef.control.data_access import maintain_training_data
from reef.control.dispatcher import Dispatcher
from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.control.evaluations.activation.automatic import NewArtifacts
from reef.control.evaluations.admission.accepted import AcceptedEvaluations
from reef.control.evaluations.admission.admission import EvaluationAdmission
from reef.control.evaluations.service import ArtifactEvaluations
from reef.control.evaluations.settlement.results import EvaluationResults
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.harness_imports import QueuedImports
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.control.scenario.live_objects import harness_adapter
from reef.control.scenario.registry import ScenarioDirectory
from reef.control.workers.serving import ServingWorker
from reef.core.cancellation import cancel_and_wait
from reef.core.http.auth import RequestAuthorizer, normalize_tokens
from reef.core.http.cors import configure_browser_access
from reef.core.http.drain import finish_requests_on_stop
from reef.core.http.errors import MODEL_ROUTES, error_response, raised_answer, translate_errors
from reef.core.http.web import add_public_route, service_application
from reef.harness.adapters import adapter_stream_rewrites
from reef.inference.api.app import deployment_replica
from reef.inference.api.routed_chat import serve_routed_chat
from reef.inference.api.routed_inference import InferenceRetryPolicy
from reef.inference.api.row_selection import StartingScenarioListener
from reef.inference.api.startup_status import KnownScenarios
from reef.inference.contracts import InferenceHandler
from reef.inference.named_models import NamedModels
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle import (
    ADMITTED_ROUTING,
    LifecycleSettings,
    PendingWrites,
    RequestAcceptance,
    RoutingPublisher,
)
from reef.routing.lifecycle_app import (
    configure_owner_watch,
    create_acceptance_middleware,
    create_control_app,
    register_admission,
)
from reef.routing.manifest import RoutingRequestError, RoutingSnapshot, check_policy_change
from reef.routing.preview import PreviewSettings, RoutingPreviewClient
from reef.storage.scenario.records import RecordRetention

logger = logging.getLogger(__name__)
#: How often an app with record retention calls ``DispatcherLifecycle.prune_record_archives``.
RECORD_RETENTION_SECONDS = 60.0
#: How often the data service calls ``DataStore.maintain``.
DATA_STORE_MAINTENANCE_SECONDS = 300.0
REQUEST_HANDLING_KEY = web.AppKey("reef_request_handling", RequestHandling)
#: The private lifecycle application of a managed child; ``reef.routing.lifecycle_app.serve_managed`` serves it.
CONTROL_APPLICATION = web.AppKey("reef_control_application", web.Application)
#: The only public routes of a routed deployment: chat completions, feedback, and liveness.
ROUTED_PUBLIC_ROUTES = frozenset({("POST", "/v1/chat/completions"), ("POST", "/reef/report"), ("GET", "/healthz")})


def get_dispatcher(app: web.Application) -> Dispatcher:
    """The dispatcher that a Reef app serves; extension routes read scenario state through it.

    Raises ``KeyError`` for an app that ``create_app`` did not build.
    """
    return app[REQUEST_HANDLING_KEY].dispatcher


def own_dispatcher(app: web.Application, dispatcher: Dispatcher) -> None:
    """Close an app-owned dispatcher after its users stop, including when startup fails.

    aiohttp unwinds the contexts it entered in reverse order. A failed startup skips
    ordinary on_cleanup handlers, so enter the dispatcher's context first.
    """

    async def lifetime(app: web.Application) -> AsyncIterator[None]:
        yield
        await asyncio.to_thread(dispatcher.close)

    app.cleanup_ctx.insert(0, lifetime)


@web.middleware
async def routed_routes_only(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    """Answer 404 in the JSON error body for every route a routed deployment does not serve, before acceptance."""
    if (request.method, request.path) not in ROUTED_PUBLIC_ROUTES:
        raise raised_answer(
            error_response(
                404,
                "not_found",
                f"{request.method} {request.path} is not served by a routed deployment",
                retryable=False,
            )
        )
    return await handler(request)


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
    data_store = dispatcher.data.store
    if not dispatcher.services.runs_data or data_store is None:
        return

    async def maintain(app: web.Application):
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        maintenance_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reef-data-maintenance")

        async def run() -> None:
            while not stopped.is_set():
                try:
                    await loop.run_in_executor(
                        maintenance_thread, maintain_training_data, data_store, dispatcher.coordination.work_queue
                    )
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


def create_harness_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    console_origins: Iterable[str] = (),
    allowed_hosts: Iterable[str] = (),
    bind_host: str | None = None,
    inference_url: str | None = None,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """The HTTP app of the harness service: the routes that a harness client calls (RFC #1048, harness supplement).

    ``dispatcher`` runs the harness service and no control (``reef serve --service harness``): it loads each
    scenario on demand, without activating it, and reads its commits and artifacts. An import goes to control as a
    ``harness_sync`` item (``QueuedImports``). ``inference_url`` is ``harness.inference_url``. ``allowed_hosts`` and
    ``bind_host`` extend the ``Host`` headers accepted when authentication is disabled. ``authorizer`` replaces the
    default bearer-token authorizer when given. The app closes the dispatcher on cleanup.
    """
    if not dispatcher.services.runs_harness or dispatcher.services.runs_control:
        raise ValueError("the harness app runs the harness service without control")
    request_handling = RequestHandling(dispatcher, inference_url=inference_url)
    app = service_application(tokens, authorizer=authorizer)
    configure_browser_access(app, console_origins, allowed_hosts=allowed_hosts, bind_host=bind_host)
    app[REQUEST_HANDLING_KEY] = request_handling
    register_harness_routes(
        app, request_handling=request_handling, imports=QueuedImports(dispatcher.coordination.work_queue)
    )

    own_dispatcher(app, dispatcher)
    finish_requests_on_stop(app)
    return app


@dataclass(frozen=True)
class DirectoryScenarios(KnownScenarios):
    """The scenarios that control's registry has loaded or registered (``ScenarioDirectory.has``).

    Values: ``directory`` is the dispatcher's scenario directory. Purpose: the ``KnownScenarios`` of the inference
    replica that control's own process runs.
    """

    directory: ScenarioDirectory

    def has(self, scenario: str) -> bool:
        return self.directory.has(scenario)


def register_routed_chat(app: web.Application, *, request_handling: RequestHandling) -> None:
    async def chat(request: web.Request) -> web.StreamResponse:
        return await serve_routed_chat(
            request,
            # Before the upload: a managed deployment already captured its adapter when it admitted this request.
            request.get(ADMITTED_ROUTING, request_handling.routing),
            request_handling.routed,
            stream_rewrites=adapter_stream_rewrites(harness_adapter(request_handling.dispatcher.live)),
        )

    # A routed chat is a model call: its client reads a provider's error bodies (``MODEL_ROUTES``).
    app.setdefault(MODEL_ROUTES, set()).add(add_public_route(app, "inference.post_chat_completions", chat))


def check_routing_settings(
    dispatcher: Dispatcher,
    accepted_tokens: frozenset[str],
    routing: RoutingAdapter | None,
    lifecycle: LifecycleSettings | None,
    preview: PreviewSettings | None,
) -> None:
    """Check that the routing arguments of ``create_app`` agree. ``ValueError`` when they do not.

    A routed app needs a service token, a dispatcher that trains nothing, and ``preview``; an app without routing
    takes no ``preview``. A managed app (``lifecycle``) needs the routing snapshot and router runtime that
    ``lifecycle`` names. An unmanaged routed app needs a verified router runtime hash."""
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


def serve_managed_lifecycle(
    app: web.Application, request_handling: RequestHandling, lifecycle: LifecycleSettings, writes: PendingWrites
) -> None:
    """Make ``app`` a managed child: it admits requests only while its owner keeps admission open.

    It adds the acceptance middleware and the admission routes, and stores the control application under
    ``CONTROL_APPLICATION``. When ``REEF_ROUTING_OWNER_FD`` is set, it watches the owner through that file
    descriptor. On shutdown, it waits up to ``lifecycle.finalization_timeout_seconds`` for ``writes`` to finish,
    and logs an error when they do not."""
    managed = RequestAcceptance(lifecycle, writes, publisher=RoutingPublication(request_handling))
    # Inside authentication, outside error translation, so generated error
    # responses for admitted requests also complete within their root lease.
    app.middlewares.insert(app.middlewares.index(translate_errors), create_acceptance_middleware(managed))
    register_admission(app, managed)
    app[CONTROL_APPLICATION] = create_control_app(managed)
    owner_fd = os.environ.get("REEF_ROUTING_OWNER_FD")
    if owner_fd is not None:
        configure_owner_watch(app, managed, int(owner_fd))

    async def finalize_requests(app: web.Application) -> None:
        managed.owner_lost()
        if not await writes.wait(lifecycle.finalization_timeout_seconds):
            logger.error("managed request finalization deadline exceeded with %d pending writes", len(writes.tasks))

    app.on_shutdown.append(finalize_requests)


def run_routing_selection(
    app: web.Application, routing: RoutingAdapter, selector: RoutingPreviewClient, *, managed: bool
) -> None:
    """While ``app`` runs, keep ``selector`` started; close it after the requests drain.

    An unmanaged app checks ``routing`` and ``selector`` at startup, and a failed check stops the startup. A managed
    child (``managed``) checks both later, before each open, under the runtime that its owner publishes."""

    async def run_selection(app: web.Application) -> AsyncIterator[None]:
        await selector.start()
        try:
            if not managed:
                await routing.check_ready()
                await selector.check_ready(routing)
            yield
        finally:
            await selector.close()

    app.cleanup_ctx.append(run_selection)


def open_while_app_runs(app: web.Application, evaluations: ArtifactEvaluations) -> None:
    """Call ``evaluations.open()`` when ``app`` starts, and ``evaluations.close()`` in a worker thread when it stops."""

    async def run(app: web.Application) -> AsyncIterator[None]:
        evaluations.open()
        try:
            yield
        finally:
            await asyncio.to_thread(evaluations.close)

    app.cleanup_ctx.append(run)


def maintain_records(app: web.Application, dispatcher: Dispatcher, retention: RecordRetention) -> None:
    """While ``app`` runs, call ``DispatcherLifecycle.prune_record_archives`` with ``retention`` when it starts and every
    ``RECORD_RETENTION_SECONDS`` after that. A failed call is logged, and the next call tries again. A call that
    evicts record bodies logs a warning."""

    async def maintain(app: web.Application) -> AsyncIterator[None]:
        stopped = asyncio.Event()

        async def run() -> None:
            while not stopped.is_set():
                try:
                    purged = await asyncio.to_thread(dispatcher.lifecycle.prune_record_archives, retention)
                    if purged:
                        logger.warning(
                            "record capacity limit evicted %d bodies; training data may be incomplete", purged
                        )
                except Exception:
                    logger.exception("record retention failed; will retry on the next sweep")
                try:
                    await asyncio.wait_for(stopped.wait(), timeout=RECORD_RETENTION_SECONDS)
                except TimeoutError:
                    continue

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            # Let an in-flight retention sweep finish before closing the dispatcher.
            stopped.set()
            await task

    app.cleanup_ctx.append(maintain)


def open_local_cycles_once_listening(app: web.Application, dispatcher: Dispatcher, address: str) -> None:
    """When ``app`` starts, wait until ``address`` accepts a connection, then open the held local cycles of
    ``dispatcher`` (``Dispatcher.open_local_cycles``). The wait stops when the app stops."""
    parts = urlsplit(address)
    host, port = parts.hostname or "127.0.0.1", parts.port or 80

    async def open_local_cycles(app: web.Application) -> AsyncIterator[None]:
        async def once_listening() -> None:
            while True:
                try:
                    _reader, writer = await asyncio.open_connection(host, port)
                except OSError:
                    await asyncio.sleep(0.1)
                    continue
                writer.close()
                break
            await asyncio.to_thread(dispatcher.open_local_cycles)

        # on_startup runs before the site listens: wait for the socket, off the startup path.
        task = asyncio.create_task(once_listening())
        try:
            yield
        finally:
            await cancel_and_wait(task)

    app.cleanup_ctx.append(open_local_cycles)


def assemble_evaluations(
    dispatcher: Dispatcher,
    *,
    task_sandbox_provider: str = "docker",
    new_artifacts: NewArtifacts | None = None,
    sources: ArtifactSources | None = None,
    requires_prepared_templates: bool = False,
    pin_task_files: bool = False,
    require_pinned_inputs: bool = False,
) -> ArtifactEvaluations:
    """Build the evaluation writers against the reader and queue of this deployment. Start no worker."""
    if not isinstance(requires_prepared_templates, bool):
        raise TypeError("requires_prepared_templates is a bool")
    if not isinstance(pin_task_files, bool):
        raise TypeError("pin_task_files is a bool")
    if not isinstance(require_pinned_inputs, bool):
        raise TypeError("require_pinned_inputs is a bool")
    results = EvaluationResults(
        dispatcher.lifecycle.access,
        dispatcher.evaluation_reads.work,
        dispatcher.serving,
        dispatcher.work_retention_seconds,
    )
    admission = EvaluationAdmission(
        dispatcher.lifecycle.candidates,
        AcceptedEvaluations(results),
        dispatcher.data,
        task_sandbox_provider=task_sandbox_provider,
        sources=ArtifactSources.from_setting(()) if sources is None else sources,
        served_models=dispatcher.coordination.served_models,
        serving_status=dispatcher.coordination.serving_requests,
        requires_prepared_templates=requires_prepared_templates,
        pin_task_files=pin_task_files,
        require_pinned_inputs=require_pinned_inputs,
    )
    return ArtifactEvaluations(
        admission, dispatcher.settings, new_artifacts, reads=dispatcher.evaluation_reads, results=results
    )


class PreloadPriorityListener(StartingScenarioListener):
    """Forward starting model requests to control's preload queue and the serving worker."""

    def __init__(self, lifecycle: DispatcherLifecycle | None, serving_worker: ServingWorker | None = None) -> None:
        self.lifecycle = lifecycle
        self.serving_worker = serving_worker

    def scenario_starting(self, scenario: str) -> None:
        if self.lifecycle is not None:
            self.lifecycle.prioritize_preload(scenario)
        if self.serving_worker is not None:
            self.serving_worker.prioritize_scenario(scenario)


def create_app(
    dispatcher: Dispatcher,
    *,
    tokens: str | Iterable[str] | None = None,
    evaluation_tokens: str | Iterable[str] | None = None,
    console_origins: Iterable[str] = (),
    allowed_hosts: Iterable[str] = (),
    bind_host: str | None = None,
    inference_handler: InferenceHandler | None = None,
    inference_retry_policy: InferenceRetryPolicy | None = None,
    close_dispatcher: bool = False,
    record_retention: RecordRetention | None = None,
    open_local_cycles_at: str | None = None,
    routing: RoutingAdapter | None = None,
    lifecycle: LifecycleSettings | None = None,
    preview: PreviewSettings | None = None,
    evaluations: ArtifactEvaluations | None = None,
    artifact_imports: ArtifactImports | None = None,
    harness_inference_url: str | None = None,
    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES,
    upstream_api_key: str | None = None,
    inference_timeout_s: float = 300.0,
    inference_connection_limit: int | None = None,
    record_token_ids: bool = True,
    named_models: NamedModels | None = None,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """Build the HTTP app around an existing dispatcher; close it only when requested.

    ``open_local_cycles_at``: the address this app answers at; once it accepts
    a connection, the dispatcher's held local cycles open (see
    ``assemble_dispatcher(hold_local_cycles=True).start()``). ``evaluation_tokens`` open the
    evaluation routes only (see ``create_authentication_middleware``). ``authorizer`` replaces the default
    bearer-token authorizer when given.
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
    read routes share the reader that settlement uses.
    ``artifact_imports`` reads and holds artifact imports; None reads the
    built-in sources into the system's temporary directory.
    ``harness_inference_url`` is ``harness.inference_url``: where a client's harness layer sends its model calls.
    ``max_task_archive_bytes`` is ``data.max_task_archive_bytes``: the most bytes of the body of a task archive, when
    the app serves the data routes.
    ``record_retention`` runs ``DispatcherLifecycle.prune_record_archives`` with it when the app starts and every
    ``RECORD_RETENTION_SECONDS`` after that (``maintain_records``); None runs no record retention.

    Without routing, the app serves control's routes and the routes of each other service that ``dispatcher`` runs
    (``register_routes``). When it runs the inference service, the model routes answer through the replica of
    ``deployment_replica``, with ``upstream_api_key`` and ``inference_timeout_s`` (``inference.upstream_api_key``,
    ``inference.timeout_s``), or through ``inference_handler`` when the caller gives one. The replica, and routed calls
    with routing, share provider connections while the app runs; each pool opens at most
    ``inference_connection_limit`` connections at once (``inference.connection_limit``), or any number when it is None.
    ``record_token_ids`` keeps the token IDs of each call in its record (``inference.record_token_ids``).
    ``named_models`` are the models of ``inference.models``, which the replica answers by name.
    """
    # Read ``tokens`` once: an iterator is empty after one pass, and no tokens would turn authentication off.
    accepted_tokens = normalize_tokens(tokens)
    check_routing_settings(dispatcher, accepted_tokens, routing, lifecycle, preview)
    writes = None if lifecycle is None else PendingWrites()
    selector = None if preview is None else RoutingPreviewClient(preview)
    if dispatcher.lifecycle.publisher is None:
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
    app = service_application(accepted_tokens, evaluation_tokens=evaluation_tokens, authorizer=authorizer)
    app[REQUEST_HANDLING_KEY] = request_handling
    if close_dispatcher:

        async def stop_taking_work(app: web.Application) -> None:
            # The first shutdown hook, before any later hook waits, such as the finalization of managed requests:
            # the workers take no new work from now on, and a stop deadline starts here.
            dispatcher.workers.begin_stop()

        app.on_shutdown.append(stop_taking_work)
    if routing is not None:
        # Before managed acceptance so unsupported writes still answer 404 JSON while stopping,
        # while model error translation stays inside the managed root lease.
        app.middlewares.insert(1, routed_routes_only)
        app.cleanup_ctx.append(request_handling.routed.connections.while_app_runs)
    if lifecycle is not None and writes is not None:
        serve_managed_lifecycle(app, request_handling, lifecycle, writes)
    configure_browser_access(app, console_origins, allowed_hosts=allowed_hosts, bind_host=bind_host)

    # The routes: control's and those of the other services that the dispatcher runs, or the routed ones only.
    artifact_evaluations = assemble_evaluations(dispatcher) if evaluations is None else evaluations
    if routing is None:
        if dispatcher.services.runs_inference:
            replica = deployment_replica(
                dispatcher.coordination,
                dispatcher.storage,
                dispatcher.live.runtime,
                upstream_api_key=upstream_api_key,
                inference_timeout_s=inference_timeout_s,
                stream_rewrites=adapter_stream_rewrites(harness_adapter(dispatcher.live)),
                inference_handler=inference_handler,
                connection_limit=inference_connection_limit,
                record_token_ids=record_token_ids,
                scenarios=DirectoryScenarios(dispatcher.scenarios),
                named_models=named_models,
                on_starting=(
                    PreloadPriorityListener(
                        dispatcher.lifecycle if dispatcher.services.runs_control else None,
                        dispatcher.serving_worker,
                    )
                    if dispatcher.services.runs_control or dispatcher.serving_worker is not None
                    else None
                ),
            )
        else:
            replica = None
        if artifact_imports is None:
            imports = ArtifactImports(
                ArtifactSources.from_setting(()), Path(tempfile.gettempdir()) / "reef-artifact-imports"
            )
        else:
            imports = artifact_imports
        register_routes(
            app,
            request_handling=request_handling,
            replica=replica,
            evaluations=artifact_evaluations,
            evaluation_reads=artifact_evaluations.reads,
            imports=imports,
            max_task_archive_bytes=max_task_archive_bytes,
        )
    else:
        register_routed_chat(app, request_handling=request_handling)
        register_record_routes(app, request_handling=request_handling)

    # The work that runs while the app runs. The cleanup contexts stop in the reverse order.
    if routing is not None and selector is not None:
        run_routing_selection(app, routing, selector, managed=lifecycle is not None)
    open_while_app_runs(app, artifact_evaluations)
    maintain_data_store(app, dispatcher)
    if record_retention is not None:
        maintain_records(app, dispatcher, record_retention)
    if open_local_cycles_at is not None:
        open_local_cycles_once_listening(app, dispatcher, open_local_cycles_at)
    if close_dispatcher:

        async def stop_local_cycles(app: web.Application) -> None:
            # The listening socket is closed by now: a harness cycle's calls through Reef fail from here on.
            dispatcher.stop_local_cycles()

        app.on_shutdown.append(stop_local_cycles)
        own_dispatcher(app, dispatcher)
    if lifecycle is None:
        # A managed child has its own end of requests (``serve_managed_lifecycle``).
        finish_requests_on_stop(app)
    return app


__all__ = ["create_app", "get_dispatcher", "own_dispatcher"]

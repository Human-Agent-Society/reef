"""``reef serve --service NAME``: one service of a deployment in one process.

Each service reads and writes the shared store of the deployment (``storage.record_backend``): PostgreSQL for
processes on several hosts, SQLite for processes on one host. The services are:

- ``control``: owns the scenarios. It answers the Reef HTTP API, commits new versions, decides which version serves,
  and queues work for the other services.
- ``inference``: starts selected artifacts, writes ``served_models``, answers model requests, and appends their records
  (``reef.inference.api.service``).
- ``training``: runs the jobs of the jobs queue on the training component.
- ``evaluation``: runs the evaluation rollouts of the evaluations queue; it asks inference to serve each candidate.
- ``data``: the data routes and the reads of each scenario, record copies, imports and exports
  (``reef.data.app.create_data_app``). It needs no control lease.
- ``harness``: the routes that a harness client calls (``reef.control.api.routes.harness``); control commits each
  import (``reef.control.operations.harness_imports``). It needs no control lease.

A service that only takes work from a queue answers ``/healthz`` alone. ``reef serve`` without ``--service`` runs
all of them in one process, on the same interfaces. ``reef.deploy.server.service_contracts`` describes each service and each work
queue between them.
"""

from __future__ import annotations

import asyncio
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from aiohttp import web

from reef.artifact.backend import ArtifactBackend
from reef.config.settings import ServiceSettings
from reef.control.api.app import create_harness_app, own_dispatcher
from reef.control.scenario.live_objects import ServedEndpoint, close_runtimes, deployment_checks, harness_adapter
from reef.control.workers.serving import ServingWorker
from reef.core.closing import CloseErrors, close_after_failure
from reef.core.http.auth import RequestAuthorizer, evaluation_token_for
from reef.core.http.cors import configure_browser_access
from reef.core.http.drain import finish_requests_on_stop
from reef.core.http.web import service_application
from reef.data.app import create_data_app
from reef.data.transport import configure_queue_transport, data_queue_settings
from reef.deploy.server.startup import build_app as build_combined_app
from reef.deploy.server.startup import (
    build_artifact_backend,
    build_data_store,
    build_dispatcher,
    build_task_files,
    default_served_url,
    open_scenario_storage,
    open_service_coordination,
)
from reef.deploy.server.startup_objects import (
    composes_components,
    deployment_adapter,
    deployment_objects,
    harness_components,
)
from reef.execution.workers import SERVICE_NAMES, ServiceSet, ServiceWorkers
from reef.harness.adapters import adapter_stream_rewrites
from reef.inference.api.app import add_inference_routes, deployment_replica
from reef.inference.api.routed import ReplicaRecords, add_replica_routing
from reef.inference.api.row_selection import StartingScenarioListener
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.startup_status import KnownScenarios, RegisteredScenarios
from reef.inference.contracts import InferenceHandler
from reef.inference.named_models import NamedModels
from reef.observability.factory import build_record_observer
from reef.routing.lifecycle import LifecycleSettings
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskFileStore
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker


class ServiceApp(ABC):
    """How ``reef serve --service NAME`` builds the app of one service.

    Values: ``build(settings, environ)`` returns the app of the service, which owns what it opens and closes it at
    cleanup. Purpose: ``SERVICE_APPS`` holds one per service; ``build_service_app`` calls it.
    """

    @abstractmethod
    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application: ...


class ControlApp(ServiceApp):
    """Control: the Reef HTTP API except the model routes and the data routes."""

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        return build_combined_app(settings, environ=environ, components=frozenset({"control"}), authorizer=authorizer)


class LazyRegisteredScenarios(KnownScenarios):
    """Registered scenarios backed by an ``ArtifactBackend`` initialized on the first lookup.

    Values: ``settings`` configures the deployment's artifact backend. ``lock`` guards lazy initialization of
    ``backend``, which starts as None and holds the opened ``ArtifactBackend`` after the first ``has`` call.

    Purpose: standalone ``InferenceApp`` replicas that do not run a ``ServingWorker`` pass it to
    ``deployment_replica`` so HTTP startup does not require initializing the artifact backend up front.
    """

    def __init__(self, settings: ServiceSettings) -> None:
        self.settings = settings
        self.lock = threading.Lock()
        self.backend: ArtifactBackend | None = None

    def has(self, scenario: str) -> bool:
        with self.lock:
            if self.backend is None:
                self.backend = build_artifact_backend(self.settings)
            backend = self.backend
        return backend.has_registration(scenario, fresh=True)


class ServingPriorityListener(StartingScenarioListener):
    """Forward starting model requests to the standalone inference process's serving worker."""

    def __init__(self, worker: ServingWorker) -> None:
        self.worker = worker

    def scenario_starting(self, scenario: str) -> None:
        self.worker.prioritize_scenario(scenario)


class InferenceApp(ServiceApp):
    """The inference service owns runtime startup and serves requests from published routes.

    It runs no training job, so it builds no training component: it reads the backend's facts
    (``deployment_objects``)."""

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        live = deployment_objects(settings, environ, runs_training=False)
        runtime = live.runtime
        resources = ExitStack()
        resources.callback(close_runtimes, live.job_components(), live.runtime_lifecycle)
        try:
            coordination = open_service_coordination(settings)
            resources.callback(coordination.close)
            configure_queue_transport(coordination, environ, components=frozenset({"inference"}))
            scenarios: KnownScenarios
            if runtime is not None and runtime.serves_requests:
                backends = build_artifact_backend(settings)
                scenarios = RegisteredScenarios(backends)
            else:
                backends = None
                scenarios = LazyRegisteredScenarios(settings)
            # Records that this service appends are record items (RFC #1219), traced as the records that control
            # appends are.
            record_observer = build_record_observer(settings.tracing_config, environ=environ)
            storage, data_store = open_scenario_storage(
                settings, () if record_observer is None else (record_observer,)
            )
            # Data shares the task file store with scenario storage and must close first. The storage closes the
            # record observer with itself.
            resources.callback(storage.close)
            resources.callback(data_store.close)
            app = service_application(
                settings.tokens,
                evaluation_tokens=evaluation_token_for(settings.tokens),
                authorizer=authorizer,
            )
            configure_browser_access(
                app, settings.console_origins, allowed_hosts=settings.allowed_hosts, bind_host=settings.host
            )
            worker = (
                ServingWorker(
                    live,
                    backends,
                    coordination,
                    worker_id=instance_id("inference-startup"),
                    local_artifact_dir=Path(settings.artifact_cache_dir) / "staged",
                )
                if runtime is not None and runtime.serves_requests and backends is not None
                else None
            )
            add_inference_routes(
                app,
                deployment_replica(
                    coordination,
                    storage,
                    runtime,
                    upstream_api_key=settings.upstream_api_key,
                    inference_timeout_s=settings.inference_timeout_s,
                    stream_rewrites=adapter_stream_rewrites(deployment_adapter(settings)),
                    connection_limit=settings.inference_connection_limit,
                    record_token_ids=settings.inference_record_token_ids,
                    scenarios=scenarios,
                    named_models=NamedModels.from_config(
                        settings.inference_models, environ, is_routed=settings.routing_manifest is not None
                    ),
                    on_starting=None if worker is None else ServingPriorityListener(worker),
                ),
            )
            if settings.routing_manifest is not None:
                if live.training_facts is not None or live.harness_facts is not None:
                    raise ValueError(
                        "routing requires a deployment that trains nothing: no training.backend and no harness section"
                    )
                add_replica_routing(
                    app,
                    settings,
                    ReplicaRecords(ServedModelsCache(coordination.served_models), storage, scenarios),
                    stream_rewrites=adapter_stream_rewrites(harness_adapter(live)),
                    environ=environ,
                )
            if worker is not None:
                worker.start()
                resources.callback(worker.stop)
        except BaseException:
            close_after_failure(resources.close)
            raise

        async def inference_lifetime(app: web.Application) -> AsyncIterator[None]:
            yield
            await asyncio.to_thread(resources.close)

        app.cleanup_ctx.insert(0, inference_lifetime)
        finish_requests_on_stop(app)
        return app


class DataServer(ServiceApp):
    """Open the data dispatcher and give it to the Data Service application."""

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        internal_api = data_queue_settings(environ, public_tokens=settings.tokens)
        dispatcher = build_dispatcher(settings, environ=environ, components=frozenset({"data"}))
        try:
            return create_data_app(
                dispatcher,
                tokens=settings.tokens,
                internal_api=internal_api,
                console_origins=settings.console_origins,
                allowed_hosts=settings.allowed_hosts,
                bind_host=settings.host,
                max_task_archive_bytes=settings.max_task_archive_bytes,
                authorizer=authorizer,
            )
        except BaseException:
            close_after_failure(dispatcher.close)
            raise


class HarnessApp(ServiceApp):
    """The harness service: a dispatcher that loads each scenario on demand, without activating it, and serves the
    routes that a harness client calls."""

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        dispatcher = build_dispatcher(settings, environ=environ, components=frozenset({"harness"}))
        try:
            if harness_adapter(dispatcher.live) is None:
                raise ValueError("the deployment has no harness section, so it has no harness service")
            return create_harness_app(
                dispatcher,
                tokens=settings.tokens,
                console_origins=settings.console_origins,
                allowed_hosts=settings.allowed_hosts,
                bind_host=settings.host,
                inference_url=settings.harness_inference_url,
                authorizer=authorizer,
            )
        except BaseException:
            close_after_failure(dispatcher.close)
            raise


class TrainingApp(ServiceApp):
    """Build the training service from its job components and coordination store.

    Values: this stateless builder returns an app with two workers per job component of the process, one that
    runs the jobs (``TrainingJobWorker``) and one that answers control's checks (``TrainingCheckWorker``), and
    refuses a deployment with no job component. The app owns these workers, their components, the runtime and the
    coordination store.
    Purpose: ``build_service_app("training", ...)`` is the only process of a split deployment that builds a
    training component. It opens no scenario store. It opens the data store, which keeps the data directory of
    each job, and the artifact store, from which it reads the snapshot that a job starts from
    (``reef.train.service.worker.resolved_job``).
    """

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        live = deployment_objects(settings, environ, runs_training=True)
        if composes_components(settings):
            live = replace(
                live,
                # A harness job calls the evaluation routes of inference, which every process opens with this token.
                served_endpoint=ServedEndpoint(
                    url=settings.served_url or default_served_url(settings.host, settings.port),
                    token=evaluation_token_for(settings.tokens),
                ),
            )
        try:
            # The harness training component reads the served endpoint, so it is built after ``live`` has it.
            live = harness_components(live, settings, environ, runs_training=True)
        except BaseException:
            close_runtimes(live.job_components(), live.runtime_lifecycle).log()
            raise
        components = live.job_components()
        coordination: Coordination | None = None
        task_files: TaskFileStore | None = None
        data_store: DataStore | None = None
        workers: list[TrainingJobWorker] = []
        check_workers: list[TrainingCheckWorker] = []

        def close_training() -> None:
            errors = CloseErrors()
            for check_worker in check_workers:
                errors.attempt(check_worker.stop)
            failed_workers = [worker for worker in reversed(workers) if not errors.attempt(worker.stop)]
            # A failed stop can precede component.close, for example when its thread never started.
            unclosed_components = [*components[len(workers) :], *(worker.component for worker in failed_workers)]
            errors.extend(close_runtimes(unclosed_components, live.runtime_lifecycle))
            # The data store does not own the task file store, so the task files close after it.
            for store in (coordination, data_store, task_files):
                if store is not None:
                    errors.attempt(store.close)
            errors.raise_first()

        try:
            if not components:
                raise ValueError(
                    "the deployment has no training.backend and no harness section, so it has no training service"
                )
            coordination = open_service_coordination(settings)
            configure_queue_transport(coordination, environ, components=frozenset({"training"}))
            task_files = build_task_files(settings)
            data_store = build_data_store(settings, task_files)
            # A job names the snapshot that it starts from, which the workers read from the artifact store.
            backends = build_artifact_backend(settings)
            local_artifact_dir = Path(settings.artifact_cache_dir) / "staged"
            workers.extend(
                TrainingJobWorker(
                    component,
                    coordination.work_queue,
                    data_store,
                    backends,
                    checks=deployment_checks(live),
                    worker_id=instance_id(f"training-{component.facts.name}"),
                    local_artifact_dir=local_artifact_dir,
                    slots=settings.training_max_jobs,
                )
                for component in components
            )
            check_workers.extend(
                TrainingCheckWorker(
                    component,
                    coordination.work_queue,
                    data_store,
                    backends,
                    worker_id=instance_id(f"training-check-{component.facts.name}"),
                    local_artifact_dir=local_artifact_dir,
                )
                for component in components
            )
            # The job worker starts the component's jobs first (``TrainingComponent.start_jobs``).
            for worker in (*workers, *check_workers):
                worker.start()
            app = service_application(
                settings.tokens, health_check=ServiceWorkers([*workers, *check_workers]).health, authorizer=authorizer
            )
            configure_browser_access(
                app, settings.console_origins, allowed_hosts=settings.allowed_hosts, bind_host=settings.host
            )
        except BaseException:
            close_after_failure(close_training)
            raise

        async def training_lifetime(app: web.Application) -> AsyncIterator[None]:
            yield
            await asyncio.to_thread(close_training)

        app.cleanup_ctx.insert(0, training_lifetime)
        return app


class QueueServiceApp(ServiceApp):
    """A service that only takes work from a queue (evaluation): a dispatcher that runs only the
    service's own workers on the shared store, and answers ``/healthz`` alone. The evaluation service loads each
    rollout's scenario on demand, resolves the candidate artifact and asks inference to serve it.

    Values: ``name`` is the service.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def build(
        self,
        settings: ServiceSettings,
        environ: Mapping[str, str],
        *,
        authorizer: RequestAuthorizer | None = None,
    ) -> web.Application:
        workers_ref: list[ServiceWorkers] = []

        def health_check() -> dict[str, object]:
            if not workers_ref:
                return {"ok": True, "workers": []}
            return workers_ref[0].health()

        app = service_application(settings.tokens, health_check=health_check, authorizer=authorizer)
        configure_browser_access(
            app, settings.console_origins, allowed_hosts=settings.allowed_hosts, bind_host=settings.host
        )
        dispatcher = build_dispatcher(settings, environ=environ, components=frozenset({self.name}))
        workers_ref.append(dispatcher.workers)

        async def stop_taking_work(app: web.Application) -> None:
            # Shutdown hooks run right after the signal and before the HTTP drain, so a stop deadline starts here.
            dispatcher.workers.begin_stop()

        app.on_shutdown.append(stop_taking_work)
        own_dispatcher(app, dispatcher)
        return app


#: The app builder of each service.
SERVICE_APPS: dict[str, ServiceApp] = {
    "control": ControlApp(),
    "inference": InferenceApp(),
    "training": TrainingApp(),
    "evaluation": QueueServiceApp("evaluation"),
    "data": DataServer(),
    "harness": HarnessApp(),
}


def build_service_app(
    service: str,
    settings: ServiceSettings,
    *,
    environ: Mapping[str, str] | None = None,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """The app of the service ``service`` (one of ``SERVICE_NAMES``), which owns what it opens.

    Every service of a deployment reads the same settings. With ``external`` routing only ``inference`` routes; the
    other services ignore the manifest. ``authorizer`` replaces the default bearer-token authorizer when given.

    Raise ``ValueError`` for an unknown service or a managed routing manifest, which requires the orchestrator.
    """
    builder = SERVICE_APPS.get(service)
    if builder is None:
        raise ValueError(f"unknown service {service!r}; the services are {SERVICE_NAMES}")
    if settings.routing_manifest is not None and settings.routing_deployment.lifecycle == "managed":
        raise ValueError("managed routing requires reef serve without --service")
    if service != "inference":
        settings = replace(settings, routing_manifest=None)
    return builder.build(settings, os.environ if environ is None else environ, authorizer=authorizer)


def build_app(
    settings: ServiceSettings,
    *,
    service: str | None = None,
    environ: Mapping[str, str] | None = None,
    inference_handler: InferenceHandler | None = None,
    lifecycle: LifecycleSettings | None = None,
    components: frozenset[str] | None = None,
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """Build the combined Reef app or the app for one named service.

    Pass the same service name as in ``reef serve --service``. Only a combined app
    accepts a component selection, a borrowed inference handler or managed routing.
    ``authorizer`` replaces the default bearer-token authorizer when given.
    Add routes and middleware before startup. The app closes the resources it
    opens when its runner cleans up, including after a failed startup.
    """
    if service is not None:
        if components is not None or inference_handler is not None or lifecycle is not None:
            raise ValueError("components, inference_handler and lifecycle require the combined app")
        return build_service_app(service, settings, environ=environ, authorizer=authorizer)
    return build_combined_app(
        settings,
        environ=environ,
        inference_handler=inference_handler,
        lifecycle=lifecycle,
        components=ServiceSet.every().names if components is None else components,
        authorizer=authorizer,
    )


__all__ = ["SERVICE_APPS", "ServiceApp", "build_app", "build_service_app"]

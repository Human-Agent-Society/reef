"""Assemble the Reef server's app from settings: the stores, the dispatcher, the app.

This is the service's composition logic — a :class:`ServiceSettings` in, a
running aiohttp application out. It knows nothing about the deployment config
format; ``reef.deploy`` translates YAML into these settings and
orchestrates processes around the result. ``reef.deploy.server.startup_objects`` builds the live objects.
``build_dispatcher`` lists the order in which a process builds its parts.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import os
import signal
import stat
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from aiohttp import web

from reef.artifact.backend import ArtifactBackend, RepositoryBackendContext
from reef.artifact.sources import ArtifactSources
from reef.config.settings import ServiceSettings, setting_name
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.data_access import TemporaryDirectories
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activation.automatic import NewArtifacts
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.data_transfer import ArchiveWriters
from reef.control.operations.harness_imports import HarnessSyncWorker
from reef.control.recipe.rounds.worker import RoundTrialWorker
from reef.control.recipe.sources import RecipeSources, recipe_sources
from reef.control.scenario.admission import ScenarioAdmission, ScenarioLimits
from reef.control.scenario.live_objects import LiveObjects, ServedEndpoint, close_runtimes, harness_adapter
from reef.core.cancellation import cancel_and_wait
from reef.core.closing import CloseErrors, close_after_failure
from reef.core.http.auth import RequestAuthorizer, evaluation_token_for
from reef.data.client import RemoteWorkQueue
from reef.data.record_client import RemoteRecords
from reef.data.transport import configure_queue_transport
from reef.data.worker import ArtifactCopy, DataExport, DataImport, DataJob, DataWorker
from reef.deploy.server.startup_objects import composes_components, deployment_objects, harness_components
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.template_worker import TaskTemplateWorker
from reef.evaluation.service.trials import TrialObserver
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.sandbox.config import round_executor
from reef.execution.sandbox.round_machine import HostTrials, MachineTrials, RoundTrials
from reef.execution.workers import SERVICE_NAMES, ServiceSet
from reef.inference.api.routed_inference import InferenceRetryPolicy
from reef.inference.contracts import InferenceHandler
from reef.inference.named_models import NamedModels
from reef.observability.factory import build_experiment_tracker, build_record_observer
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle import LifecycleSettings
from reef.routing.preview import PreviewSettings
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.segments import LocalDirectoryStore, LocalSegmentStore, SegmentStore
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.observer import CommitObserver, close_observers
from reef.storage.scenario.records import RecordRetention
from reef.storage.scenario.store import ScenarioStorage, StoredRecipeError
from reef.storage.scenario.task_import import TaskImport
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage, postgres_recipe_keys
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage, sqlite_recipe_keys
from reef.storage.staging import staging_directory, sweep_staging

#: The factory that ``storage.artifact_backend: git_lfs`` selects, over ``storage.artifact_repository``.
GIT_LFS_ARTIFACT_BACKEND = "reef.artifact.git_lfs:GitLFSArtifactBackend"
#: The template items that one evaluation process builds at a time (``TaskTemplateWorker``).
TEMPLATE_BUILD_SLOTS = 16

RoundWorker = TypeVar("RoundWorker", bound=RoundTrialWorker)


@dataclass(frozen=True)
class StagedDirectories(TemporaryDirectories):
    """Directories below ``root``, which only its owner can open. The next one removes those of a killed process. The first one makes ``root``, so a service that moves no data needs no access to it."""

    root: Path

    def directory(self) -> AbstractContextManager[Path]:
        self.root.mkdir(parents=True, exist_ok=True)
        # The files are private, and the directories below have the usual modes.
        self.root.chmod(stat.S_IRWXU)
        return staging_directory(self.root)


def require_non_empty(value: str | None, setting: str) -> str:
    """``value`` without surrounding white space; raise ``ValueError`` naming ``setting`` when nothing is left."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{setting} is required")
    return value.strip()


def default_served_url(host: str, port: int) -> str:
    """Where this service reaches itself: loopback for a wildcard bind, an IPv6 literal in brackets.

    A ``::`` bind is IPv6 only (asyncio sets IPV6_V6ONLY on it), so its loopback is ``::1``.
    """
    bound = host.strip()
    if bound in ("", "0.0.0.0"):
        return f"http://127.0.0.1:{port}"
    if bound == "::":
        return f"http://[::1]:{port}"
    try:
        literal = ipaddress.ip_address(bound)
    except ValueError:
        return f"http://{bound}:{port}"
    return f"http://[{bound}]:{port}" if literal.version == 6 else f"http://{bound}:{port}"


def build_segment_store(settings: ServiceSettings) -> SegmentStore | None:
    """The segment store that ``storage.segment_backend`` names, in ``<agent_record_dir>/segments``, or None."""
    directory = Path(settings.agent_record_dir) / "segments"
    if settings.segment_backend is None:
        return None
    if settings.segment_backend == "local":
        return LocalSegmentStore(directory)
    reference = SegmentStore.reference(settings.segment_backend, setting=setting_name("segment_backend"))
    return SegmentStore.referenced_class(reference).from_config(reference.config, directory=directory)


def refuse_stored_recipes(settings: ServiceSettings) -> None:
    """Raise ``StoredRecipeError`` with the name of each registered scenario that stores a recipe. It writes to no
    database.

    Every service opens the coordination store or the data store first (``open_service_coordination``,
    ``build_data_store``), and an open upgrades the tables. So both call this before they open anything: a refused
    start leaves the data, coordination and scenario tables as the earlier Reef wrote them. A deleted scenario whose
    storage is not archived yet has no registration, and does not count: control's sweep archives it.
    """
    if settings.record_backend == "postgres":
        url = require_non_empty(settings.record_database_url, setting_name("record_database_url"))
        keys = postgres_recipe_keys(url, settings.record_database_schema)
    else:
        keys = sqlite_recipe_keys(Path(settings.agent_record_dir))
    # Only a stored recipe needs the artifact store, which a service can otherwise start without.
    if not keys:
        return
    names = [
        name
        for name in build_artifact_backend(settings).list_registrations()
        if hashlib.sha256(name.encode("utf-8")).hexdigest() in keys
    ]
    if names:
        raise StoredRecipeError(sorted(names))


def build_data_store(settings: ServiceSettings, task_files: TaskFileStore, *, migrate: bool = False) -> DataStore:
    """The data store that ``storage.data_store`` names, sharing ``task_files`` without owning it, and owning the
    segment store of ``storage.segment_backend``.

    Unset follows ``storage.record_backend``. ``postgres`` uses ``storage.data_database_url``, or
    ``storage.record_database_url`` when that is unset, with ``storage.data_database_schema``. ``sqlite`` keeps the
    items in ``<agent_record_dir>/data``. ``StoredRecipeError`` as ``refuse_stored_recipes`` raises it. ``migrate``
    converts the calls of an earlier Reef first (``TokenIdMigration``), and without it they are a ``ReefError``.
    """
    refuse_stored_recipes(settings)
    directory = Path(settings.agent_record_dir)
    choice = settings.data_store
    if choice is None:
        choice = "postgres" if settings.record_backend == "postgres" else "sqlite"
    segments = build_segment_store(settings)
    # Without a segment store, the job data directories stay in a directory that the services share.
    job_directories = (
        segments.directories
        if segments is not None
        else LocalDirectoryStore(directory / "job-directories" / "directories")
    )
    ttl_seconds = settings.job_directory_ttl_s
    writers = settings.job_data_writers
    try:
        if choice == "postgres":
            return PostgresDataStore(
                require_non_empty(
                    settings.data_database_url or settings.record_database_url, setting_name("data_database_url")
                ),
                task_files,
                schema=settings.data_database_schema,
                segments=segments,
                job_directories=job_directories,
                job_directory_ttl_seconds=ttl_seconds,
                job_data_writers=writers,
                migrate=migrate,
            )
        return SQLiteDataStore(
            directory / "data", task_files, segments, job_directories, ttl_seconds, writers, migrate=migrate
        )
    except BaseException:
        # The data store owns the segment store after it exists. Until then, this code closes it.
        if segments is not None:
            segments.close()
        raise


def open_service_coordination(settings: ServiceSettings) -> Coordination:
    """The deployment's coordination store: on ``storage.coordination_backend``, which defaults to the built-in
    record backend, with the record database and schema of ``settings``. ``StoredRecipeError`` as
    ``refuse_stored_recipes`` raises it."""
    refuse_stored_recipes(settings)
    return open_coordination(
        settings.coordination_backend or settings.record_backend,
        agent_record_dir=settings.agent_record_dir,
        record_database_url=settings.record_database_url,
        record_database_schema=settings.record_database_schema,
        default_attempts=settings.work_max_attempts,
    )


def build_task_files(settings: ServiceSettings) -> TaskFileStore:
    """The task file store that ``storage.task_file_backend`` names, in ``storage.task_file_dir``."""
    task_file_directory = Path(settings.task_file_dir)
    if settings.task_file_backend == "local":
        return LocalTaskFileStore(task_file_directory)
    reference = TaskFileStore.reference(settings.task_file_backend, setting=setting_name("task_file_backend"))
    return TaskFileStore.referenced_class(reference).from_config(reference.config, directory=task_file_directory)


def open_scenario_storage(
    settings: ServiceSettings,
    observers: tuple[CommitObserver, ...] = (),
    task_import: TaskImport | None = None,
) -> tuple[ScenarioStorage, DataStore]:
    """The deployment's scenario storage (``storage.record_backend``), which owns the task file store, and the data
    store (``build_data_store``), which keeps the scenarios' records. The storage gives ``observers`` its commits and
    its first-time record inserts, and closes them with itself; it prepares each scenario that control loads with
    ``task_import``. When the storage cannot open, this function closes ``observers``. The caller closes the data
    store before the storage, because the data store shares the task file store."""
    record_directory = Path(settings.agent_record_dir)
    task_files: TaskFileStore | None = None
    data: DataStore | None = None
    try:
        task_files = build_task_files(settings)
        data = build_data_store(settings, task_files)
        if settings.record_backend == "postgres":
            storage: ScenarioStorage = PostgresScenarioStorage(
                require_non_empty(settings.record_database_url, setting_name("record_database_url")),
                record_directory,
                schema=settings.record_database_schema,
                task_files=task_files,
                data=data,
                observers=observers,
                task_import=task_import,
            )
        else:
            storage = SQLiteScenarioStorage(
                record_directory, task_files=task_files, data=data, observers=observers, task_import=task_import
            )
    except BaseException:
        # The storage owns the task file store and the observers after it exists. Until then, this code closes them.
        try:
            if data is not None:
                data.close()
            if task_files is not None:
                task_files.close()
        finally:
            close_observers(observers)
        raise
    return storage, data


def build_artifact_backend(settings: ServiceSettings) -> ArtifactBackend:
    """Build the artifact backend that every service of the deployment uses."""
    artifact_backend = (
        {"module": GIT_LFS_ARTIFACT_BACKEND, "config": {"repository": settings.artifact_repository}}
        if settings.artifact_backend == "git_lfs"
        else settings.artifact_backend
    )
    reference = ArtifactBackend.reference(artifact_backend, setting=setting_name("artifact_backend"))
    factory_class = ArtifactBackend.referenced_class(reference)
    context = RepositoryBackendContext(
        work_dir=Path(settings.artifact_work_dir), cache_dir=Path(settings.artifact_cache_dir)
    )
    try:
        backend_factory = factory_class.from_config(reference.config, context=context)
    except Exception as error:
        error.add_note(f"while building {setting_name('artifact_backend')} {factory_class.__name__}")
        raise
    return backend_factory


def with_service_connections(
    live: LiveObjects,
    settings: ServiceSettings,
    *,
    evaluation_token: str | None,
    recipe_sources: RecipeSources | None,
) -> LiveObjects:
    """``live`` with the connections of this process to other services, as ``build_dispatcher`` describes them.

    The result holds the served endpoint of a deployment of several components (``composes_components``): this
    service's ``served_url``, else ``default_served_url``, with ``evaluation_token``. It holds
    ``recipe_sources``, the setting ``recipe_api_url``, and whether the rounds take secrets.
    """
    if composes_components(settings):
        # A composite's evaluation calls come back to this Reef, so they sample the snapshot it serves.
        served_url = settings.served_url or default_served_url(settings.host, settings.port)
        live = replace(live, served_endpoint=ServedEndpoint(url=served_url, token=evaluation_token))
    return replace(
        live,
        recipe_sources=recipe_sources,
        recipe_api_url=settings.recipe_api_url,
        rounds_isolated=settings.recipe_round_sandbox is not None,
    )


def round_trials(settings: ServiceSettings, environ: Mapping[str, str], work_directory: Path) -> RoundTrials:
    """How the evaluation service runs the Harbor trial of each round, whose files are below ``work_directory``.

    With ``sandbox.recipe-rounds``, each round gets a cloud sandbox of its own. No sandbox starts here: a provider
    that does not answer fails the rounds, not the evaluations of this service. Without the setting, Harbor runs on
    this host in ``sandbox.tasks.provider``.
    """
    if settings.recipe_round_sandbox is None:
        return HostTrials(settings.recipe_harbor, settings.task_sandbox_provider, environ)
    executor = round_executor(settings.recipe_round_sandbox, environ, owner_anchor=work_directory)
    return MachineTrials(executor, work_directory)


def build_round_worker(
    worker_class: type[RoundWorker],
    queue: WorkQueue,
    dispatcher: Dispatcher,
    settings: ServiceSettings,
    environ: Mapping[str, str],
) -> RoundWorker:
    """Build the worker that runs the rounds of the recipe runs, as an evaluation service needs it.

    ``worker_class`` is ``RoundTrialWorker`` or a subclass of it with the same constructor. The worker takes its items
    from ``queue``: the work queue of ``dispatcher``, or a deployment's wrapper around it. The recipe sources, the
    address of the recipe API and the serving requests come from ``dispatcher``, and the trials from ``settings``
    (``round_trials``, whose errors this raises). ``environ`` holds the recipes' secrets. The caller adds the worker
    to ``dispatcher.workers``. An evaluation service without this worker leaves each round in the queue.
    """
    directory = Path(settings.artifact_work_dir) / "recipe-rounds"
    return worker_class(
        queue,
        sources=dispatcher.live.recipe_sources,
        tokens=settings.tokens,
        recipe_api_url=dispatcher.live.recipe_api_url,
        served_url=settings.served_url,
        serving=dispatcher.coordination.serving_requests,
        trials=round_trials(settings, environ, directory),
        work_directory=directory,
        worker_id=instance_id("recipe-rounds"),
    )


def data_jobs(dispatcher: Dispatcher, sources: ArtifactSources, writers: ArchiveWriters) -> tuple[DataJob, ...]:
    """Bind the deployment's store, scenario access and archive handlers before workers start."""
    return (
        ArtifactCopy(dispatcher.lifecycle.access, dispatcher.data, harness_adapter(dispatcher.live)),
        DataImport(dispatcher.data, sources),
        DataExport(dispatcher.data, writers),
    )


def build_dispatcher(
    settings: ServiceSettings,
    *,
    environ: Mapping[str, str] | None = None,
    hold_local_cycles: bool = False,
    evaluation_token: str | None = None,
    new_artifacts: NewArtifacts | None = None,
    components: frozenset[str] = frozenset(SERVICE_NAMES),
) -> Dispatcher:
    """Build the dispatcher of a service, and start it.

    ``new_artifacts`` observes the scenario storage's commits, so the service
    evaluates each new artifact with its scenario's settings.

    The evaluation calls of a deployment of several components (``composes_components``) come back to this
    service, so a candidate of one component is evaluated against the snapshot the others serve;
    ``evaluation_token`` is the token they present, one the app accepts on the evaluation routes alone, since
    those calls run candidate code, and ``hold_local_cycles`` holds its local cycles until the service answers. A
    deployment of one component calls its runtime's endpoint directly, and neither applies to it.

    ``components`` names the services that this process runs (``SERVICE_NAMES``); the default is all of them,
    the one-process layout.

    The steps run in this order:

    1. Refuse stored recipes (``refuse_stored_recipes``), open the coordination store, and build the deployment's runtime and training objects
       (``deployment_objects``).
    2. Add the connections to other services (``with_service_connections``) and the harness objects
       (``harness_components``).
    3. Open the scenario storage and the data store (``open_scenario_storage``), with the storage's observers and
       the task import.
    4. Build the artifact backend and the experiment tracker.
    5. Build the ``Dispatcher``, unstarted. A control process waits here for the control lease, as a standby.
    6. Add the server's own workers (``add_server_workers``), and start the dispatcher.

    When a step fails, everything that the earlier steps opened is closed, and the error is raised.
    """
    env = os.environ if environ is None else environ
    # The uploaded recipe directories that a run names, resolved before anything opens, so a bad setting leaves
    # nothing to close.
    sources = recipe_sources(settings.recipe_sources, setting_name("recipe_sources"))
    services = ServiceSet.of(components)
    coordination = open_service_coordination(settings)
    try:
        configure_queue_transport(coordination, env, components=components)
        # Only a process that runs the training service builds a training component.
        live = deployment_objects(settings, env, runs_training=services.runs_training)
    except BaseException:
        close_after_failure(coordination.close)
        raise
    experiment_tracker = None
    scenario_storage: ScenarioStorage | None = None
    data_store: DataStore | None = None
    dispatcher: Dispatcher | None = None
    try:
        live = with_service_connections(
            live,
            settings,
            evaluation_token=evaluation_token,
            recipe_sources=sources,
        )
        # The harness training component reads the served endpoint, so it is built after ``live`` has it.
        live = harness_components(live, settings, env, runs_training=services.runs_training)
        task_import = (
            TaskImport(Path(settings.task_import_manifest), Path(settings.task_import_tasks_root))
            if settings.task_import_manifest is not None and settings.task_import_tasks_root is not None
            else None
        )
        # Record tracing observes storage events; the storage closes the observer with itself.
        record_observer = build_record_observer(settings.tracing_config, environ=env)
        observers = tuple(observer for observer in (record_observer, new_artifacts) if observer is not None)
        scenario_storage, data_store = open_scenario_storage(settings, observers, task_import)
        live = replace(live, data_store=data_store)
        backend_factory = build_artifact_backend(settings)
        if not isinstance(settings.training_settings, Mapping):
            raise ValueError("training must be an object")
        experiment_tracker = build_experiment_tracker(
            settings.wandb_config,
            model=settings.model_path,
            training_config=settings.training_settings,
        )
        record_access = (
            RemoteRecords(coordination.work_queue.http)
            if services.runs_control and isinstance(coordination.work_queue, RemoteWorkQueue)
            else None
        )
        scenario_admission = (
            ScenarioLimits(max_loaded_scenarios=settings.max_loaded_scenarios, max_scenarios=settings.max_scenarios)
            if settings.scenario_admission is None
            else ScenarioAdmission.from_setting(
                settings.scenario_admission, setting=setting_name("scenario_admission")
            )
        )
        temporary = StagedDirectories(Path(settings.artifact_work_dir) / "data")
        # What a killed process left would otherwise stay until the next upload, download, import or export.
        sweep_staging(temporary.root)
        dispatcher = assemble_dispatcher(
            backend_factory,
            live=live,
            local_artifact_dir=Path(settings.artifact_cache_dir) / "staged",
            temporary=temporary,
            scenario_storage=scenario_storage,
            record_access=record_access,
            allow_implicit_creation=settings.allow_implicit_scenario_creation,
            experiment_tracker=experiment_tracker,
            hold_local_cycles=hold_local_cycles and composes_components(settings),
            scenario_idle_unload_seconds=settings.scenario_idle_unload_s,
            scenario_admission=scenario_admission,
            coordination=coordination,
            wait_for_control=True,
            components=components,
            work_retention_seconds=settings.work_retention_s,
            training_max_jobs=settings.training_max_jobs,
        )
        add_server_workers(dispatcher, settings, live, env)
        return dispatcher.start()
    except BaseException:
        if dispatcher is not None:
            # The dispatcher owns these resources now; its workers must stop before their stores close.
            close_after_failure(dispatcher.close)
        else:
            # The data store first: the scenario storage closes the task file store that it shares.
            errors = CloseErrors()
            if data_store is not None:
                errors.attempt(data_store.close)
            if scenario_storage is not None:
                errors.attempt(scenario_storage.close)
            errors.extend(close_runtimes(live.job_components(), live.runtime_lifecycle))
            if experiment_tracker is not None:
                errors.attempt(experiment_tracker.close)
            errors.attempt(coordination.close)
            errors.log()
        raise


def add_server_workers(
    dispatcher: Dispatcher, settings: ServiceSettings, live: LiveObjects, environ: Mapping[str, str]
) -> None:
    """Add to ``dispatcher.workers`` the workers that the server builds itself, for the services that it runs.

    ``live`` is the live objects that the dispatcher was built with, and ``environ`` the environment that it read: the
    round worker reads the recipes' secrets from it. The workers are these:

    - With ``evaluation``: an ``EvaluationRolloutWorker``, which serves each rollout's candidate itself from the
      scenario's repository, a ``TaskTemplateWorker`` with ``TEMPLATE_BUILD_SLOTS`` slots of its own, and a
      ``RoundTrialWorker``, which runs the rounds of the recipe runs (``build_round_worker``).
    - With ``control`` but not ``harness``, in a deployment that evolves a harness: a ``HarnessSyncWorker``, which
      commits the imports that the harness service sends.
    - With ``data`` and a data store: a ``DataWorker``.

    Raise what ``from_setting`` raises for a bad ``evaluation.trial_observer`` or
    ``evaluation.task_template_builder``, and what ``round_trials`` raises.
    """
    if dispatcher.services.runs_evaluation:
        dispatcher.workers.add(
            EvaluationRolloutWorker(
                dispatcher.coordination.work_queue,
                LocalCandidateEndpoints(
                    dispatcher.lifecycle.candidates,
                    sources=ArtifactSources.from_setting(settings.artifact_sources),
                    require_pinned_inputs=settings.evaluation_require_pinned_inputs,
                ),
                worker_id=instance_id("evaluation"),
                trial_observer=(
                    None
                    if settings.evaluation_trial_observer is None
                    else TrialObserver.from_setting(
                        settings.evaluation_trial_observer, setting=setting_name("evaluation_trial_observer")
                    )
                ),
                agent_host=settings.evaluation_agent_host,
                slots=settings.evaluation_max_sandboxes,
                on_stop=settings.evaluation_on_stop,
                finish_timeout_s=settings.evaluation_finish_timeout_s,
                work_directory=Path(settings.artifact_work_dir) / "evaluation-trials",
            )
        )
        # Template preparation has its own slots so waiting for a builder leaves rollout workers available.
        dispatcher.workers.add(
            TaskTemplateWorker(
                dispatcher.coordination.work_queue,
                LocalCandidateEndpoints(
                    dispatcher.lifecycle.candidates, require_pinned_inputs=settings.evaluation_require_pinned_inputs
                ),
                (
                    DockerfileTemplateBuilder()
                    if settings.evaluation_task_template_builder is None
                    else TaskTemplateBuilder.from_setting(
                        settings.evaluation_task_template_builder,
                        setting=setting_name("evaluation_task_template_builder"),
                    )
                ),
                worker_id=instance_id("evaluation-templates"),
                slots=TEMPLATE_BUILD_SLOTS,
            )
        )
        dispatcher.workers.add(
            build_round_worker(RoundTrialWorker, dispatcher.coordination.work_queue, dispatcher, settings, environ)
        )
    if dispatcher.services.runs_control and not dispatcher.services.runs_harness and harness_adapter(live) is not None:
        # The harness service runs in another process: it sends each import here to commit.
        dispatcher.workers.add(
            HarnessSyncWorker(dispatcher.coordination.work_queue, dispatcher, worker_id=instance_id("harness-sync"))
        )
    if dispatcher.services.runs_data and dispatcher.data.store is not None:
        dispatcher.workers.add(
            DataWorker(
                dispatcher.coordination.work_queue,
                data_jobs(dispatcher, ArtifactSources.from_setting(settings.artifact_sources), ArchiveWriters()),
                worker_id=instance_id("data"),
            )
        )


def build_app(
    settings: ServiceSettings,
    *,
    environ: Mapping[str, str] | None = None,
    inference_handler: InferenceHandler | None = None,
    lifecycle: LifecycleSettings | None = None,
    components: frozenset[str] = frozenset(SERVICE_NAMES),
    authorizer: RequestAuthorizer | None = None,
) -> web.Application:
    """Build the complete Reef server app from settings: dispatcher, retention, retries, tokens and cleanup.

    The app owns the dispatcher it builds and closes it on cleanup.
    ``inference_handler`` replaces the runtime's handler for every
    inference request; the caller owns it and releases it after the app stops.
    An embedding application adds its middleware and routes to the returned
    app before startup and reaches the dispatcher with ``get_dispatcher(app)``.
    The service tokens protect the added routes too, unless ``authorizer``
    replaces the default bearer-token authorizer.

    With ``reef.routing_manifest``, ``lifecycle`` is required: ``reef serve`` starts this service as the
    closed child of a managed routing deployment and hands it the router's selection credential.

    ``components`` names the services that this process runs besides ``control``. With ``evaluation``, this
    process runs the evaluation rollouts; without it, the evaluation service runs in another process. Either way, a
    rollout asks inference to serve its candidate (``serve_artifact`` items of the ``serving`` queue).
    """
    routing = None
    preview = None
    retry_policy = None
    if settings.routing_manifest is not None:
        if lifecycle is None or not lifecycle.selection_token or not lifecycle.control_socket:
            raise ValueError(
                f"{setting_name('routing_manifest')} runs only as a managed routing deployment started by reef serve, which "
                "supplies the Semantic Router selection credential and control socket"
            )
        policy = settings.routing_deployment
        if settings.port == policy.sr_management_port:
            raise ValueError("reef.port must differ from reef.routing-deployment.sr-management-port")
        routing = RoutingAdapter.from_manifest(
            settings.routing_manifest,
            router_config_hash=lifecycle.router_config_hash or None,
            environ=environ,
            timeout_s=settings.inference_timeout_s,
        )
        preview = PreviewSettings(
            f"http://127.0.0.1:{policy.sr_management_port}",
            lifecycle.selection_token,
            policy.selection_timeout_seconds,
            policy.preview_max_concurrency,
        )
        retry_policy = InferenceRetryPolicy(
            initial_s=settings.inference_retry_initial_s,
            max_s=settings.inference_retry_max_s,
            timeout_s=settings.inference_retry_timeout_s,
        )
    named_models = None
    if "inference" in components:
        # The process that serves inference reads the keys, so a missing one stops it here and no other process.
        named_models = NamedModels.from_config(settings.inference_models, os.environ if environ is None else environ)
    record_retention = RecordRetention(max_bytes=settings.agent_record_retention_max_bytes)
    # A composite's model calls come back to this service, which answers only once the app listens: its local
    # cycles wait for that, so a harness job started by the preload never fails its calls into a skip.
    # Evaluation calls run candidate code, so they get a token of their own that opens the evaluation routes alone,
    # never a service token. Every process derives the same one from the service tokens.
    evaluation_token = evaluation_token_for(settings.tokens)
    new_artifacts = NewArtifacts()
    dispatcher = build_dispatcher(
        settings,
        environ=environ,
        hold_local_cycles=True,
        evaluation_token=evaluation_token,
        new_artifacts=new_artifacts,
        components=components,
    )
    try:
        evaluations = assemble_evaluations(
            dispatcher,
            task_sandbox_provider=settings.task_sandbox_provider,
            new_artifacts=new_artifacts,
            sources=ArtifactSources.from_setting(settings.artifact_sources),
            requires_prepared_templates=settings.evaluation_require_prepared_templates,
            pin_task_files=settings.evaluation_pin_task_files,
            require_pinned_inputs=settings.evaluation_require_pinned_inputs,
        )
        # No tokens (e.g. REEF_TOKEN="" in the environment) means no auth,
        # not auth with the empty string.
        app = create_app(
            dispatcher,
            tokens=settings.tokens,
            evaluation_tokens=evaluation_token,
            console_origins=settings.console_origins,
            allowed_hosts=settings.allowed_hosts,
            bind_host=settings.host,
            inference_handler=inference_handler,
            close_dispatcher=True,
            record_retention=record_retention,
            open_local_cycles_at=default_served_url(settings.host, settings.port),
            routing=routing,
            lifecycle=lifecycle,
            preview=preview,
            inference_retry_policy=retry_policy,
            evaluations=evaluations,
            artifact_imports=ArtifactImports(
                ArtifactSources.from_setting(settings.artifact_sources),
                Path(settings.artifact_cache_dir) / "imports",
            ),
            harness_inference_url=settings.harness_inference_url,
            max_task_archive_bytes=settings.max_task_archive_bytes,
            upstream_api_key=settings.upstream_api_key,
            inference_timeout_s=settings.inference_timeout_s,
            inference_connection_limit=settings.inference_connection_limit,
            record_token_ids=settings.inference_record_token_ids,
            named_models=named_models,
            authorizer=authorizer,
        )
        app.cleanup_ctx.append(EndOnLeaseLoss(dispatcher).run)
        return app
    except BaseException:
        close_after_failure(dispatcher.close)
        raise


class EndOnLeaseLoss:
    """Ends the process of a control instance that lost the control lease, with SIGTERM, so that its supervisor
    starts it again as a standby.

    Values: ``dispatcher`` sets ``lease_lost``; ``poll_seconds`` is the time between two looks at it. Purpose: the
    app that ``build_app`` returns runs ``run`` for its life (``cleanup_ctx``); an embedded dispatcher, which no
    process owns, never ends a process.
    """

    def __init__(self, dispatcher: Dispatcher, *, poll_seconds: float = 1.0) -> None:
        self.dispatcher = dispatcher
        self.poll_seconds = poll_seconds

    async def run(self, app: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(self.watch())
        yield
        await cancel_and_wait(task)

    async def watch(self) -> None:
        while not self.dispatcher.lifecycle.lease_lost.is_set():  # noqa: ASYNC110  # threading.Event across threads
            await asyncio.sleep(self.poll_seconds)
        signal.raise_signal(signal.SIGTERM)

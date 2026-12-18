"""Assemble the Reef server's app from settings: dispatcher, registry, app.

This is the service's composition logic — a :class:`ServiceSettings` in, a
running aiohttp application out. It knows nothing about the deployment config
format; ``reef.deploy`` translates YAML into these settings and
orchestrates processes around the result.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import signal
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from aiohttp import web

from reef.artifact.repository import ConfigurableRepositoryBackendFactory, RepositoryBackendContext
from reef.artifact.sources import ArtifactSources
from reef.config.parsing import mounted_recipe_settings
from reef.config.settings import RecipeSettings, ServiceSettings
from reef.config.training import training_deployment_for, training_recipe_config
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations, NewArtifacts
from reef.control.operations.artifact_imports import ArtifactImports
from reef.control.operations.data_transfer import ArchiveWriters
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.harness_imports import HarnessSyncWorker
from reef.control.operations.recipe_calls import RecipeCallRunner
from reef.control.operations.scored_rollouts import ScoredRolloutProcessor
from reef.control.recipe import Recipe, WeightTrainingRecipe
from reef.control.recipe.base import ALGORITHM_SECTION
from reef.control.recipe.config_fields import resolve_config_field_values
from reef.control.recipe.host import recipe_host
from reef.control.recipe.loading import build_recipe, load_recipe, weight_training_selection
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.admission import ScenarioAdmission, ScenarioLimits
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import (
    LiveObjects,
    ServedEndpoint,
    close_runtimes,
    harness_adapter,
    harness_models,
)
from reef.control.trainers.recipe_calls import RecipeCalls
from reef.control.workers.served_models import wait_for_control_lease
from reef.core.errors import ConfigError
from reef.core.http.auth import evaluation_token_for
from reef.data.client import RemoteWorkQueue
from reef.data.record_client import RemoteRecords
from reef.data.transport import configure_queue_transport
from reef.data.worker import DataWorker, data_jobs
from reef.deploy.server.serving import serving_runtime_config
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.task_templates import DockerfileTemplateBuilder, TaskTemplateBuilder
from reef.evaluation.service.trials import TrialObserver
from reef.evaluation.service.worker import EvaluationRolloutWorker, TaskTemplateWorker
from reef.execution.executor.config import ExecutorSettings, role_executor_settings
from reef.execution.workers import SERVICE_NAMES, ServiceSet
from reef.inference.api.routed_inference import InferenceRetryPolicy
from reef.inference.http import InferenceProxyRuntime, resolve_proxy_runtime
from reef.inference.interfaces import InferenceHandler, InferenceRuntime
from reef.inference.registry import RuntimeRegistry
from reef.observability import build_experiment_tracker, build_record_observer
from reef.routing.lifecycle import LifecycleSettings
from reef.routing.manifest import RoutingAdapter
from reef.routing.preview import PreviewSettings
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.data.segments import LocalSegmentStore, SegmentStore
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import LocalTaskFileStore, TaskFileStore
from reef.storage.scenario.data_service import DataServiceCredentials, DataServiceReads, StaticDataServiceCredentials
from reef.storage.scenario.observer import ObservedScenarioStorage
from reef.storage.scenario.records import RecordRetention
from reef.storage.scenario.store import ScenarioStorage
from reef.storage.scenario.task_import import DataScenarioStorage, TaskImport
from reef.storage.sql.coordination.store import open_coordination
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.scenario.postgres import PostgresScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import build_training_component, training_backend_facts
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings
from reef.train.manager import TrainingManager


def _training_recipe_type(name: str) -> type[WeightTrainingRecipe] | None:
    """The explicit class for ``name`` when it is a weight-training recipe."""
    recipe_type = recipe_class_for(name)
    if recipe_type is not None and issubclass(recipe_type, WeightTrainingRecipe):
        return recipe_type
    return None


#: The factory that ``storage.artifact_backend: git_lfs`` selects, over ``storage.artifact_repository``.
GIT_LFS_ARTIFACT_BACKEND = "reef.artifact.git_lfs:GitLFSRepositoryBackendFactory"
#: The template items that one evaluation process builds at a time (``TaskTemplateWorker``).
TEMPLATE_BUILD_SLOTS = 16


def _require_non_empty(value: str | None, setting: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{setting} is required")
    return value.strip()


def connect_weight_objects(
    settings: ServiceSettings,
    *,
    model_path: str,
    runs_training: bool,
) -> LiveObjects:
    """The runtime and the training objects of a weight-training deployment in one process.

    The result holds the facts of the selected training backend, which come from the component config alone
    (``training_backend_facts``), and the serving runtime, which comes from the deployment's ``inference``
    settings and the facts' ``artifact_format`` (``reef.deploy.server.serving``). With ``runs_training``, the
    process is a training service, and the result also holds the training component. No other process builds it:
    control reads the facts and asks the training service through the jobs queue (``reef.train.service.worker``).
    """
    backend = training_deployment_for(settings.training_backend)
    config = backend.component_config(asdict(settings))
    facts = training_backend_facts(config, model_path=model_path)
    component = build_training_component(config, model_path=model_path) if runs_training else None
    try:
        runtime = RuntimeRegistry().build(
            serving_runtime_config(settings, backend, facts.artifact_format), model_path=model_path
        )
    except BaseException:
        if component is not None:
            component.close()
        raise
    return LiveObjects(runtime=runtime, training_component=component, training_facts=facts)


def _upstream_runtime(settings: ServiceSettings) -> InferenceRuntime | None:
    """The proxy runtime ``reef.upstream_url`` names, or None to leave recipes
    to their own resolution (a recipe-config ``runtime`` section, else the
    ``REEF_UPSTREAM_URL`` environment)."""
    if not settings.upstream_url:
        return None
    return InferenceProxyRuntime(
        base_url=settings.upstream_url,
        api_key=settings.upstream_api_key or None,
        api=settings.upstream_api,
        inference_timeout_s=settings.inference_timeout_s,
    )


def weight_recipe_config(
    recipe_type: type[WeightTrainingRecipe], recipe: RecipeSettings, settings: ServiceSettings, env: Mapping[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The config of a weight-training recipe of the settings ``recipe`` in the deployment of ``settings``, and its
    fields' values resolved against ``env``.

    The config holds the recipe's own settings (``recipe.config``), the deployment's model path, the recipe's
    ``activation`` and ``pipeline`` sections, and the options of the recipe's algorithm (``recipe.algorithm``) as its
    ``algorithm`` section. ``load_recipe(recipe_type, config, env, field_values=values)`` builds
    the recipe from the result, as each service does. A deployment that names no model gives none.
    ``RecipeConfigError``: a setting is not a field of the recipe.
    """
    recipe_config = training_recipe_config(recipe_type, recipe.recipe_config, model_path=settings.model_path or None)
    if recipe.activation_settings is not None:
        recipe_config["activation"] = dict(recipe.activation_settings)
    if recipe.pipeline_settings is not None:
        recipe_config["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.report_setting is not None:
        recipe_config["report"] = recipe.report_setting
    if recipe.algorithm_options:
        recipe_config[ALGORITHM_SECTION] = dict(recipe.algorithm_options)
    return recipe_config, resolve_config_field_values(recipe_type, recipe_config.get("data", {}), env)


#: The keys a recipe that trains weights through a component reads at the top of its config.
COMPOSED_RECIPE_KEYS = frozenset({"components", "model", "data", "execution", "executors", "harness"})


def composed_recipe_config(
    recipe_type: type[Recipe],
    config: dict[str, Any],
    weight_type: type[WeightTrainingRecipe],
    recipe: RecipeSettings,
    settings: ServiceSettings,
) -> dict[str, Any]:
    """The config of ``recipe_type``, a composite that trains weights through one of its components of class
    ``weight_type``: ``config`` with the deployment's model path, when it names one, as every component's model, and the recipe's
    ``pipeline`` section and algorithm options (``recipe.algorithm``) in that component's config. Raise
    ``ValueError`` for a key that the composite does not read."""
    unknown = sorted(
        key for key in config if key not in COMPOSED_RECIPE_KEYS and key not in recipe_type.config_sections
    )
    if unknown:
        raise ValueError(
            f"reef.{unknown[0]} is not a setting of {recipe_type.__name__}; a component's settings go under "
            "components.<name>.config"
        )
    if settings.model_path:
        config = {**config, "model": {**dict(config.get("model", {})), "path": settings.model_path}}
    weight_sections: dict[str, Any] = {}
    if recipe.pipeline_settings is not None:
        if "recipes" in recipe.pipeline_settings:
            raise ValueError("set recipes on the trainer that runs them in components.<name>.config.recipes")
        weight_sections["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.algorithm_options:
        weight_sections[ALGORITHM_SECTION] = dict(recipe.algorithm_options)
    if weight_sections:
        # The component that trains weights keeps these sections under its own config.
        components = dict(config["components"])
        for name, section in components.items():
            if recipe_class_for(section["implementation"]) is weight_type:
                components[name] = {**section, "config": {**section.get("config", {}), **weight_sections}}
        config = {**config, "components": components}
    if recipe.activation_settings is not None:
        # The composite activates the artifacts of all its components with one rule.
        config = {**config, "activation": dict(recipe.activation_settings)}
    if recipe.report_setting is not None:
        # The composite refuses it: each component sets its own report type.
        config = {**config, "report": recipe.report_setting}
    return config


def recipe_of(recipe: RecipeSettings, settings: ServiceSettings, env: Mapping[str, str]) -> Recipe:
    """The recipe that ``recipe`` describes (``mounted_recipe_settings``), with the settings of the deployment,
    ``settings``, such as its model path. It builds no live object.

    A weight recipe loads with its fields from the flat config (``weight_recipe_config``); a composite that trains
    weights through a component with the deployment's model (``composed_recipe_config``); any other class, and
    ``recipe``, the record-only recipe, with its sections (``with_recipe_sections``). Raise ``ValueError`` for a
    recipe that does not load.
    """
    weight_type = _training_recipe_type(recipe.recipe)
    if weight_type is not None:
        config, values = weight_recipe_config(weight_type, recipe, settings, env)
        return load_recipe(weight_type, config, env, field_values=values)
    config = dotted_recipe_config(recipe, settings)
    recipe_type = recipe_class_for(recipe.recipe)
    if recipe_type is None:
        raise ValueError(f"recipe.implementation {recipe.recipe!r} is recipe or a package.module:ClassName")
    if config.get("runtime"):
        raise ValueError("a recipe has no runtime: the deployment's inference.runtime selects it")
    weight_training = weight_training_selection(recipe_type, config)
    if weight_training is not None:
        return build_recipe(
            recipe.recipe,
            env,
            config=composed_recipe_config(recipe_type, config, weight_training[0], recipe, settings),
        )
    return build_recipe(recipe.recipe, env, config=with_recipe_sections(config, recipe))


def deployment_objects(settings: ServiceSettings, env: Mapping[str, str], *, runs_training: bool) -> LiveObjects:
    """The runtime and the training objects of the deployment of ``settings``, which its sections alone decide.

    A deployment with ``training.backend`` trains weights: the result holds the facts of that backend, the serving
    runtime of the ``inference`` section, and, with ``runs_training``, the training component
    (``connect_weight_objects``). Any other deployment holds the runtime of ``inference.runtime``, else the proxy
    to ``inference.upstream-url``, else the proxy that ``REEF_UPSTREAM_URL`` names in ``env``, else none. The
    harness objects come after (``harness_components``).
    """
    if settings.training_backend is not None:
        return connect_weight_objects(
            settings,
            # A deployment that names no model trains and serves each scenario's own (RFC #1972).
            model_path=settings.model_path or "",
            runs_training=runs_training,
        )
    runtime = (
        RuntimeRegistry().build(settings.inference_runtime, model_path=settings.model_path or "", environ=env)
        if settings.inference_runtime
        else _upstream_runtime(settings)
    )
    return LiveObjects(runtime=resolve_proxy_runtime(env, runtime))


def deployment_harness(settings: ServiceSettings) -> HarnessDeploymentSettings | None:
    """The deployment's ``harness`` section, parsed, with its ``sandbox.harness-runs`` and ``sandbox.harness-agent``;
    ``None`` for a deployment without one, which evolves no harness. Raise ``ConfigError`` for a section that
    ``HarnessDeploymentSettings`` refuses."""
    if settings.harness_settings is None:
        return None
    try:
        section = HarnessDeploymentSettings.from_config(settings.harness_settings or {}, setting="harness")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return replace(section, run_sandbox=settings.harness_run_sandbox, agent_sandbox=settings.harness_agent_sandbox)


def deployment_adapter(settings: ServiceSettings) -> str | None:
    """The adapter of the deployment's harness (``deployment_harness``), or ``None`` for a deployment that evolves
    no harness: what a process that builds no harness objects knows of the harness, such as the inference
    service."""
    harness = deployment_harness(settings)
    return None if harness is None else harness.adapter


def with_harness_components(
    live: LiveObjects,
    harness: HarnessDeploymentSettings | None,
    environ: Mapping[str, str],
    *,
    runs_training: bool,
    worker_executor: ExecutorSettings | None = None,
    model_name: str | None = None,
) -> LiveObjects:
    """``live`` with the harness objects of the deployment whose ``harness`` section is ``harness``.

    For a deployment with a ``harness`` section, the result holds the ``HarnessFacts`` of the section and the
    models of the harness runs (``reef.control.scenario.live_objects.harness_models``): the runtime of ``live``,
    named the served model ``model_name`` when the runtime names none, and the section's named models. With
    ``runs_training``, the process is a training service, and the result also holds a new
    ``HarnessTrainingComponent`` built from the section and those models
    (``HarnessTrainingComponent.from_settings``), whose run workers ``worker_executor`` places; ``environ`` holds
    the variables that its sandbox and its agent's isolation read. No other process builds the component. For
    ``harness`` None, the result is ``live``. The served endpoint must be in ``live`` before the call, because the
    models read it once. A deployment that also trains weights names the harness component in the evaluation calls.

    Raise ``ConfigError`` for a ``harness`` section that names no usable executor, agent or model. The training
    service builds the job objects of each job's harness settings when the job runs
    (``HarnessTrainingComponent.job_objects``).
    """
    if harness is None:
        return live
    # A deployment that also trains weights keeps each component in its own directory: the evaluation calls name
    # the harness component, so that the snapshot's hooks for it stay out.
    component = None if live.training_facts is None else HARNESS_COMPONENT
    models = harness_models(harness, live, environ, model_name=model_name, component=component)
    built = (
        HarnessTrainingComponent.from_settings(harness, models, environ=environ, worker_executor=worker_executor)
        if runs_training
        else None
    )
    return replace(
        live, harness_component=built, harness_facts=HarnessFacts.from_settings(harness), harness_models=models
    )


def harness_components(
    live: LiveObjects, settings: ServiceSettings, environ: Mapping[str, str], *, runs_training: bool
) -> LiveObjects:
    """``live`` with the harness objects of the deployment of ``settings`` (``with_harness_components``): its ``harness`` section (``deployment_harness``), the run workers that
    ``execution.evolution`` places, and the served model's name ``reef.model_path``."""
    return with_harness_components(
        live,
        deployment_harness(settings),
        environ,
        runs_training=runs_training,
        worker_executor=role_executor_settings(settings.execution_config, "evolution"),
        model_name=settings.model_path or None,
    )


def composes_components(settings: ServiceSettings) -> bool:
    """Whether the deployment of ``settings`` declares several components: it trains weights
    (``training.backend``) and evolves a harness (a ``harness`` section). Its harness runs then call this Reef,
    so that they sample the snapshot that the scenario serves."""
    return settings.training_backend is not None and settings.harness_settings is not None


def dotted_recipe_config(recipe: RecipeSettings, settings: ServiceSettings) -> dict[str, Any]:
    """The flat config of the recipe class that ``recipe.recipe`` names by its ``package.module:ClassName``, when
    the class trains no weights itself: the recipe's own config (``RecipeSettings.recipe_config``), and the
    ``execution``, ``executors`` and ``harness`` sections of the deployment of ``settings``, whose adapter a harness
    recipe reads (``HarnessEvolutionRecipe.adapter``)."""
    config = {**dict(recipe.recipe_config), **dict(settings.execution_config)}
    if settings.harness_settings is not None:
        config["harness"] = dict(settings.harness_settings)
    return config


def with_recipe_sections(config: Mapping[str, Any], recipe: RecipeSettings) -> dict[str, Any]:
    """``config`` with the ``pipeline``, ``activation`` and ``report`` sections that ``recipe`` sets."""
    sections = dict(config)
    if recipe.pipeline_settings is not None:
        sections["pipeline"] = dict(recipe.pipeline_settings)
    if recipe.activation_settings is not None:
        sections["activation"] = dict(recipe.activation_settings)
    if recipe.report_setting is not None:
        sections["report"] = recipe.report_setting
    return sections


@dataclass(frozen=True)
class DeploymentRecipes(RecipeLoader):
    """Loads the recipe that a scenario mounts (``ScenarioSettings.recipe``) with the settings of the deployment.

    Values: ``settings`` are the deployment's settings. ``environ`` is a copied environment without queue client
    or server credentials; recipe config fields and stages read only that copy. Purpose: ``build_dispatcher``
    gives one to the dispatcher, whose scenario factory loads each mounted recipe with it.
    """

    settings: ServiceSettings
    environ: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "environ",
            {
                name: value
                for name, value in self.environ.items()
                if name not in {"REEF_QUEUE_TOKEN", "REEF_QUEUE_TOKENS"}
            },
        )

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        """The recipe of ``recipe``, read with the deployment's other settings (``mounted_recipe_settings``,
        ``recipe_of``). Raise ``ValueError`` for a recipe that does not load."""
        return recipe_of(mounted_recipe_settings(recipe), self.settings, self.environ)

    def stage_environ(self) -> Mapping[str, str]:
        return self.environ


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
    reference = SegmentStore.reference(settings.segment_backend, setting="storage.segment_backend")
    return SegmentStore.referenced_class(reference).from_config(reference.config, directory=directory)


def build_data_store(settings: ServiceSettings, task_files: TaskFileStore) -> DataStore:
    """The data store that ``storage.data_store`` names, sharing ``task_files`` without owning it, and owning the
    segment store of ``storage.segment_backend``.

    Unset follows ``storage.record_backend``: ``postgres`` uses ``storage.record_database_url`` and the schema
    ``reef_data``, and ``sqlite`` or a plugin record backend uses ``sqlite``, in ``<agent_record_dir>/data``.
    """
    directory = Path(settings.agent_record_dir)
    choice = settings.data_store
    if choice is None:
        choice = "postgres" if settings.record_backend == "postgres" else "sqlite"
    segments = build_segment_store(settings)
    # Without a segment store, the job data directories stay in a directory that the services share.
    job_directories = segments if segments is not None else LocalSegmentStore(directory / "job-directories")
    ttl_seconds = settings.job_directory_ttl_s
    writers = settings.job_data_writers
    try:
        if choice == "postgres":
            return PostgresDataStore(
                _require_non_empty(settings.record_database_url, "reef.record_database_url"),
                task_files,
                segments=segments,
                job_directories=job_directories,
                job_directory_ttl_seconds=ttl_seconds,
                job_data_writers=writers,
            )
        if choice == "sqlite":
            return SQLiteDataStore(directory / "data", task_files, segments, job_directories, ttl_seconds, writers)
        reference = DataStore.reference(choice, setting="storage.data_store")
        return DataStore.referenced_class(reference).from_config(
            reference.config,
            directory=directory,
            task_files=task_files,
            segments=segments,
            job_directory_ttl_seconds=ttl_seconds,
            job_data_writers=writers,
        )
    except BaseException:
        # The data store owns the segment store after it exists. Until then, this code closes it.
        if segments is not None:
            segments.close()
        raise


def open_service_coordination(settings: ServiceSettings) -> Coordination:
    """The deployment's coordination store: on ``storage.coordination_backend``, which defaults to the built-in
    record backend, with the record database and schema of ``settings``."""
    backend = settings.coordination_backend
    if backend is None:
        if not isinstance(settings.record_backend, str) or settings.record_backend not in ("sqlite", "postgres"):
            raise ValueError("a plugin storage.record_backend needs storage.coordination_backend")
        backend = settings.record_backend
    return open_coordination(
        backend,
        agent_record_dir=settings.agent_record_dir,
        record_database_url=settings.record_database_url,
        record_database_schema=settings.record_database_schema,
        default_attempts=settings.work_max_attempts,
    )


def data_credentials(settings: ServiceSettings, environ: Mapping[str, str]) -> DataServiceCredentials:
    """The source of the bearer tokens of the data service reads: the plugin that ``data.credentials`` names, else
    the deployment's first service token (``StaticDataServiceCredentials``)."""
    if settings.data_credentials is None:
        return StaticDataServiceCredentials(settings.tokens[0] if settings.tokens else None)
    reference = DataServiceCredentials.reference(settings.data_credentials, setting="data.credentials")
    return DataServiceCredentials.referenced_class(reference).from_config(reference.config, environ=environ)


def build_task_files(settings: ServiceSettings) -> TaskFileStore:
    """The task file store that ``storage.task_file_backend`` names, in ``storage.task_file_dir``."""
    task_file_directory = Path(settings.task_file_dir)
    if settings.task_file_backend == "local":
        return LocalTaskFileStore(task_file_directory)
    reference = TaskFileStore.reference(settings.task_file_backend, setting="storage.task_file_backend")
    return TaskFileStore.referenced_class(reference).from_config(reference.config, directory=task_file_directory)


def open_scenario_storage(settings: ServiceSettings) -> tuple[ScenarioStorage, DataStore]:
    """The deployment's scenario storage (``storage.record_backend``), which owns the task file store, and the data
    store (``build_data_store``), which keeps the scenarios' records. The caller closes the data store before the
    storage, because the data store shares the task file store."""
    record_directory = Path(settings.agent_record_dir)
    task_files = build_task_files(settings)
    data: DataStore | None = None
    try:
        data = build_data_store(settings, task_files)
        if settings.record_backend == "postgres":
            storage: ScenarioStorage = PostgresScenarioStorage(
                _require_non_empty(settings.record_database_url, "reef.record_database_url"),
                record_directory,
                schema=settings.record_database_schema,
                task_files=task_files,
                data=data,
            )
        elif settings.record_backend == "sqlite":
            storage = SQLiteScenarioStorage(record_directory, task_files=task_files, data=data)
        else:
            reference = ScenarioStorage.reference(settings.record_backend, setting="storage.record_backend")
            storage_class = ScenarioStorage.referenced_class(reference)
            storage = storage_class.from_config(
                reference.config, directory=record_directory, task_files=task_files, data=data
            )
    except BaseException:
        # The storage owns the task file store after it exists. Until then, this code closes it.
        if data is not None:
            data.close()
        task_files.close()
        raise
    return storage, data


def build_artifact_backend(settings: ServiceSettings) -> ConfigurableRepositoryBackendFactory:
    """Build the artifact backend that every service of the deployment uses."""
    artifact_backend = (
        {"module": GIT_LFS_ARTIFACT_BACKEND, "config": {"repository": settings.artifact_repository}}
        if settings.artifact_backend == "git_lfs"
        else settings.artifact_backend
    )
    reference = ConfigurableRepositoryBackendFactory.reference(artifact_backend, setting="storage.artifact_backend")
    factory_class = ConfigurableRepositoryBackendFactory.referenced_class(reference)
    context = RepositoryBackendContext(
        work_dir=Path(settings.artifact_work_dir), cache_dir=Path(settings.artifact_cache_dir)
    )
    try:
        backend_factory = factory_class.from_config(reference.config, context=context)
    except Exception as error:
        error.add_note(f"while building storage.artifact_backend {factory_class.__name__}")
        raise
    return backend_factory


def build_dispatcher(
    settings: ServiceSettings,
    *,
    environ: Mapping[str, str] | None = None,
    hold_local_cycles: bool = False,
    evaluation_token: str | None = None,
    new_artifacts: NewArtifacts | None = None,
    recipe_calls: RecipeCalls | None = None,
    components: frozenset[str] = frozenset(SERVICE_NAMES),
) -> Dispatcher:
    """Build the dispatcher of a service.

    ``new_artifacts`` observes the scenario storage's commits, so the service
    evaluates each new artifact with its scenario's settings. ``recipe_calls`` is where the trainers keep the
    calls that control makes for a recipe outside the trainer's lock; None is a process that makes none.

    The evaluation calls of a deployment of several components (``composes_components``) come back to this
    service, so a candidate of one component is evaluated against the snapshot the others serve;
    ``evaluation_token`` is the token they present, one the app accepts on the evaluation routes alone, since
    those calls run candidate code, and ``hold_local_cycles`` holds its local cycles until the service answers. A
    deployment of one component calls its runtime's endpoint directly, and neither applies to it.

    ``components`` names the services that this process runs (``SERVICE_NAMES``); the default is all of them,
    the one-process layout.
    """
    env = os.environ if environ is None else environ
    coordination = open_service_coordination(settings)
    try:
        configure_queue_transport(coordination, env, components=components)
        # Only a process that runs the training service builds a training component.
        runs_training = ServiceSet.of(components).runs_training
        live = deployment_objects(settings, env, runs_training=runs_training)
    except BaseException:
        coordination.close()
        raise
    calls_service = composes_components(settings)
    if calls_service:
        # A composite's evaluation calls come back to this Reef, so they sample the snapshot it serves.
        served_url = settings.served_url or default_served_url(settings.host, settings.port)
        live = replace(live, served_endpoint=ServedEndpoint(url=served_url, token=evaluation_token))
    # Where each trainer's recipe runs (``reef.recipe_host``).
    live = replace(live, recipe_host=recipe_host(settings.recipe_host), recipe_calls=recipe_calls)
    if settings.data_url is not None:
        # Recipe code reads the scenarios' stores through the data service, not in this process.
        live = replace(
            live, data_service=DataServiceReads(url=settings.data_url, credentials=data_credentials(settings, env))
        )
    experiment_tracker = None
    scenario_storage: ScenarioStorage | None = None
    data_store: DataStore | None = None
    dispatcher: Dispatcher | None = None
    try:
        # The harness training component reads the served endpoint, so it is built after ``live`` has it.
        live = harness_components(live, settings, env, runs_training=runs_training)
        scenario_storage, data_store = open_scenario_storage(settings)
        live = replace(live, data_store=data_store)
        task_import = (
            TaskImport(Path(settings.task_import_manifest), Path(settings.task_import_tasks_root))
            if settings.task_import_manifest is not None and settings.task_import_tasks_root is not None
            else None
        )
        # Record tracing observes storage events; the storage closes the observer with itself.
        record_observer = build_record_observer(settings.tracing_config, environ=env)
        if record_observer is not None:
            scenario_storage = ObservedScenarioStorage(scenario_storage, record_observer)
        if new_artifacts is not None:
            scenario_storage = ObservedScenarioStorage(scenario_storage, new_artifacts)
        # The inference path and the data service append and read records without opening a scenario.
        record_storage = scenario_storage
        # Each scenario's session reads its training samples from the data store.
        scenario_storage = DataScenarioStorage(scenario_storage, data_store, task_import)
        backend_factory = build_artifact_backend(settings)
        if not isinstance(settings.training_settings, Mapping):
            raise ValueError("training must be an object")
        experiment_tracker = build_experiment_tracker(
            settings.wandb_config,
            model=settings.model_path,
            training_config=settings.training_settings,
        )
        dispatcher = Dispatcher(
            backend_factory,
            live=live,
            local_artifact_dir=Path(settings.artifact_cache_dir) / "staged",
            scenario_storage=scenario_storage,
            record_storage=record_storage,
            record_access=(
                RemoteRecords(coordination.work_queue)
                if ServiceSet.of(components).runs_control and isinstance(coordination.work_queue, RemoteWorkQueue)
                else None
            ),
            allow_implicit_creation=settings.allow_implicit_scenario_creation,
            experiment_tracker=experiment_tracker,
            hold_local_cycles=hold_local_cycles and calls_service,
            scenario_idle_unload_seconds=settings.scenario_idle_unload_s,
            scenario_admission=(
                ScenarioLimits(
                    max_loaded_scenarios=settings.max_loaded_scenarios, max_scenarios=settings.max_scenarios
                )
                if settings.scenario_admission is None
                else ScenarioAdmission.from_setting(settings.scenario_admission, setting="reef.scenario_admission")
            ),
            coordination=coordination,
            # A standby waits here, before it loads or serves anything, until the active instance stops.
            control_lease=(
                wait_for_control_lease(coordination.control_lease, instance_id("control"))
                if ServiceSet.of(components).runs_control
                else None
            ),
            components=components,
            work_retention_seconds=settings.work_retention_s,
            training_max_jobs=settings.training_max_jobs,
            training_manager=(
                None
                if settings.training_manager is None
                else TrainingManager.from_setting(settings.training_manager, setting="training.manager")
            ),
            recipes=DeploymentRecipes(settings, env),
        )
        if dispatcher.services.runs_evaluation:
            # The worker serves each rollout's candidate itself, from the scenario's repository.
            dispatcher.workers.add(
                EvaluationRolloutWorker(
                    dispatcher.queue,
                    LocalCandidateEndpoints(dispatcher.candidates),
                    worker_id=instance_id("evaluation"),
                    trial_observer=(
                        None
                        if settings.evaluation_trial_observer is None
                        else TrialObserver.from_setting(
                            settings.evaluation_trial_observer, setting="evaluation.trial_observer"
                        )
                    ),
                    agent_host=settings.evaluation_agent_host,
                    slots=settings.evaluation_max_sandboxes,
                    on_stop=settings.evaluation_on_stop,
                    finish_timeout_s=settings.evaluation_finish_timeout_s,
                )
            )
            # Template preparation has its own slots so waiting for a builder leaves rollout workers available.
            dispatcher.workers.add(
                TaskTemplateWorker(
                    dispatcher.queue,
                    LocalCandidateEndpoints(dispatcher.candidates),
                    (
                        DockerfileTemplateBuilder()
                        if settings.evaluation_task_template_builder is None
                        else TaskTemplateBuilder.from_setting(
                            settings.evaluation_task_template_builder, setting="evaluation.task_template_builder"
                        )
                    ),
                    worker_id=instance_id("evaluation-templates"),
                    slots=TEMPLATE_BUILD_SLOTS,
                )
            )
        if (
            dispatcher.services.runs_control
            and not dispatcher.services.runs_harness
            and harness_adapter(live) is not None
        ):
            # The harness service runs in another process: it sends each import here to commit.
            dispatcher.workers.add(
                HarnessSyncWorker(dispatcher.queue, dispatcher, worker_id=instance_id("harness-sync"))
            )
        if dispatcher.services.runs_data and data_store is not None:
            dispatcher.workers.add(
                DataWorker(
                    dispatcher.queue,
                    data_jobs(dispatcher, ArtifactSources.from_setting(settings.artifact_sources), ArchiveWriters()),
                    worker_id=instance_id("data"),
                )
            )
        return dispatcher
    except BaseException:
        if dispatcher is not None:
            # The dispatcher owns these resources now; its workers must stop before their stores close.
            with suppress(Exception):
                dispatcher.close()
        else:
            # The data store first: the scenario storage closes the task file store that it shares.
            if data_store is not None:
                with suppress(Exception):
                    data_store.close()
            if scenario_storage is not None:
                with suppress(Exception):
                    scenario_storage.close()
            close_runtimes(live.job_components(), live.runtime)
            if experiment_tracker is not None:
                with suppress(Exception):
                    experiment_tracker.close()
            coordination.close()
        raise


def build_app(
    settings: ServiceSettings,
    *,
    environ: Mapping[str, str] | None = None,
    inference_handler: InferenceHandler | None = None,
    lifecycle: LifecycleSettings | None = None,
    components: frozenset[str] = frozenset(SERVICE_NAMES),
) -> web.Application:
    """Build the complete Reef server app from settings: dispatcher, retention, retries, tokens and cleanup.

    The app owns the dispatcher it builds and closes it on cleanup.
    ``inference_handler`` replaces the recipe runtime's handler for every
    inference request; the caller owns it and releases it after the app stops.
    An embedding application adds its middleware and routes to the returned
    app before startup and reaches the dispatcher with ``get_dispatcher(app)``.
    The service tokens protect the added routes too.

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
                "reef.routing_manifest runs only as a managed routing deployment started by reef serve, which "
                "supplies the Semantic Router selection credential and control socket"
            )
        policy = settings.routing_deployment
        if settings.port == policy.sr_management_port:
            raise ValueError("reef.port must differ from routing sr_management_port")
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
        )
        retry_policy = InferenceRetryPolicy(
            initial_s=settings.inference_retry_initial_s,
            max_s=settings.inference_retry_max_s,
            timeout_s=settings.inference_retry_timeout_s,
        )
    record_retention = RecordRetention(max_bytes=settings.agent_record_retention_max_bytes)
    # A composite's model calls come back to this service, which answers only once the app listens: its local
    # cycles wait for that, so a harness job started by the preload never fails its calls into a skip.
    # Evaluation calls run candidate code, so they get a token of their own that opens the evaluation routes alone,
    # never a service token. Every process derives the same one from the service tokens.
    evaluation_token = evaluation_token_for(settings.tokens)
    new_artifacts = NewArtifacts()
    recipe_calls = RecipeCalls()
    dispatcher = build_dispatcher(
        settings,
        environ=environ,
        hold_local_cycles=True,
        evaluation_token=evaluation_token,
        new_artifacts=new_artifacts,
        recipe_calls=recipe_calls,
        components=components,
    )
    try:
        evaluations = ArtifactEvaluations(
            dispatcher,
            task_sandbox_provider=settings.task_sandbox_provider,
            new_artifacts=new_artifacts,
            sources=ArtifactSources.from_setting(settings.artifact_sources),
            requires_prepared_templates=settings.evaluation_require_prepared_templates,
            pin_task_files=settings.evaluation_pin_task_files,
        )
        # Reef's own trajectory processor; a deployment can give the runner another one before the app starts.
        recipe_call_runner = RecipeCallRunner(dispatcher, recipe_calls, evaluations)
        recipe_call_runner.use_processor(
            ScoredRolloutProcessor(dispatcher, EvaluationReads(dispatcher, evaluations.results))
        )
        # No tokens (e.g. REEF_TOKEN="" in the environment) means no auth,
        # not auth with the empty string.
        app = create_app(
            dispatcher,
            tokens=settings.tokens,
            evaluation_tokens=evaluation_token,
            console_origins=settings.console_origins,
            inference_handler=inference_handler,
            close_dispatcher=True,
            record_retention=record_retention,
            open_local_cycles_at=default_served_url(settings.host, settings.port),
            routing=routing,
            lifecycle=lifecycle,
            preview=preview,
            inference_retry_policy=retry_policy,
            evaluations=evaluations,
            recipe_calls=recipe_call_runner,
            artifact_imports=ArtifactImports(
                ArtifactSources.from_setting(settings.artifact_sources),
                Path(settings.artifact_cache_dir) / "imports",
            ),
            harness_inference_url=settings.harness_inference_url,
            max_task_archive_bytes=settings.max_task_archive_bytes,
            upstream_api_key=settings.upstream_api_key,
            inference_timeout_s=settings.inference_timeout_s,
            inference_connection_limit=settings.inference_connection_limit,
        )
        app.cleanup_ctx.append(EndOnLeaseLoss(dispatcher).run)
        return app
    except BaseException:
        with suppress(Exception):
            dispatcher.close()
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
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def watch(self) -> None:
        while not self.dispatcher.lease_lost.is_set():
            await asyncio.sleep(self.poll_seconds)
        signal.raise_signal(signal.SIGTERM)

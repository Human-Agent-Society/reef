"""Typed section dataclasses for ``ServiceSettings``.

Each frozen dataclass groups one domain of ``ServiceSettings`` fields and owns
the validation invariants for those fields. None of these classes declare
``config_help`` metadata, so ``check_settings_reference.py`` continues to
generate the reference page from ``ServiceSettings`` alone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from reef.artifact.backend import ArtifactBackend
from reef.artifact.sources import ArtifactSourceReader
from reef.control.operations.tasks import DEFAULT_MAX_TASK_ARCHIVE_BYTES
from reef.control.recipe.host import RECIPE_HOSTS, RecipeHost
from reef.control.recipe.sources import RECIPE_SOURCES, RecipeSources
from reef.control.scenario.admission import ScenarioAdmission, ScenarioLimits
from reef.core.http.origins import plain_http_hosts
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.trials import TrialObserver
from reef.evaluation.service.worker import ON_STOP_CHOICES, check_finish_timeout
from reef.execution.sandbox.task_environment import checked_task_environment
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings
from reef.storage.data.job_directories import JOB_DATA_WRITERS, JOB_DIRECTORY_TTL_SECONDS
from reef.storage.data.segments import SegmentStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.scenario.data_service import DataServiceCredentials
from reef.storage.sql.setup import postgres_url, validate_postgres_schema
from reef.train.manager import TrainingManager


@dataclass(frozen=True, slots=True)
class ServerSection:
    """HTTP bind, authentication, routing, recipe, and scenario-limit fields of ``ServiceSettings``.

    Values: matches the 16 ``reef.*`` fields of ``ServiceSettings`` plus
    ``routing_deployment``. ``routing_manifest`` is None or a non-empty path.
    ``scenario_idle_unload_s`` is None or positive. ``max_loaded_scenarios`` and
    ``max_scenarios`` satisfy ``ScenarioLimits`` and cannot be set together with
    ``scenario_admission``. ``recipe_api_url`` is None or an absolute HTTP(S) URL.
    ``recipe_harbor`` is a non-empty program name. Purpose: ``ServiceSettings.server``
    constructs and validates this view, and ``ServiceSettings.from_sections`` reads it.
    """

    host: str = "0.0.0.0"
    port: int = 8900
    tokens: tuple[str, ...] = ()
    allow_unauthenticated: bool = False
    served_url: str | None = None
    console_origins: tuple[str, ...] = ()
    routing_manifest: str | None = None
    routing_deployment: RoutingDeploymentSettings = field(default_factory=RoutingDeploymentSettings)
    recipe_host: str | Mapping[str, Any] | None = None
    recipe_sources: str | Mapping[str, Any] | None = None
    recipe_api_url: str | None = None
    recipe_harbor: str = "harbor"
    allow_implicit_scenario_creation: bool = True
    scenario_idle_unload_s: float | None = None
    max_loaded_scenarios: int | None = None
    max_scenarios: int | None = None
    scenario_admission: str | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.routing_manifest is not None and (
            not isinstance(self.routing_manifest, str) or not self.routing_manifest
        ):
            raise ValueError("reef.routing-manifest must be a non-empty path")
        if self.scenario_idle_unload_s is not None and self.scenario_idle_unload_s <= 0:
            raise ValueError("reef.scenario-idle-unload-s must be positive")
        ScenarioLimits(max_loaded_scenarios=self.max_loaded_scenarios, max_scenarios=self.max_scenarios)
        if self.scenario_admission is not None:
            if self.max_loaded_scenarios is not None or self.max_scenarios is not None:
                raise ValueError(
                    "reef.max-loaded-scenarios and reef.max-scenarios configure the built-in admission; "
                    "a reef.scenario-admission plugin reads its own config"
                )
            ScenarioAdmission.reference(self.scenario_admission, setting="reef.scenario-admission")
        if self.recipe_host is not None:
            RecipeHost.reference(self.recipe_host, setting="reef.recipe-host", builtins=RECIPE_HOSTS)
        if self.recipe_sources is not None:
            RecipeSources.reference(self.recipe_sources, setting="reef.recipe-sources", builtins=RECIPE_SOURCES)
        if self.recipe_api_url is not None and (
            urlsplit(self.recipe_api_url).scheme not in ("http", "https") or not urlsplit(self.recipe_api_url).hostname
        ):
            raise ValueError("reef.recipe-api-url must be an absolute http or https URL")
        if not isinstance(self.recipe_harbor, str) or not self.recipe_harbor.strip():
            raise ValueError("reef.recipe-harbor must name the Harbor program")

    def routed_service(self, *, inference_timeout_seconds: float) -> RoutedServiceSettings:
        """The settings that the controller of a routing deployment reads."""
        return RoutedServiceSettings(
            routing_manifest=self.routing_manifest,
            host=self.host,
            port=self.port,
            has_tokens=bool(self.tokens),
            inference_timeout_seconds=inference_timeout_seconds,
        )


@dataclass(frozen=True, slots=True)
class InferenceSection:
    """Inference backend, engine, upstream, retry, and runtime fields of ``ServiceSettings``.

    Values: matches the 23 ``inference.*`` fields of ``ServiceSettings`` plus
    ``inference_runtime``. ``inference_connection_limit`` is None or a positive
    integer (not bool). ``inference_max_loaded_adapters`` is a positive integer
    (not bool). ``inference_prefix_sharing`` is None or bool. ``inference_serving``
    is None or a non-empty string. ``inference_serving_config`` is a mapping.
    Purpose: ``ServiceSettings.inference`` constructs and validates this view, and
    ``ServiceSettings.from_sections`` reads it.
    """

    inference_url: str | None = None
    inference_backend: str | None = None
    tensor_parallel_size: int | None = None
    inference_num_gpus: int | None = None
    inference_options: Mapping[str, Any] = field(default_factory=dict)
    inference_profiles: Mapping[str, Any] = field(default_factory=dict)
    inference_remote: Mapping[str, Any] = field(default_factory=dict)
    inference_serving: str | None = None
    inference_serving_config: Mapping[str, Any] = field(default_factory=dict)
    inference_max_loaded_adapters: int = 1
    inference_prefix_sharing: bool | None = None
    upstream_url: str | None = None
    upstream_api_key: str | None = None
    upstream_api: str = "openai"
    upstream_apis: tuple[str, ...] = ()
    inference_timeout_s: float = 300.0
    inference_models: Mapping[str, Any] = field(default_factory=dict)
    inference_connection_limit: int | None = None
    inference_handler_factory: str | None = None
    inference_handler_config: Mapping[str, Any] = field(default_factory=dict)
    inference_retry_initial_s: float = 0.05
    inference_retry_max_s: float = 1.0
    inference_retry_timeout_s: float = 300.0
    inference_runtime: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        connection_limit = self.inference_connection_limit
        if connection_limit is not None and (
            isinstance(connection_limit, bool) or not isinstance(connection_limit, int) or connection_limit < 1
        ):
            raise ValueError("inference.connection-limit must be a positive integer")
        adapters = self.inference_max_loaded_adapters
        if isinstance(adapters, bool) or not isinstance(adapters, int) or adapters <= 0:
            raise ValueError("inference.max-loaded-adapters must be a positive int")
        if self.inference_prefix_sharing is not None and not isinstance(self.inference_prefix_sharing, bool):
            raise ValueError("inference.prefix-sharing must be true or false")
        if self.inference_serving is not None and (
            not isinstance(self.inference_serving, str) or not self.inference_serving.strip()
        ):
            raise ValueError("inference.serving must be a non-empty string")
        if not isinstance(self.inference_serving_config, Mapping):
            raise ValueError("inference.serving-config must be an object")


@dataclass(frozen=True, slots=True)
class TrainingSection:
    """Training backend, Ray, manager, model path, and executor fields of ``ServiceSettings``.

    Values: matches the 9 ``training.*`` fields of ``ServiceSettings`` plus
    ``model_path`` and ``execution_config``. ``training_max_jobs`` is a positive
    integer (not bool). ``execution_config`` is a mapping whose keys are a subset
    of ``{"execution", "executors"}``. Purpose: ``ServiceSettings.training``
    constructs and validates this view, and ``ServiceSettings.from_sections`` reads it.
    """

    ray_address: str | None = None
    ray_namespace: str = "reef"
    training_backend: str | None = None
    training_ready_timeout: int = 3600
    training_backend_options: Mapping[str, Any] = field(default_factory=dict)
    train_timeout_s: float | None = None
    training_max_jobs: int = 1
    training_manager: str | Mapping[str, Any] | None = None
    training_settings: Mapping[str, Any] = field(default_factory=dict)
    model_path: str | None = None
    execution_config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.execution_config, Mapping):
            raise ValueError("ServiceSettings.execution_config must be a mapping")
        unknown_execution_keys = set(self.execution_config) - {"execution", "executors"}
        if unknown_execution_keys:
            raise ValueError(
                "ServiceSettings.execution_config holds only the execution and executors sections, got "
                + ", ".join(sorted(map(str, unknown_execution_keys)))
            )
        if self.training_manager is not None:
            TrainingManager.reference(self.training_manager, setting="training.manager")
        max_jobs = self.training_max_jobs
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise ValueError("training.max-jobs must be a positive integer")


@dataclass(frozen=True, slots=True)
class TeacherSection:
    """Frozen SGLang teacher-engine fields of ``ServiceSettings``.

    Values: matches the 5 ``teacher.*`` fields of ``ServiceSettings``.
    Purpose: ``ServiceSettings.teacher`` constructs this view, and
    ``ServiceSettings.from_sections`` reads it.
    """

    teacher_model_path: str | None = None
    teacher_num_gpus: int = 1
    teacher_port: int = 30001
    teacher_timeout: float = 300.0
    teacher_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StorageSection:
    """Artifact, record, data, coordination, segment, and task-file storage fields of ``ServiceSettings``.

    Values: matches the 21 ``storage.*`` fields of ``ServiceSettings``. Backend
    selections, PostgreSQL URLs/schemas, retention bounds, worker counts, and
    plugin references satisfy the same constraints as ``ServiceSettings``.
    Purpose: ``ServiceSettings.storage`` constructs and validates this view, and
    ``ServiceSettings.from_sections`` reads it.
    """

    artifact_backend: str | Mapping[str, Any] = "git_lfs"
    artifact_repository: str = ".reef/artifacts.git"
    artifact_work_dir: str = ".reef/artifact-work"
    artifact_cache_dir: str = ".reef/artifact-cache"
    artifact_sources: tuple[str | Mapping[str, Any], ...] = ()
    agent_record_dir: str = ".reef/agent-record"
    record_backend: str = "sqlite"
    data_store: str | None = None
    data_database_url: str | None = None
    data_database_schema: str = "reef_data"
    coordination_backend: str | None = None
    work_max_attempts: int = 3
    work_retention_s: float = 604800.0
    job_directory_ttl_s: float = JOB_DIRECTORY_TTL_SECONDS
    job_data_writers: int = JOB_DATA_WRITERS
    task_file_backend: str | Mapping[str, Any] = "local"
    segment_backend: str | Mapping[str, Any] | None = None
    task_file_dir: str = ".reef/task-files"
    record_database_url: str | None = None
    record_database_schema: str = "reef_records"
    agent_record_retention_max_bytes: int = 21474836480

    def __post_init__(self) -> None:
        retained_bytes = self.agent_record_retention_max_bytes
        if isinstance(retained_bytes, bool) or not isinstance(retained_bytes, int) or retained_bytes < 1:
            raise ValueError("storage.agent-record-retention-max-bytes must be a positive integer")
        if self.artifact_backend != "git_lfs":
            if isinstance(self.artifact_backend, str) and ":" not in self.artifact_backend:
                raise ValueError("storage.artifact-backend must be git_lfs or 'package.module:ClassName'")
            ArtifactBackend.reference(self.artifact_backend, setting="storage.artifact-backend")
            if self.artifact_repository != ".reef/artifacts.git":
                raise ValueError(
                    "storage.artifact-repository requires storage.artifact-backend: git_lfs; "
                    "a plugin backend reads its own config"
                )
        for reader in self.artifact_sources:
            ArtifactSourceReader.reference(reader, setting="storage.artifact-sources")
        if self.record_backend not in ("sqlite", "postgres"):
            raise ValueError("storage.record-backend must be sqlite or postgres")
        if isinstance(self.work_max_attempts, bool) or not isinstance(self.work_max_attempts, int):
            raise ValueError("storage.work-max-attempts must be an integer")
        if self.work_max_attempts < 1:
            raise ValueError("storage.work-max-attempts must be at least 1")
        if not math.isfinite(self.work_retention_s) or self.work_retention_s <= 0:
            raise ValueError("storage.work-retention-s must be a positive number of seconds")
        if not math.isfinite(self.job_directory_ttl_s) or self.job_directory_ttl_s <= 0:
            raise ValueError("storage.job-directory-ttl-s must be a positive number of seconds")
        if isinstance(self.job_data_writers, bool) or not isinstance(self.job_data_writers, int):
            raise ValueError("storage.job-data-writers must be an integer")
        if self.job_data_writers < 1:
            raise ValueError("storage.job-data-writers must be at least 1")
        if self.coordination_backend not in (None, "sqlite", "postgres"):
            raise ValueError("storage.coordination-backend must be sqlite or postgres")
        if self.data_store not in (None, "sqlite", "postgres"):
            raise ValueError("storage.data-store must be sqlite or postgres")
        data_store = self.data_store or self.record_backend
        if data_store == "postgres":
            if self.data_database_url is None and self.record_backend != "postgres":
                raise ValueError(
                    "storage.data-store: postgres needs storage.data-database-url, or storage.record-backend: postgres"
                )
            if self.data_database_url is not None:
                postgres_url(self.data_database_url, setting="storage.data-database-url")
            validate_postgres_schema(self.data_database_schema, setting="storage.data-database-schema")
        elif self.data_database_url is not None or self.data_database_schema != "reef_data":
            raise ValueError(
                "storage.data-database-url and storage.data-database-schema require storage.data-store: postgres"
            )
        if self.segment_backend not in (None, "local"):
            if isinstance(self.segment_backend, str) and ":" not in self.segment_backend:
                raise ValueError("storage.segment-backend must be local or 'package.module:ClassName'")
            SegmentStore.reference(self.segment_backend, setting="storage.segment-backend")
        if self.task_file_backend != "local":
            if isinstance(self.task_file_backend, str) and ":" not in self.task_file_backend:
                raise ValueError("storage.task-file-backend must be local or 'package.module:ClassName'")
            TaskFileStore.reference(self.task_file_backend, setting="storage.task-file-backend")
        if "postgres" in (self.record_backend, self.coordination_backend):
            if not isinstance(self.record_database_url, str) or not self.record_database_url:
                raise ValueError(
                    "storage.record-database-url is required for a postgres record or coordination backend"
                )
            postgres_url(self.record_database_url, setting="storage.record-database-url")
            validate_postgres_schema(self.record_database_schema, setting="storage.record-database-schema")
        elif self.record_database_url is not None or self.record_database_schema != "reef_records":
            raise ValueError(
                "storage.record-database-url and storage.record-database-schema require storage.record-backend or "
                "storage.coordination-backend: postgres"
            )


@dataclass(frozen=True, slots=True)
class DataSection:
    """Data-service and Harbor task-import fields of ``ServiceSettings``.

    Values: matches the 4 ``data.*`` fields and 2 ``task_import.*`` fields of
    ``ServiceSettings``. ``max_task_archive_bytes`` is a positive integer (not
    bool). ``data_plain_http_hosts`` holds distinct exact hosts (``plain_http_hosts``). ``task_import_manifest`` and ``task_import_tasks_root`` are either
    both None or both non-empty strings. Purpose: ``ServiceSettings.data``
    constructs and validates this view, and ``ServiceSettings.from_sections`` reads it.
    """

    max_task_archive_bytes: int = DEFAULT_MAX_TASK_ARCHIVE_BYTES
    data_url: str | None = None
    data_plain_http_hosts: tuple[str, ...] = ()
    data_credentials: str | Mapping[str, Any] | None = None
    task_import_manifest: str | None = None
    task_import_tasks_root: str | None = None

    def __post_init__(self) -> None:
        if self.data_credentials is not None:
            if isinstance(self.data_credentials, str) and ":" not in self.data_credentials:
                raise ValueError("data.credentials must be 'package.module:ClassName' or a module with its config")
            DataServiceCredentials.reference(self.data_credentials, setting="data.credentials")
        if self.data_url is not None and (not isinstance(self.data_url, str) or not self.data_url.strip()):
            raise ValueError("data.url must be a non-empty URL")
        hosts = plain_http_hosts(self.data_plain_http_hosts, "data.plain-http-hosts")
        object.__setattr__(self, "data_plain_http_hosts", hosts)
        archive_bytes = self.max_task_archive_bytes
        if isinstance(archive_bytes, bool) or not isinstance(archive_bytes, int) or archive_bytes < 1:
            raise ValueError("data.max-task-archive-bytes must be a positive integer")
        if (self.task_import_manifest is None) != (self.task_import_tasks_root is None):
            raise ValueError("task-import needs both manifest and tasks-root")
        if self.task_import_manifest == "" or self.task_import_tasks_root == "":
            raise ValueError("task-import.manifest and task-import.tasks-root must be non-empty paths")


@dataclass(frozen=True, slots=True)
class EvaluationSection:
    """Evaluation-service and sandbox fields of ``ServiceSettings``.

    Values: matches the 8 ``evaluation.*`` fields and 3 ``sandbox.*`` fields of
    ``ServiceSettings``. ``task_sandbox_provider`` passes
    ``checked_task_environment``. ``harness_run_sandbox`` and
    ``harness_agent_sandbox`` are mappings (or None for ``harness_agent_sandbox``).
    ``evaluation_max_sandboxes`` is a positive integer (not bool).
    Purpose: ``ServiceSettings.evaluation`` constructs and validates this view,
    and ``ServiceSettings.from_sections`` reads it.
    """

    evaluation_agent_host: str = "host.docker.internal"
    task_sandbox_provider: str = "docker"
    harness_run_sandbox: Mapping[str, Any] = field(default_factory=dict)
    harness_agent_sandbox: Mapping[str, Any] | None = None
    evaluation_max_sandboxes: int = 4
    evaluation_on_stop: str = "requeue"
    evaluation_finish_timeout_s: float | None = None
    evaluation_trial_observer: str | Mapping[str, Any] | None = None
    evaluation_task_template_builder: str | Mapping[str, Any] | None = None
    evaluation_require_prepared_templates: bool = False
    evaluation_pin_task_files: bool = False

    def __post_init__(self) -> None:
        checked_task_environment(self.task_sandbox_provider, "sandbox.tasks.provider")
        for sandbox, name in (
            (self.harness_run_sandbox, "harness-runs"),
            (self.harness_agent_sandbox, "harness-agent"),
        ):
            if sandbox is not None and not isinstance(sandbox, Mapping):
                raise ValueError(f"sandbox.{name} must be an object")
        sandboxes = self.evaluation_max_sandboxes
        if isinstance(sandboxes, bool) or not isinstance(sandboxes, int) or sandboxes < 1:
            raise ValueError("evaluation.max-sandboxes must be a positive integer")
        if self.evaluation_on_stop not in ON_STOP_CHOICES:
            raise ValueError(f"evaluation.on-stop must be one of {', '.join(ON_STOP_CHOICES)}")
        check_finish_timeout(
            self.evaluation_on_stop,
            self.evaluation_finish_timeout_s,
            timeout_name="evaluation.finish-timeout-s",
            on_stop_name="evaluation.on-stop",
        )
        if self.evaluation_trial_observer is not None:
            TrialObserver.reference(self.evaluation_trial_observer, setting="evaluation.trial-observer")
        if not isinstance(self.evaluation_require_prepared_templates, bool):
            raise ValueError("evaluation.require-prepared-templates must be true or false")
        if not isinstance(self.evaluation_pin_task_files, bool):
            raise ValueError("evaluation.pin-task-files must be true or false")
        if self.evaluation_task_template_builder is not None:
            TaskTemplateBuilder.referenced_class(
                TaskTemplateBuilder.reference(
                    self.evaluation_task_template_builder, setting="evaluation.task-template-builder"
                )
            )


@dataclass(frozen=True, slots=True)
class ObservabilitySection:
    """Observability, harness, and generator pass-through fields of ``ServiceSettings``.

    Values: matches ``wandb_config``, ``tracing_config``, ``harness_inference_url``,
    ``harness_settings``, and ``generator_settings`` of ``ServiceSettings``.
    Purpose: ``ServiceSettings.observability`` constructs this view, and
    ``ServiceSettings.from_sections`` reads it.
    """

    wandb_config: Mapping[str, Any] = field(default_factory=dict)
    tracing_config: Mapping[str, Any] = field(default_factory=dict)
    harness_inference_url: str | None = None
    harness_settings: Mapping[str, Any] | None = None
    generator_settings: Mapping[str, Any] | None = None


SERVICE_SECTION_TYPES: Mapping[str, type] = {
    "server": ServerSection,
    "inference": InferenceSection,
    "training": TrainingSection,
    "teacher": TeacherSection,
    "storage": StorageSection,
    "data": DataSection,
    "evaluation": EvaluationSection,
    "observability": ObservabilitySection,
}

"""Typed section dataclasses for ``ServiceSettings``.

Each frozen dataclass names the ``ServiceSettings`` fields of one domain and owns
the validation invariants for those fields. ``ServiceSettings`` alone declares
their defaults, public paths and help; ``SettingsSection.from_values`` copies the
values, so a new setting needs its declaration there and its name and type here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Self
from urllib.parse import urlsplit

from reef.artifact.backend import ArtifactBackend
from reef.artifact.sources import ArtifactSourceReader
from reef.control.recipe.sources import RECIPE_SOURCES, RecipeSources
from reef.control.scenario.admission import ScenarioAdmission, ScenarioLimits
from reef.evaluation.service.policy import ON_STOP_CHOICES, check_finish_timeout
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.trials import TrialObserver
from reef.execution.sandbox.task_environment import checked_task_environment
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings
from reef.storage.data.segments import SegmentStore
from reef.storage.data.tasks import TaskFileStore
from reef.storage.sql.setup import postgres_url, validate_postgres_schema


@dataclass(frozen=True, slots=True)
class SettingsSection:
    """A validated view of the ``ServiceSettings`` fields that a subclass names."""

    @classmethod
    def from_values(cls, values: Mapping[str, Any]) -> Self:
        """Build the section from ``values``, which has a value for each of its fields and may have others."""
        return cls(**{item.name: values[item.name] for item in fields(cls)})


@dataclass(frozen=True, slots=True)
class ServerSection(SettingsSection):
    """HTTP bind, authentication, routing, recipe run, and scenario-limit fields of ``ServiceSettings``.

    Values: matches the ``reef.*`` fields of ``ServiceSettings`` plus
    ``routing_deployment``. ``routing_manifest`` is None or a non-empty path.
    ``scenario_idle_unload_s`` is None or positive. ``max_loaded_scenarios`` and
    ``max_scenarios`` satisfy ``ScenarioLimits`` and cannot be set together with
    ``scenario_admission``. ``recipe_api_url`` is None or an absolute HTTP(S) URL.
    ``recipe_harbor`` is a non-empty program name.
    """

    host: str
    port: int
    tokens: tuple[str, ...]
    allow_unauthenticated: bool
    served_url: str | None
    console_origins: tuple[str, ...]
    allowed_hosts: tuple[str, ...]
    routing_manifest: str | None
    routing_deployment: RoutingDeploymentSettings
    recipe_sources: str | Mapping[str, Any] | None
    recipe_api_url: str | None
    recipe_harbor: str
    allow_implicit_scenario_creation: bool
    scenario_idle_unload_s: float | None
    max_loaded_scenarios: int | None
    max_scenarios: int | None
    scenario_admission: str | Mapping[str, Any] | None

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
class InferenceSection(SettingsSection):
    """Inference backend, engine, upstream, retry, and runtime fields of ``ServiceSettings``.

    Values: matches the ``inference.*`` fields of ``ServiceSettings`` plus
    ``inference_runtime``. ``inference_connection_limit`` is None or a positive
    integer (not bool). ``inference_max_loaded_adapters`` is None or a positive
    integer (not bool). ``inference_prefix_sharing`` is None or bool, and
    ``inference_record_token_ids`` a bool. ``inference_serving``
    is None or a non-empty string. ``inference_serving_config`` is a mapping.
    """

    inference_url: str | None
    inference_backend: str | None
    tensor_parallel_size: int | None
    inference_num_gpus: int | None
    inference_options: Mapping[str, Any]
    inference_profiles: Mapping[str, Any]
    inference_remote: Mapping[str, Any]
    inference_serving: str | None
    inference_serving_config: Mapping[str, Any]
    inference_max_loaded_adapters: int | None
    inference_prefix_sharing: bool | None
    upstream_url: str | None
    upstream_api_key: str | None
    upstream_api: str
    upstream_apis: tuple[str, ...]
    inference_timeout_s: float
    inference_models: Mapping[str, Any]
    inference_record_token_ids: bool
    inference_connection_limit: int | None
    inference_handler_factory: str | None
    inference_handler_config: Mapping[str, Any]
    inference_retry_initial_s: float
    inference_retry_max_s: float
    inference_retry_timeout_s: float
    inference_runtime: Mapping[str, Any] | None

    def __post_init__(self) -> None:
        connection_limit = self.inference_connection_limit
        if connection_limit is not None and (
            isinstance(connection_limit, bool) or not isinstance(connection_limit, int) or connection_limit < 1
        ):
            raise ValueError("inference.connection-limit must be a positive integer")
        adapters = self.inference_max_loaded_adapters
        if adapters is not None and (isinstance(adapters, bool) or not isinstance(adapters, int) or adapters <= 0):
            raise ValueError("inference.max-loaded-adapters must be a positive int")
        if self.inference_prefix_sharing is not None and not isinstance(self.inference_prefix_sharing, bool):
            raise ValueError("inference.prefix-sharing must be true or false")
        if not isinstance(self.inference_record_token_ids, bool):
            raise ValueError("inference.record-token-ids must be true or false")
        if self.inference_serving is not None and (
            not isinstance(self.inference_serving, str) or not self.inference_serving.strip()
        ):
            raise ValueError("inference.serving must be a non-empty string")
        if not isinstance(self.inference_serving_config, Mapping):
            raise ValueError("inference.serving-config must be an object")


@dataclass(frozen=True, slots=True)
class TrainingSection(SettingsSection):
    """Training backend, Ray, model path, and executor fields of ``ServiceSettings``.

    Values: matches the ``training.*`` fields of ``ServiceSettings`` plus
    ``model_path`` and ``execution_config``. ``training_max_jobs`` is a positive
    integer (not bool). ``execution_config`` is a mapping whose keys are a subset
    of ``{"execution", "executors"}``.
    """

    ray_address: str | None
    ray_namespace: str
    training_backend: str | None
    training_ready_timeout: int
    training_backend_options: Mapping[str, Any]
    train_timeout_s: float | None
    training_max_jobs: int
    training_settings: Mapping[str, Any]
    model_path: str | None
    execution_config: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.execution_config, Mapping):
            raise ValueError("ServiceSettings.execution_config must be a mapping")
        unknown_execution_keys = set(self.execution_config) - {"execution", "executors"}
        if unknown_execution_keys:
            raise ValueError(
                "ServiceSettings.execution_config holds only the execution and executors sections, got "
                + ", ".join(sorted(map(str, unknown_execution_keys)))
            )
        max_jobs = self.training_max_jobs
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs < 1:
            raise ValueError("training.max-jobs must be a positive integer")


@dataclass(frozen=True, slots=True)
class TeacherSection(SettingsSection):
    """Frozen SGLang teacher-engine fields of ``ServiceSettings``.

    Values: matches the ``teacher.*`` fields of ``ServiceSettings``.
    """

    teacher_model_path: str | None
    teacher_num_gpus: int
    teacher_port: int
    teacher_timeout: float
    teacher_options: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class StorageSection(SettingsSection):
    """Artifact, record, data, coordination, segment, and task-file storage fields of ``ServiceSettings``.

    Values: matches the ``storage.*`` fields of ``ServiceSettings``. Backend
    selections, PostgreSQL URLs/schemas, retention bounds, worker counts, and
    plugin references satisfy the same constraints as ``ServiceSettings``.
    """

    artifact_backend: str | Mapping[str, Any]
    artifact_repository: str
    artifact_work_dir: str
    artifact_cache_dir: str
    artifact_sources: tuple[str | Mapping[str, Any], ...]
    agent_record_dir: str
    record_backend: str
    data_store: str | None
    data_database_url: str | None
    data_database_schema: str
    coordination_backend: str | None
    work_max_attempts: int
    work_retention_s: float
    job_directory_ttl_s: float
    job_data_writers: int
    task_file_backend: str | Mapping[str, Any]
    segment_backend: str | Mapping[str, Any] | None
    task_file_dir: str
    record_database_url: str | None
    record_database_schema: str
    agent_record_retention_max_bytes: int

    def __post_init__(self) -> None:
        retained_bytes = self.agent_record_retention_max_bytes
        if isinstance(retained_bytes, bool) or not isinstance(retained_bytes, int) or retained_bytes < 1:
            raise ValueError("storage.agent-record-retention-max-bytes must be a positive integer")
        self.check_artifacts()
        if self.record_backend not in ("sqlite", "postgres"):
            raise ValueError("storage.record-backend must be sqlite or postgres")
        self.check_work_limits()
        if self.coordination_backend not in (None, "sqlite", "postgres"):
            raise ValueError("storage.coordination-backend must be sqlite or postgres")
        if self.data_store not in (None, "sqlite", "postgres"):
            raise ValueError("storage.data-store must be sqlite or postgres")
        self.check_data_database()
        self.check_file_backends()
        self.check_record_database()

    def check_artifacts(self) -> None:
        """Check the artifact backend and the artifact source readers."""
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

    def check_work_limits(self) -> None:
        """Check the attempt, retention, and writer limits of the work queue."""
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

    def check_data_database(self) -> None:
        """Check that the data database fields match the selected data store."""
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

    def check_file_backends(self) -> None:
        """Check the segment and task-file backends."""
        if self.segment_backend not in (None, "local"):
            if isinstance(self.segment_backend, str) and ":" not in self.segment_backend:
                raise ValueError("storage.segment-backend must be local or 'package.module:ClassName'")
            SegmentStore.reference(self.segment_backend, setting="storage.segment-backend")
        if self.task_file_backend != "local":
            if isinstance(self.task_file_backend, str) and ":" not in self.task_file_backend:
                raise ValueError("storage.task-file-backend must be local or 'package.module:ClassName'")
            TaskFileStore.reference(self.task_file_backend, setting="storage.task-file-backend")

    def check_record_database(self) -> None:
        """Check that the record database fields match the record and coordination backends."""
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
class DataSection(SettingsSection):
    """Data-service and Harbor task-import fields of ``ServiceSettings``.

    Values: matches the ``data.*`` and ``task_import.*`` fields of
    ``ServiceSettings``. ``max_task_archive_bytes`` is a positive integer (not
    bool). ``task_import_manifest`` and ``task_import_tasks_root`` are either
    both None or both non-empty strings.
    """

    max_task_archive_bytes: int
    task_import_manifest: str | None
    task_import_tasks_root: str | None

    def __post_init__(self) -> None:
        archive_bytes = self.max_task_archive_bytes
        if isinstance(archive_bytes, bool) or not isinstance(archive_bytes, int) or archive_bytes < 1:
            raise ValueError("data.max-task-archive-bytes must be a positive integer")
        if (self.task_import_manifest is None) != (self.task_import_tasks_root is None):
            raise ValueError("task-import needs both manifest and tasks-root")
        if self.task_import_manifest == "" or self.task_import_tasks_root == "":
            raise ValueError("task-import.manifest and task-import.tasks-root must be non-empty paths")


@dataclass(frozen=True, slots=True)
class EvaluationSection(SettingsSection):
    """Evaluation-service and sandbox fields of ``ServiceSettings``.

    Values: matches the ``evaluation.*`` and ``sandbox.*`` fields of
    ``ServiceSettings``. ``task_sandbox_provider`` passes
    ``checked_task_environment``. ``harness_run_sandbox``,
    ``harness_agent_sandbox`` and ``recipe_round_sandbox`` are mappings (or None for
    the last two).
    ``evaluation_max_sandboxes`` is a positive integer (not bool).
    """

    evaluation_agent_host: str
    task_sandbox_provider: str
    harness_run_sandbox: Mapping[str, Any]
    harness_agent_sandbox: Mapping[str, Any] | None
    recipe_round_sandbox: Mapping[str, Any] | None
    evaluation_max_sandboxes: int
    evaluation_on_stop: str
    evaluation_finish_timeout_s: float | None
    evaluation_trial_observer: str | Mapping[str, Any] | None
    evaluation_task_template_builder: str | Mapping[str, Any] | None
    evaluation_require_prepared_templates: bool
    evaluation_pin_task_files: bool
    evaluation_require_pinned_inputs: bool

    def __post_init__(self) -> None:
        checked_task_environment(self.task_sandbox_provider, "sandbox.tasks.provider")
        for sandbox, name in (
            (self.harness_run_sandbox, "harness-runs"),
            (self.harness_agent_sandbox, "harness-agent"),
            (self.recipe_round_sandbox, "recipe-rounds"),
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
        if not isinstance(self.evaluation_require_pinned_inputs, bool):
            raise ValueError("evaluation.require-pinned-inputs must be true or false")
        if self.evaluation_task_template_builder is not None:
            TaskTemplateBuilder.referenced_class(
                TaskTemplateBuilder.reference(
                    self.evaluation_task_template_builder, setting="evaluation.task-template-builder"
                )
            )


@dataclass(frozen=True, slots=True)
class ObservabilitySection(SettingsSection):
    """Observability and harness pass-through fields of ``ServiceSettings``.

    Values: matches ``wandb_config``, ``tracing_config``, ``harness_inference_url`` and
    ``harness_settings`` of ``ServiceSettings``.
    """

    wandb_config: Mapping[str, Any]
    tracing_config: Mapping[str, Any]
    harness_inference_url: str | None
    harness_settings: Mapping[str, Any] | None


SERVICE_SECTION_TYPES: Mapping[str, type[SettingsSection]] = {
    "server": ServerSection,
    "inference": InferenceSection,
    "training": TrainingSection,
    "teacher": TeacherSection,
    "storage": StorageSection,
    "data": DataSection,
    "evaluation": EvaluationSection,
    "observability": ObservabilitySection,
}

"""The names of ``reef.core`` for code outside Reef that uses Reef's shared values, errors, settings and HTTP setup.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.config import ConfiguredFactory, Settings, config_metadata, config_option
from reef.core.errors import (
    INFERENCE_ABORT_ERROR,
    CommitPendingError,
    ConfigError,
    DeployConfigError,
    InferenceUnavailableError,
    InternalError,
    MissingResourceError,
    RequestStatusError,
    ResourceConflictError,
    RuntimeConfigError,
    ScenarioCapacityFullError,
    ScenarioDeletedError,
    ScenarioLimitReachedError,
    ScenarioNotFoundError,
    ServiceUnavailableError,
    TrainingStartRefusedError,
    UpstreamLimit,
    UpstreamStatusError,
)
from reef.core.evaluation.calls import EvaluationCallTotals
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import ArtifactKind, PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.http.auth import add_signed_download, is_signed_download, signed_download_url
from reef.core.http.web import service_application
from reef.core.messages import Message
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference, PluginSettings
from reef.core.records_types import RecordLoss
from reef.core.serving import ServedArtifact
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.tasks.harbor import (
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    primary_reward,
    read_harbor_task,
    task_instruction,
    write_harbor_task,
)
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.trajectory.index import RecordLink
from reef.core.weight_layout import ArtifactFormat, WeightFiles
from reef.core.work.data import check_owner
from reef.core.work.images import PreparedImage
from reef.core.work.jobs import JobLoader, JobPayload, JobRequestSummary, JobSource
from reef.core.work.queue import NewWork, WorkItem, WorkLogLine

__all__ = [
    "INFERENCE_ABORT_ERROR",
    "SCENARIO_METADATA_KEY",
    "ArtifactEvaluationRequest",
    "ArtifactFormat",
    "ArtifactKind",
    "ArtifactSelection",
    "CommitPendingError",
    "ComponentEntry",
    "ConfigError",
    "ConfiguredFactory",
    "ConfiguredPlugin",
    "DeployConfigError",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "HarborTask",
    "HarborTaskConflictError",
    "HarborTaskError",
    "InferenceUnavailableError",
    "InternalError",
    "JobLoader",
    "JobPayload",
    "JobRequestSummary",
    "JobSource",
    "JobStatus",
    "Message",
    "MissingResourceError",
    "NewWork",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "PluginSettings",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "PreparedImage",
    "RecordLink",
    "RecordLoss",
    "RequestStatusError",
    "ResourceConflictError",
    "RootSource",
    "RuntimeConfigError",
    "SavedCheckpoint",
    "ScenarioCapacityFullError",
    "ScenarioDeletedError",
    "ScenarioLimitReachedError",
    "ScenarioNotFoundError",
    "ServedArtifact",
    "ServiceUnavailableError",
    "ServingConfig",
    "Settings",
    "SnapshotComponents",
    "SnapshotRef",
    "TrainingStartRefusedError",
    "UpstreamLimit",
    "UpstreamStatusError",
    "WeightFiles",
    "WorkItem",
    "WorkLogLine",
    "add_signed_download",
    "check_owner",
    "config_metadata",
    "config_option",
    "is_signed_download",
    "primary_reward",
    "read_harbor_task",
    "service_application",
    "signed_download_url",
    "task_instruction",
    "write_harbor_task",
]

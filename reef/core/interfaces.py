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
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary, EvaluationCallTotals
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import ArtifactKind, PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.http.auth import (
    EVALUATION_ROUTES,
    PAGE_ROUTES,
    add_signed_download,
    is_signed_download,
    signed_download_url,
)
from reef.core.http.web import service_application
from reef.core.http.wire import HeaderError, RequestHeaders
from reef.core.messages import Message
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference, PluginSettings
from reef.core.records_types import RecordLoss
from reef.core.reports.grid_rollout import GridRolloutReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.serving import ServedArtifact
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.tasks.harbor import (
    RESERVED_CONFIG_KEYS,
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    primary_reward,
    read_harbor_task,
    task_instruction,
    write_harbor_task,
)
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.atif import CONVERSATION_FIELDS, atif_messages, exchange_messages, make_trajectory
from reef.core.trajectory.index import RecordLink, trajectory_calls
from reef.core.trajectory.payloads import atif_agent, payload_provider
from reef.core.trajectory.rendering import (
    TeacherRequest,
    TokenizerChatTemplate,
    flatten_content,
    normalize_tool_call,
    recorded_template_arguments,
    rendered_job_data,
    trained_turns,
    trajectory_tools,
)
from reef.core.values import deep_merge
from reef.core.weight_layout import ArtifactFormat, WeightFiles
from reef.core.work.data import (
    DATA_EXPORT_KIND,
    DATA_EXPORT_KIND_CONTRACT,
    DATA_QUEUE,
    DataExportRequest,
    ItemCount,
    check_owner,
)
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_CONTRACT,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    RolloutResult,
    rollout_of,
)
from reef.core.work.harness import CONTEXT_WINDOW_ENV, MAX_OUTPUT_TOKENS_ENV
from reef.core.work.images import PreparedImage
from reef.core.work.inference import ScenarioModel, StartupReport
from reef.core.work.jobs import JobLoader, JobPayload, JobRequestSummary, JobSource
from reef.core.work.queue import NewWork, WorkItem, WorkLogLine
from reef.core.work.samples import SampleWork, SetToMake

__all__ = [
    "CONTEXT_WINDOW_ENV",
    "CONVERSATION_FIELDS",
    "DATA_EXPORT_KIND",
    "DATA_EXPORT_KIND_CONTRACT",
    "DATA_QUEUE",
    "EVALUATIONS_CONTRACT",
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND_CONTRACT",
    "EVALUATION_ROUTES",
    "INFERENCE_ABORT_ERROR",
    "MAX_OUTPUT_TOKENS_ENV",
    "PAGE_ROUTES",
    "RESERVED_CONFIG_KEYS",
    "SCENARIO_METADATA_KEY",
    "TASK_TEMPLATE_KIND",
    "ArtifactEvaluationRequest",
    "ArtifactFormat",
    "ArtifactKind",
    "ArtifactSelection",
    "CommitPendingError",
    "ComponentEntry",
    "ConfigError",
    "ConfiguredFactory",
    "ConfiguredPlugin",
    "DataExportRequest",
    "DeployConfigError",
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "EvaluationRollout",
    "GridRolloutReport",
    "HarborTask",
    "HarborTaskConflictError",
    "HarborTaskError",
    "HeaderError",
    "InferenceUnavailableError",
    "InternalError",
    "ItemCount",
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
    "RequestHeaders",
    "RequestStatusError",
    "ResourceConflictError",
    "RolloutResult",
    "RootSource",
    "RuntimeConfigError",
    "SampleWork",
    "SavedCheckpoint",
    "ScenarioCapacityFullError",
    "ScenarioDeletedError",
    "ScenarioLimitReachedError",
    "ScenarioModel",
    "ScenarioNotFoundError",
    "ScoredRolloutReport",
    "ServedArtifact",
    "ServiceUnavailableError",
    "ServingConfig",
    "SetToMake",
    "Settings",
    "SnapshotComponents",
    "SnapshotRef",
    "StartupReport",
    "TeacherContextReport",
    "TeacherRequest",
    "TokenizerChatTemplate",
    "TrainingRequest",
    "TrainingStartRefusedError",
    "UpstreamLimit",
    "UpstreamStatusError",
    "WeightFiles",
    "WorkItem",
    "WorkLogLine",
    "add_signed_download",
    "atif_agent",
    "atif_messages",
    "check_owner",
    "config_metadata",
    "config_option",
    "deep_merge",
    "exchange_messages",
    "flatten_content",
    "is_signed_download",
    "make_trajectory",
    "normalize_tool_call",
    "payload_provider",
    "primary_reward",
    "read_harbor_task",
    "recorded_template_arguments",
    "rendered_job_data",
    "rollout_of",
    "service_application",
    "signed_download_url",
    "task_instruction",
    "trained_turns",
    "trajectory_calls",
    "trajectory_tools",
    "write_harbor_task",
]

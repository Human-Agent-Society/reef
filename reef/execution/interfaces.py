"""The names of ``reef.execution`` for code outside Reef that runs sandboxes, processes or queue workers.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.agentenv.attempts import SandboxAttempt, attempt_scope
from reef.execution.sandbox.agentenv.build import (
    BUILD_OUTPUT_TAIL_CHARS,
    BUILD_POLL_INTERVAL_S,
    DOCKERFILE_BUILD_VARIABLE,
    TRANSIENT_STATUSES,
    AgentEnvBuildError,
    AgentEnvTemplates,
    AliasConflictError,
    DockerfileBuild,
    TemplateBuildDeferredError,
    TemplateState,
    TransientBuildError,
    build_failure,
    dockerfile_build,
    dockerfile_sets_start_command,
    ensure_aenv_template,
)
from reef.execution.sandbox.agentenv.compose import (
    COMPOSE_FILE,
    COMPOSE_VARIABLE,
    ComposeStartError,
    ImageNotFoundError,
    TransientStartError,
    compose_mode,
    compose_project,
)
from reef.execution.sandbox.agentenv.images import (
    CAPACITY_ERROR_CODE,
    ColdSandbox,
    ColdSandboxError,
    PreparedImageHost,
    SandboxCreateError,
    create_sandbox,
    is_capacity_refusal,
    is_missing_snapshot,
    start_prepared_image,
)
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.e2b import (
    SANDBOX_MAX_TIMEOUT_S,
    E2BExecutor,
    E2BSession,
    KillOnTimeoutE2BEnvironment,
    build_task_template,
    ensure_template,
)
from reef.execution.sandbox.e2b.trial import TemplateNotPreparedError
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.process import (
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxCapacityError,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import SANDBOX_MARGIN_S, TUNNEL_PORT_BASE, remote_root
from reef.execution.sandbox.task_environment import HARBOR_E2B_ENVIRONMENT
from reef.execution.workers import (
    SERVICE_NAMES,
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    ServiceSet,
    ServiceWorker,
    ServiceWorkers,
    WorkerStoppedError,
)

__all__ = [
    "BUILD_OUTPUT_TAIL_CHARS",
    "BUILD_POLL_INTERVAL_S",
    "CAPACITY_ERROR_CODE",
    "COMPOSE_FILE",
    "COMPOSE_VARIABLE",
    "CURRENT_PROCESS_SCOPE",
    "DOCKERFILE_BUILD_VARIABLE",
    "HARBOR_E2B_ENVIRONMENT",
    "SANDBOX_MARGIN_S",
    "SANDBOX_MAX_TIMEOUT_S",
    "SERVICE_NAMES",
    "TRANSIENT_STATUSES",
    "TUNNEL_PORT_BASE",
    "AgentEnvBuildError",
    "AgentEnvTemplates",
    "AliasConflictError",
    "AttemptSandboxes",
    "ColdSandbox",
    "ColdSandboxError",
    "ComposeStartError",
    "DockerfileBuild",
    "E2BExecutor",
    "E2BSession",
    "HandoffRecordError",
    "ImageNotFoundError",
    "ItemAttemptFailedError",
    "ItemDeferredError",
    "ItemFailedError",
    "ItemHandedBackError",
    "KillOnTimeoutE2BEnvironment",
    "PreparedImageHost",
    "ProcessScope",
    "ProcessScopeClosedError",
    "ProgramLaunchError",
    "ProgramTimeoutError",
    "QueueWorker",
    "SandboxAttempt",
    "SandboxCapacityError",
    "SandboxCreateError",
    "SandboxHandoff",
    "SandboxRequestError",
    "SandboxUnavailableError",
    "ServiceSet",
    "ServiceWorker",
    "ServiceWorkers",
    "TaskImages",
    "TemplateBuildDeferredError",
    "TemplateNotPreparedError",
    "TemplateState",
    "TransientBuildError",
    "TransientStartError",
    "WorkerStoppedError",
    "attempt_scope",
    "build_failure",
    "build_task_template",
    "compose_mode",
    "compose_project",
    "create_sandbox",
    "dockerfile_build",
    "dockerfile_sets_start_command",
    "ensure_aenv_template",
    "ensure_template",
    "is_capacity_refusal",
    "is_missing_snapshot",
    "remote_executor",
    "remote_root",
    "start_prepared_image",
]

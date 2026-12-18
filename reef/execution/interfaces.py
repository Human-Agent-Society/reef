"""The names of ``reef.execution`` for code outside Reef that runs sandboxes, processes or queue workers.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.agentenv.attempts import SandboxAttempt, attempt_scope
from reef.execution.sandbox.agentenv.build import (
    AgentEnvBuildError,
    AgentEnvTemplates,
    AliasConflictError,
    DockerfileBuild,
    TemplateBuildDeferredError,
    TemplateState,
    TransientBuildError,
    dockerfile_build,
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
    ColdSandbox,
    ColdSandboxError,
    PreparedImageHost,
    SandboxCreateError,
    is_missing_snapshot,
    start_prepared_image,
)
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.process import (
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxCapacityError,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.task_environment import HARBOR_E2B_ENVIRONMENT
from reef.execution.workers import (
    SERVICE_NAMES,
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    ServiceWorker,
    WorkerStoppedError,
)

__all__ = [
    "COMPOSE_FILE",
    "COMPOSE_VARIABLE",
    "CURRENT_PROCESS_SCOPE",
    "HARBOR_E2B_ENVIRONMENT",
    "SERVICE_NAMES",
    "AgentEnvBuildError",
    "AgentEnvTemplates",
    "AliasConflictError",
    "AttemptSandboxes",
    "ColdSandbox",
    "ColdSandboxError",
    "ComposeStartError",
    "DockerfileBuild",
    "HandoffRecordError",
    "ImageNotFoundError",
    "ItemAttemptFailedError",
    "ItemDeferredError",
    "ItemFailedError",
    "ItemHandedBackError",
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
    "ServiceWorker",
    "TaskImages",
    "TemplateBuildDeferredError",
    "TemplateState",
    "TransientBuildError",
    "TransientStartError",
    "WorkerStoppedError",
    "attempt_scope",
    "compose_mode",
    "compose_project",
    "dockerfile_build",
    "ensure_aenv_template",
    "is_missing_snapshot",
    "remote_executor",
    "start_prepared_image",
]

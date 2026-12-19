"""The names of ``reef.execution`` for code outside Reef that runs sandboxes, processes or queue workers.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
"""

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope, ProcessScopeClosedError
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.e2b import (
    SANDBOX_MAX_TIMEOUT_S,
    E2BExecutor,
    E2BSession,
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
    SandboxCreateError,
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
    "CURRENT_PROCESS_SCOPE",
    "HARBOR_E2B_ENVIRONMENT",
    "SANDBOX_MARGIN_S",
    "SANDBOX_MAX_TIMEOUT_S",
    "SERVICE_NAMES",
    "TUNNEL_PORT_BASE",
    "AttemptSandboxes",
    "E2BExecutor",
    "E2BSession",
    "HandoffRecordError",
    "ItemAttemptFailedError",
    "ItemDeferredError",
    "ItemFailedError",
    "ItemHandedBackError",
    "ProcessScope",
    "ProcessScopeClosedError",
    "ProgramLaunchError",
    "ProgramTimeoutError",
    "QueueWorker",
    "SandboxCapacityError",
    "SandboxCreateError",
    "SandboxHandoff",
    "SandboxRequestError",
    "SandboxUnavailableError",
    "ServiceSet",
    "ServiceWorker",
    "ServiceWorkers",
    "TaskImages",
    "TemplateNotPreparedError",
    "WorkerStoppedError",
    "build_task_template",
    "ensure_template",
    "remote_executor",
    "remote_root",
]

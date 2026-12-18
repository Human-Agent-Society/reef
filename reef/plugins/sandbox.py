"""The sandboxes of a rollout: how a deployment tracks them and takes them over when a worker stops.

A rollout runs its agent and its task in sandboxes of a provider. ``SandboxHandoff`` lets a deployment follow the
sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them when the worker that ran the
attempt is gone.

The base classes of this kind: ``AttemptSandboxes``, ``SandboxHandoff``, ``PreparedImageHost``.
"""

from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.agentenv.build import (
    TRANSIENT_STATUSES,
    AgentEnvBuildError,
    AgentEnvTemplates,
    AliasConflictError,
    TemplateBuildDeferredError,
    TemplateState,
    TransientBuildError,
)
from reef.execution.sandbox.agentenv.images import (
    CAPACITY_ERROR_CODE,
    ColdSandbox,
    ColdSandboxError,
    PreparedImageHost,
    SandboxCreateError,
    is_capacity_refusal,
    is_missing_snapshot,
)
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.e2b import SANDBOX_MAX_TIMEOUT_S, E2BExecutor, E2BSession
from reef.execution.sandbox.e2b.trial import KillOnTimeoutE2BEnvironment
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.process import (
    ProgramLaunchError,
    SandboxCapacityError,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import SANDBOX_MARGIN_S, TUNNEL_PORT_BASE, remote_root

__all__ = [
    "CAPACITY_ERROR_CODE",
    "CURRENT_PROCESS_SCOPE",
    "SANDBOX_MARGIN_S",
    "SANDBOX_MAX_TIMEOUT_S",
    "TRANSIENT_STATUSES",
    "TUNNEL_PORT_BASE",
    "AgentEnvBuildError",
    "AgentEnvTemplates",
    "AliasConflictError",
    "AttemptSandboxes",
    "ColdSandbox",
    "ColdSandboxError",
    "E2BExecutor",
    "E2BSession",
    "HandoffRecordError",
    "KillOnTimeoutE2BEnvironment",
    "PreparedImageHost",
    "ProcessScope",
    "ProgramLaunchError",
    "SandboxCapacityError",
    "SandboxCreateError",
    "SandboxHandoff",
    "SandboxRequestError",
    "SandboxUnavailableError",
    "TemplateBuildDeferredError",
    "TemplateState",
    "TransientBuildError",
    "is_capacity_refusal",
    "is_missing_snapshot",
    "remote_executor",
    "remote_root",
]

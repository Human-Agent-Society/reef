"""The sandboxes of a rollout: how a deployment tracks them and takes them over when a worker stops.

A rollout runs its agent and its task in sandboxes of a provider. ``SandboxHandoff`` lets a deployment follow the
sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them when the worker that ran the
attempt is gone.

The base classes of this kind: ``AttemptSandboxes``, ``SandboxHandoff``, ``PreparedImageHost``.
"""

from reef.execution.sandbox.agentenv.build import (
    AgentEnvBuildError,
    AgentEnvTemplates,
    AliasConflictError,
    TemplateBuildDeferredError,
    TemplateState,
    TransientBuildError,
)
from reef.execution.sandbox.agentenv.images import ColdSandbox, ColdSandboxError, PreparedImageHost, SandboxCreateError
from reef.execution.sandbox.e2b.trial import KillOnTimeoutE2BEnvironment
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff

__all__ = [
    "AgentEnvBuildError",
    "AgentEnvTemplates",
    "AliasConflictError",
    "AttemptSandboxes",
    "ColdSandbox",
    "ColdSandboxError",
    "HandoffRecordError",
    "KillOnTimeoutE2BEnvironment",
    "PreparedImageHost",
    "SandboxCreateError",
    "SandboxHandoff",
    "TemplateBuildDeferredError",
    "TemplateState",
    "TransientBuildError",
]

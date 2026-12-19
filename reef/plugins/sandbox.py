"""The sandboxes of a rollout: how a deployment tracks them and takes them over when a worker stops.

A rollout runs its agent and its task in sandboxes of a provider. A trial of a Harbor task on E2B runs in an
``E2BTrialEnvironment``: a deployment on another E2B-compatible service subclasses it and overrides the methods that
its docstring names. ``SandboxHandoff`` lets a deployment follow the sandboxes of each attempt of a rollout
(``AttemptSandboxes``) and stop or recover them when the worker that ran the attempt is gone.

The base classes of this kind: ``AttemptSandboxes``, ``SandboxHandoff``.
"""

from reef.core.errors import InternalError
from reef.core.work.images import IMAGE_REFERENCE, PreparedImage
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.e2b import SANDBOX_MAX_TIMEOUT_S, E2BExecutor, E2BSession
from reef.execution.sandbox.e2b.trial import (
    CAPACITY_WAIT_SHARE,
    E2BTrialEnvironment,
    TemplateNotPreparedError,
    build_task_templates,
    dockerfile_with_copy_modes,
    task_environments,
    task_template_alias,
)
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.process import (
    SANDBOX_CAPACITY_ERRORS,
    ProgramLaunchError,
    SandboxCapacityError,
    SandboxCreateError,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import SANDBOX_MARGIN_S, TUNNEL_PORT_BASE, remote_root
from reef.execution.sandbox.task_environment import (
    E2B_TRIAL_ENVIRONMENT_VARIABLE,
    e2b_trial_environment,
    environment_config,
)

__all__ = [
    "CAPACITY_WAIT_SHARE",
    "CURRENT_PROCESS_SCOPE",
    "E2B_TRIAL_ENVIRONMENT_VARIABLE",
    "IMAGE_REFERENCE",
    "SANDBOX_CAPACITY_ERRORS",
    "SANDBOX_MARGIN_S",
    "SANDBOX_MAX_TIMEOUT_S",
    "TUNNEL_PORT_BASE",
    "AttemptSandboxes",
    "E2BExecutor",
    "E2BSession",
    "E2BTrialEnvironment",
    "HandoffRecordError",
    "InternalError",
    "PreparedImage",
    "ProcessScope",
    "ProgramLaunchError",
    "SandboxCapacityError",
    "SandboxCreateError",
    "SandboxHandoff",
    "SandboxRequestError",
    "SandboxUnavailableError",
    "TemplateNotPreparedError",
    "build_task_templates",
    "dockerfile_with_copy_modes",
    "e2b_trial_environment",
    "environment_config",
    "remote_executor",
    "remote_root",
    "task_environments",
    "task_template_alias",
]

"""The sandboxes of a run: the cloud provider that starts them, and their handoff when a worker stops.

A rollout runs its agent and its task in sandboxes of a provider. A trial of a Harbor task on E2B runs in an
``E2BTrialEnvironment``: a deployment on another E2B-compatible service subclasses it and overrides the methods that
its docstring names, and tags its sandboxes with ``trial_sandbox_metadata`` as the base class does. Its
``template_plan`` is the ``TemplatePlan`` of the environment: the alias, the resources and the source of its template,
for a plugin that prepares templates separately. It calls no provider, and it is valid while the task directory exists.
An environment with a prepared image builds nothing, and its plan says what a build would use. ``SandboxHandoff``
lets a deployment follow the sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them
when the worker that ran the attempt is gone.
The run of a harness job, or its coding agent, runs in the ``RemoteSession`` that ``RemoteExecutor.open`` starts.
``sandbox.harness-runs.provider`` and ``sandbox.harness-agent.provider`` name a ``RemoteExecutor`` class.
``sandbox.recipe-rounds.provider`` names one that sets ``limits_network``, and each recipe round then runs in a session
of its own. A session's
``launch`` runs the process in a jail: the command of ``protected_command`` for the result of ``remote_command``.
On E2B, the session is an ``E2BSession`` that ``E2BExecutor.open`` starts. A deployment on another E2B-compatible
service subclasses ``E2BExecutor`` and overrides the methods that ``open`` calls, in this order: ``sandbox_options``
for the extra arguments of ``Sandbox.create``, ``check_sandbox`` to refuse a new sandbox, and ``new_session`` to return
its own subclass of ``E2BSession``. Their docstrings give the rules.

The base classes of this kind: ``AttemptSandboxes``, ``SandboxHandoff``, ``RemoteExecutor``, ``RemoteSession``.
"""

from reef.core.errors import InternalError
from reef.core.work.images import IMAGE_REFERENCE, PreparedImage
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.config import remote_executor
from reef.execution.sandbox.e2b.executor import SANDBOX_MAX_TIMEOUT_S, E2BExecutor, E2BSession
from reef.execution.sandbox.e2b.trial import (
    CAPACITY_WAIT_SHARE,
    E2BTrialEnvironment,
    TemplateNotPreparedError,
    TemplatePlan,
    task_template_alias,
    trial_sandbox_metadata,
)
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.process import (
    SANDBOX_CAPACITY_ERRORS,
    ProcessOutcome,
    ProgramExecutor,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxCapacityError,
    SandboxCreateError,
    SandboxProgram,
    SandboxRequestError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import (
    SANDBOX_MARGIN_S,
    TUNNEL_PORT_BASE,
    PreflightState,
    RemoteExecutor,
    RemoteSession,
    protected_command,
    remote_command,
    remote_root,
)
from reef.execution.sandbox.task_environment import environment_config
from reef.execution.sandbox.trial_settings import E2B_TRIAL_ENVIRONMENT_VARIABLE, e2b_trial_environment
from reef.execution.sandbox.tunnel import RelayDestination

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
    "PreflightState",
    "PreparedImage",
    "ProcessOutcome",
    "ProcessScope",
    "ProgramExecutor",
    "ProgramLaunchError",
    "ProgramTimeoutError",
    "RelayDestination",
    "RemoteExecutor",
    "RemoteSession",
    "SandboxCapacityError",
    "SandboxCreateError",
    "SandboxHandoff",
    "SandboxProgram",
    "SandboxRequestError",
    "SandboxUnavailableError",
    "TemplateNotPreparedError",
    "TemplatePlan",
    "e2b_trial_environment",
    "environment_config",
    "protected_command",
    "remote_command",
    "remote_executor",
    "remote_root",
    "task_template_alias",
    "trial_sandbox_metadata",
]

"""E2B program execution and the Harbor environment for E2B trials.

The package resolves each public name on first access (``_EXPORT_MODULES``). So a deployment that selects the E2B
program executor does not import the Harbor trial environment. ``__init__.pyi`` declares the
types of the same names.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "SANDBOX_MAX_TIMEOUT_S": "reef.execution.sandbox.e2b.executor",
    "SANDBOX_RENEW_MARGIN_S": "reef.execution.sandbox.e2b.executor",
    "TRAFFIC_ACCESS_TOKEN_HEADER": "reef.execution.sandbox.e2b.executor",
    "E2BExecutor": "reef.execution.sandbox.e2b.executor",
    "E2BSession": "reef.execution.sandbox.e2b.executor",
    "SandboxKeeper": "reef.execution.sandbox.e2b.executor",
    "ensure_template": "reef.execution.sandbox.e2b.executor",
    "template_alias": "reef.execution.sandbox.e2b.executor",
    "CAPACITY_WAIT_SHARE": "reef.execution.sandbox.e2b.trial",
    "COPY_MODES_TEMPLATE_SUFFIX": "reef.execution.sandbox.e2b.trial",
    "SYSTEMD_TMP_CLEANUP_WAIT": "reef.execution.sandbox.e2b.trial",
    "SYSTEMD_TMP_CLEANUP_WAIT_SECONDS": "reef.execution.sandbox.e2b.trial",
    "VERIFIER_CAPACITY_FIRST_PAUSE_SECONDS": "reef.execution.sandbox.e2b.trial",
    "VERIFIER_CAPACITY_MAX_PAUSE_SECONDS": "reef.execution.sandbox.e2b.trial",
    "VERIFIER_SESSION_MARKER": "reef.execution.sandbox.e2b.trial",
    "E2BTrialEnvironment": "reef.execution.sandbox.e2b.trial",
    "KillOnTimeoutE2BEnvironment": "reef.execution.sandbox.e2b.trial",
    "TemplateNotPreparedError": "reef.execution.sandbox.e2b.trial",
    "build_task_template": "reef.execution.sandbox.e2b.trial",
    "dockerfile_with_copy_modes": "reef.execution.sandbox.e2b.trial",
    "task_template_alias": "reef.execution.sandbox.e2b.trial",
}


# These module attributes were available through the package before exports became lazy.
_SUBMODULES = {
    "executor": "reef.execution.sandbox.e2b.executor",
    "trial": "reef.execution.sandbox.e2b.trial",
}


def __getattr__(name: str) -> object:
    """Resolve a public name on first access and retain the original object, which a caller can replace."""
    if name in _SUBMODULES:
        value = import_module(_SUBMODULES[name])
    elif name in _EXPORT_MODULES:
        value = vars(import_module(_EXPORT_MODULES[name]))[name]
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(_EXPORT_MODULES, _SUBMODULES))


__all__ = [
    "COPY_MODES_TEMPLATE_SUFFIX",
    "TRAFFIC_ACCESS_TOKEN_HEADER",
    "E2BExecutor",
    "E2BSession",
    "E2BTrialEnvironment",
    "KillOnTimeoutE2BEnvironment",
    "SandboxKeeper",
    "TemplateNotPreparedError",
    "build_task_template",
    "dockerfile_with_copy_modes",
    "ensure_template",
    "task_template_alias",
    "template_alias",
]

"""Trial lifetime, ownership and E2B class selection shared by Harbor config and provider code.

Reading the environment override never imports a provider SDK or runs a cleanup sweep.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Reef's maximum lifetime of an E2B or Modal sandbox, in seconds; a lifetime Reef computes is never longer.
SANDBOX_LIFETIME_MAX_S = 24 * 60 * 60
#: E2B trial environment stored in Harbor configurations. It deletes the sandbox at its timeout.
HARBOR_E2B_ENVIRONMENT = "reef.execution.sandbox.e2b.trial:E2BTrialEnvironment"
#: The variable that names the E2B trial environment of a process, as ``module:Class``, in place of
#: ``HARBOR_E2B_ENVIRONMENT`` (``e2b_trial_environment``).
E2B_TRIAL_ENVIRONMENT_VARIABLE = "REEF_E2B_TRIAL_ENVIRONMENT"
#: The deployment owner inherited by Harbor trial processes.
TRIAL_OWNER_ENV = "REEF_TRIAL_SANDBOX_OWNER"


def e2b_trial_environment(environ: Mapping[str, str]) -> str:
    """The ``import_path`` of the environment class of an ``e2b`` trial of a process with the environment ``environ``.

    ``E2B_TRIAL_ENVIRONMENT_VARIABLE`` names the class as ``module:Class`` when it is set and not empty. Else the
    class is ``HARBOR_E2B_ENVIRONMENT``. A deployment on an E2B-compatible service sets the variable to its subclass
    of ``E2BTrialEnvironment`` in each process that makes trial configs or builds templates: a service of Reef, a
    training process, and a process that generates tasks. The class must import in each process that runs a trial.
    Raise ``ValueError``, which names the variable, for a value that is not ``module:Class``.
    """
    value = environ.get(E2B_TRIAL_ENVIRONMENT_VARIABLE, "").strip()
    if not value:
        return HARBOR_E2B_ENVIRONMENT
    module, separator, name = value.partition(":")
    if not separator or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError(f"{E2B_TRIAL_ENVIRONMENT_VARIABLE} must be 'package.module:ClassName', not {value!r}")
    return value

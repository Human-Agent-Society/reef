"""The training backend of a weight-training deployment, as app assembly reads it."""

from __future__ import annotations

from reef.core.errors import DeployConfigError
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import resolve_plugin_class
from reef.train.deployment import TrainingDeployment

#: The bundled training backends, as references so that reading the table imports no training dependency.
BUILTIN_DEPLOYMENTS = {
    "slime": "reef.train.slime_backend.launch:SlimeDeployment",
    "tinker": "reef.train.tinker_backend.launch:TinkerDeployment",
    "spindle_full": "reef.train.spindle_backend.launch:SpindleFullDeployment",
}


def training_deployment_for(name: str | None) -> TrainingDeployment:
    """The deployment definition of the ``training.backend`` value ``name`` (default ``slime``).

    ``name`` is a bundled backend, an installed ``reef.training_backends`` entry point, or a
    ``package.module:ClassName`` reference; each names a ``TrainingDeployment`` class, made with no arguments.
    Raise ``DeployConfigError`` for another name.
    """
    try:
        deployment_class = resolve_plugin_class(
            name or "slime",
            builtins=BUILTIN_DEPLOYMENTS,
            entry_point_group="reef.training_backends",
            base=TrainingDeployment,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
            setting="training backend",
        )
    except PluginConfigError as exc:
        raise DeployConfigError(str(exc)) from exc
    return deployment_class()

"""A task generator: what makes new tasks for a scenario and learns from their results.

The generated-task stage asks a ``TaskGenerator`` for the tasks of each generation, validates each one, and gives the
generator the results of the agent on them. The generator keeps its state in the ``GeneratorState`` that the stage
gives it. A recipe file names the generator in the config of its samples class.

The base classes of this kind: ``TaskGenerator``, ``GeneratorState``.
"""

from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.core.tasks.harbor import HarborTask, HarborTaskConflictError, HarborTaskError
from reef.samples.generated_tasks.generator import (
    FailedTask,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)

__all__ = [
    "FailedTask",
    "GeneratorState",
    "HarborTask",
    "HarborTaskConflictError",
    "HarborTaskError",
    "HeldOutTask",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "RejectedTask",
    "RolledOutTask",
    "TaskGenerator",
    "TaskValidationResult",
]

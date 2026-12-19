"""A task generator: what makes new tasks for a scenario and learns from their results.

The generated-task stage asks a ``TaskGenerator`` for the tasks of each generation, validates each one, and gives the
generator the results of the agent on them. The generator keeps its state in the ``GeneratorState`` that the stage
gives it. A recipe file names the generator in the config of its samples class.

The base classes of this kind: ``TaskGenerator``, ``GeneratorState``.
"""

from reef.core.plugins import Plugin, PluginConfigError, PluginReference
from reef.core.tasks.harbor import (
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    read_harbor_task,
    task_instruction,
    write_harbor_task,
)
from reef.samples.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generator.harbor import OracleUnavailableError, oracle_check
from reef.samples.generator.terminus import VerifiedTerminus2


__all__ = [
    "FailedTask",
    "GeneratedTaskResult",
    "GeneratorState",
    "HarborTask",
    "HarborTaskConflictError",
    "HarborTaskError",
    "HeldOutTask",
    "OracleUnavailableError",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "RejectedTask",
    "RolledOutTask",
    "TaskGenerator",
    "TaskValidationResult",
    "VerifiedTerminus2",
    "oracle_check",
    "read_harbor_task",
    "task_instruction",
    "write_harbor_task",
]

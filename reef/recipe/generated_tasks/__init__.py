"""The built-in generated-task recipe: train the served model on the tasks that a task generator makes.

The deployment configures the two stages in its ``pipeline`` section, and
names the generator (:class:`reef.samples.generated_tasks.TaskGenerator`) in
``recipe.samples.generator``. The recipe does not depend on the
generator's method:

- ``recipe``: ``GeneratedTaskRecipe``, the class of each step of the loop. The deployment names the objective in the
  recipe's ``job_parameters``, as a dotted reference to a method that it provides.
- ``jobs``: control. ``GeneratedTaskJobData`` makes task jobs of the generated tasks, which the
  training component rolls out on its own sampler.

The samples class, ``GeneratedTaskSamples``, runs in the samples service and lives in
``reef.samples.generated_tasks`` with the generator contract, the generation runner, the
training pool and the task results. The modules ``generator``, ``samples``, ``generation``,
``results``, ``training``, ``pool`` and ``stages`` of this package keep their old paths importable.
"""

from reef.recipe.generated_tasks.jobs import GeneratedTaskJobData
from reef.recipe.generated_tasks.recipe import GeneratedTaskRecipe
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
from reef.samples.generated_tasks.samples import (
    GeneratedTaskSamples,
    GeneratedTaskSettings,
    GeneratedTaskStage,
    StoredGeneratorState,
)

__all__ = [
    "FailedTask",
    "GeneratedTaskJobData",
    "GeneratedTaskRecipe",
    "GeneratedTaskResult",
    "GeneratedTaskSamples",
    "GeneratedTaskSettings",
    "GeneratedTaskStage",
    "GeneratorState",
    "HeldOutTask",
    "RejectedTask",
    "RolledOutTask",
    "StoredGeneratorState",
    "TaskGenerator",
    "TaskValidationResult",
]

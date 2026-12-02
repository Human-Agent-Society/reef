"""The built-in generated-task recipe: train the served model on the tasks that a task generator makes.

The deployment configures the two stages in its ``pipeline`` section, and
names the generator (:class:`reef.recipe.generated_tasks.TaskGenerator`) in
``recipe.samples.generator``. The recipe does not depend on the
generator's method:

- ``generator``: the contract of the task generator: ``TaskGenerator``, its
  durable state ``GeneratorState``,
  ``TaskValidationResult`` and ``GeneratedTaskResult``, one of
  ``RejectedTask``, ``HeldOutTask``, ``RolledOutTask`` and ``FailedTask``. The request,
  ``TaskGenerationRequest``, is the generator's
  (``reef.samples.generator.inputs``).
- ``samples``: the samples service. ``GeneratedTaskSamples`` is the samples class and
  ``GeneratedTaskSettings`` its config; its stage ``GeneratedTaskStage`` holds the source
  sessions, starts each task-generation round when it is due, and hands the saved train tasks
  to the sample store.
  ``StoredGeneratorState`` is the generator's state in the scenario's task store.
- ``generation``: the samples service, on the stage's worker. ``GenerationRunner`` owns
  generation, validation, task publication and result delivery. The module also holds the generation jobs and
  the lookups of the generations in the task store.
- ``jobs``: control. ``GeneratedTaskJobData`` makes task jobs of the generated tasks, which the
  training component rolls out on its own sampler.
- ``stages``: the old path of these classes, which stays importable.
- ``results``: each train task's first rollout result and the generations
  delivered to the generator, kept in the task store's documents.
- ``training``: how the stage trains its train tasks (``TaskTraining``): once
  each (``SingleUseTraining``), or again from a training pool, and the task
  samples that both read.
- ``pool``: the training pool (``TrainingPool``), with ``pool_capacity``: each
  use of a train task, the pool reviews, and the tasks that a review retired,
  kept in the same documents.
- ``recipe``: ``GeneratedTaskRecipe``, the class of each step of the loop. The deployment names the objective in the
  recipe's ``job_parameters``, as a dotted reference to a method that it provides.

The generator (``reef.samples.generator``) writes and checks the tasks; the training component
runs their training rollouts.
"""

from reef.recipe.generated_tasks.generator import (
    FailedTask,
    GeneratedTaskResult,
    GeneratorState,
    HeldOutTask,
    RejectedTask,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.recipe.generated_tasks.jobs import GeneratedTaskJobData
from reef.recipe.generated_tasks.recipe import GeneratedTaskRecipe
from reef.recipe.generated_tasks.samples import (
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

"""Generated tasks: the samples class of a recipe that trains on the tasks that a generator makes.

A recipe file mounts the method: ``GeneratedTaskSamples`` and the jobs class
``reef.train.jobs.generated_tasks.GeneratedTaskJobData`` in its pipeline. This package is the part that the samples
service runs:

- ``generator``: the contract of the task generator: ``TaskGenerator``, its
  durable state ``GeneratorState``,
  ``TaskValidationResult`` and ``GeneratedTaskResult``, one of
  ``RejectedTask``, ``HeldOutTask``, ``RolledOutTask`` and ``FailedTask``. The request,
  ``TaskGenerationRequest``, is the generator's
  (``reef.samples.generator.inputs``).
- ``samples``: ``GeneratedTaskSamples`` is the samples class and
  ``GeneratedTaskSettings`` its config; its stage ``GeneratedTaskStage`` holds the source
  sessions, starts each task-generation round when it is due, and hands the saved train tasks
  to the sample store.
  ``StoredGeneratorState`` is the generator's state in the scenario's task store.
- ``generation``: ``GenerationRunner`` owns generation, validation, task publication and result delivery; the
  samples service runs it, or control in a process without that service. The module also holds the generation
  jobs with their JSON forms, ``LaterGenerations``, where the stage keeps its jobs for control to run, and the
  lookups of the generations in the task store.
- ``results``: each train task's first rollout result and the generations
  delivered to the generator, kept in the task store's documents.
- ``training``: how the stage trains its train tasks (``TaskTraining``): once
  each (``SingleUseTraining``), or again from a training pool, and the task
  samples that both read.
- ``pool``: the training pool (``TrainingPool``), with ``pool_capacity``: each
  use of a train task, the pool reviews, and the tasks that a review retired,
  kept in the same documents.

The generator process (``reef.samples.generator``) writes and checks the tasks; the training component
runs their training rollouts.
"""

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
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskStage
from reef.samples.generated_tasks.settings import GeneratedTaskSettings, StoredGeneratorState

__all__ = [
    "FailedTask",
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

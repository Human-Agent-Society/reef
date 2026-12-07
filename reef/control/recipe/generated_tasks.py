"""The built-in generated-task recipe: train the served model on the tasks that a task generator makes.

A deployment selects the recipe as ``reef.control.recipe.generated_tasks:GeneratedTaskRecipe``, configures its two stages
in the ``pipeline`` section, and names the generator (:class:`reef.samples.generated_tasks.TaskGenerator`) in
``recipe.samples.generator``. The recipe does not depend on the generator's method. Follow one round of task
generation to one job in this order:

1. ``reef.samples.generated_tasks.samples`` — the stage holds the source sessions, starts each round when it is
   due, and hands the saved train tasks to the pipeline.
2. ``reef.samples.generated_tasks.generation`` — one generation on the stage's worker: the generator writes the
   tasks, and the worker validates and publishes them.
3. ``reef.train.jobs.generated_tasks`` — the tasks of the next job become one task job's data.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.activation import AlwaysActivate
from reef.samples.generated_tasks.samples import GeneratedTaskSamples
from reef.train.jobs.generated_tasks import GeneratedTaskJobData


@dataclass(frozen=True, kw_only=True)
class GeneratedTaskRecipe(WeightTrainingRecipe):
    """Train on generated tasks, with the objective that the deployment provides.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``generated-tasks``.
    Purpose: a deployment selects it as ``reef.control.recipe.generated_tasks:GeneratedTaskRecipe``.

    The recipe names the report type and no algorithm. Its stages are
    ``GeneratedTaskSamples`` and ``GeneratedTaskJobData``; the deployment's
    ``pipeline`` section gives their config: the rounds, their pace, the source
    sessions, the task generator, and the generator in
    ``samples``, and the tasks of one job in ``jobs``. Without
    ``rounds``, no round runs, and the recipe trains only the train tasks that
    earlier generations saved. Each job is a task job: the
    training component rolls its tasks out, as ``recipe.config.job_parameters``
    says in the backend's own shape: ``objective``, a dotted reference to a method
    that the deployment provides, and the rollouts (``rollout`` on Tinker, ``harbor``
    on Slime). The recipe requires both: the deployment's training component checks them
    (``reef.control.scenario.live_objects.check_recipe_objects``).

    Enabled rounds save each task and its train/eval split in the scenario's task store before their rollouts run.
    Eval tasks stay in the store without rollouts or training feedback.
    """

    name: str = "generated-tasks"
    trains_task_jobs = True

    # control: what a report holds. A scored report is what a source session ends with. The recipe trains on no
    # report.
    report = ScoredRolloutReport
    # samples: where the samples come from. GeneratedTaskSamples starts each round of task generation and hands
    # each saved train task to the pipeline as a task sample. It makes no sample from a report.
    samples = GeneratedTaskSamples
    # samples, the data of one job: GeneratedTaskJobData holds the tasks of the next job as they come.
    jobs = GeneratedTaskJobData
    # training: the recipe names no algorithm. The deployment names the objective and the rollouts in
    # recipe.config.job_parameters, and the training service rolls the tasks out and trains on their rollouts.
    algorithm = None
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

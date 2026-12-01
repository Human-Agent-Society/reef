"""The generated-task recipe: train on the tasks that the deployment's task generator makes.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one round of task generation to one job:

1. ``samples.py`` — the stage holds the source sessions, starts each round when it is due, and hands the saved
   train tasks to the pipeline.
2. ``generation.py`` — one generation on the stage's worker: the generator writes the tasks, and the worker
   validates and publishes them.
3. ``jobs.py`` — the tasks of the next job become one task job's data.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.activation import AlwaysActivate
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.generated_tasks.jobs import GeneratedTaskJobData
from reef.recipe.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskSettings
from reef.samples import Samples


@dataclass(frozen=True, kw_only=True)
class GeneratedTaskRecipe(WeightTrainingRecipe):
    """Train on generated tasks, with the objective that the deployment provides.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``generated-tasks``.
    Purpose: a deployment selects it as ``reef.recipe.generated_tasks:GeneratedTaskRecipe``.

    The recipe names the report type and no algorithm. Its stages are
    ``GeneratedTaskSamples`` and ``GeneratedTaskJobData``; the deployment's
    ``pipeline`` section gives their config: the rounds, their pace, the source
    sessions, the task generator, and the generator in
    ``record2sample``, and the tasks of one job in ``sample2job``. Without
    ``rounds``, no round runs, and the recipe trains only the train tasks that
    earlier generations saved. Each job is a task job: the
    training component rolls its tasks out, as ``recipe.config.job_parameters``
    says in the backend's own shape: ``objective``, a dotted reference to a method
    that the deployment provides, and the rollouts (``rollout`` on Tinker, ``harbor``
    on Slime). The recipe requires both: the deployment's training component checks them
    (``reef.control.scenario.live_objects.check_recipe_objects``). With ``recipe.samples.designer_delay``
    above 0, the task jobs also train the Designer's replies (``carries_delayed_samples``),
    so the training backend and the objective must train delayed samples: ``check_recipe_objects``
    refuses the deployment otherwise, and the stages build only the delayed samples that the
    backend's limit keeps.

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
    # samples, the data of one job: GeneratedTaskJobData holds the tasks of the next job as they come, and the
    # Designer replies that the job carries.
    jobs = GeneratedTaskJobData
    # training: the recipe names no algorithm. The deployment names the objective and the rollouts in
    # recipe.config.job_parameters, and the training service rolls the tasks out and trains on their rollouts.
    algorithm = None
    # evaluation: every new version serves at once. The deployment's activation section can name another rule.
    evaluation = AlwaysActivate

    def carries_delayed_samples(self) -> bool:
        """Whether the record-to-sample stage is a ``GeneratedTaskSamples`` whose ``designer_delay`` is above 0. A
        config that the stage refuses carries none here: the stage refuses it when a scenario builds it."""
        stage = self.stages().record2sample
        stage_class = Samples.referenced_class(stage)
        if not issubclass(stage_class, GeneratedTaskSamples):
            return False
        try:
            return GeneratedTaskSettings.parse(stage.config, plugin_class=stage_class).designer_delay > 0
        except PluginConfigError:
            return False

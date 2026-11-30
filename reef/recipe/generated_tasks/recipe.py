"""The generated-task recipe: train on the tasks that the deployment's task generator makes."""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.plugins import PluginConfigError
from reef.core.reports import ReportBase, ScoredRolloutReport
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.generated_tasks.stages import GeneratedTaskJobData, GeneratedTaskSamples, GeneratedTaskSettings
from reef.samples import Record2Sample
from reef.train.pipeline import PipelineSpec


@dataclass(frozen=True, kw_only=True)
class GeneratedTaskRecipe(WeightTrainingRecipe):
    """Train on generated tasks, with the objective that the deployment provides.

    The recipe binds the report contract and names no objective. Its stages are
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

    @property
    def report_type(self) -> type[ReportBase]:
        # A scored report: what a source session ends with. The recipe trains on no report.
        return ScoredRolloutReport

    def carries_delayed_samples(self) -> bool:
        """Whether the record-to-sample stage is a ``GeneratedTaskSamples`` whose ``designer_delay`` is above 0. A
        config that the stage refuses carries none here: the stage refuses it when a scenario builds it."""
        stage = self.stages().record2sample
        stage_class = Record2Sample.referenced_class(stage)
        if not issubclass(stage_class, GeneratedTaskSamples):
            return False
        try:
            return GeneratedTaskSettings.parse(stage.config, plugin_class=stage_class).designer_delay > 0
        except PluginConfigError:
            return False

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=GeneratedTaskSamples, sample2job=GeneratedTaskJobData)

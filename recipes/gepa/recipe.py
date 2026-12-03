"""The GEPA recipe: reflective prompt evolution (arXiv:2507.19457) of a harness tree's text on Reef.

The recipe class names one class for each part of a GEPA iteration, by the service that runs it. One iteration
runs in two jobs. Read the files in this order to follow it:

1. ``jobs.py`` — control: ``minibatch_size`` reported runs of the served tree make one job.
2. ``algorithm.py`` — training, job N: ``GEPA.run`` samples a parent from the Pareto front, reflects on the
   minibatch, rewrites one component, and accepts the child only when it beats its parent on the minibatch.
3. ``evaluation.py`` — evaluation, job N after ``GEPA.run``: the validation pass; the child is kept when its mean
   score is above the served tree's.
4. ``algorithm.py`` — training, job N+1: ``archive_for_job`` folds that validation into the archive, which updates
   the Pareto fronts, before ``GEPA.run`` samples the next parent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from recipes.gepa.algorithm import GEPA, GEPASettings
from recipes.gepa.evaluation import ValidationMeanPolicy
from recipes.gepa.jobs import MinibatchJobData
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.recipe.errors import RecipeConfigError
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.samples.traces import TraceSamples
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.pipeline import PipelineSettings
from reef.train.sample2job.traces import TraceJobData, TraceJobDataSettings


@dataclass(frozen=True)
class GEPARecipe(HarnessEvolutionRecipe):
    """GEPA on a harness tree: Pareto-based parent selection, reflective mutation of one text component, and
    acceptance by the mean validation score.

    Values: the fields of ``HarnessEvolutionRecipe``; ``name`` is ``gepa``. The constructor adds three conditions,
    each with ``RecipeConfigError``. ``evolution.evaluation.policy`` is ``compare`` and its ``statistic`` is ``mean``
    (``ValidationMeanPolicy``): the archive reads the validation scores of the candidate and of the served tree
    from that evaluation. ``recipe.jobs.job-samples``, when the deployment sets it, equals the method's
    ``minibatch_size``.
    Purpose: a deployment selects it as ``recipes.gepa.recipe:GEPARecipe``. It gives the method's settings in
    ``evolution.method.config`` (``GEPASettings``), and sets the minibatch size there only: :meth:`stages` gives
    it to the job stage. A deployment that needs another publication policy or job size uses
    ``reef.recipe.harness:HarnessEvolutionRecipe`` with ``evolution.method: recipes.gepa:GEPA``.
    """

    name: str = field(default="gepa", kw_only=True)

    # control: a report holds the score of one run of the served tree, and names the run by its references.
    report = ScoredRolloutReport
    # samples: one reported run becomes one trace with its score: one example of a minibatch. The feedback text
    # that reflection reads about the example is made later, in the job (feedback.py says why).
    samples = TraceSamples
    # samples, the data of one job: one minibatch. MinibatchJobData starts a job when minibatch_size runs wait,
    # and the job holds exactly those runs.
    jobs = MinibatchJobData
    # training: GEPA.run makes the job's tree. It first folds the validation of the job before into the archive
    # (the Pareto fronts). Then it samples a parent from the fronts, reflects on the minibatch to rewrite one
    # component of the parent, and accepts the child only when it scores strictly higher than the parent on the
    # minibatch.
    algorithm = GEPA
    # evaluation: GEPA's validation pass, in the same job after GEPA.run. ValidationMeanPolicy scores the child on
    # every evaluation task and keeps it when its mean score is above the served tree's.
    evaluation = ValidationMeanPolicy

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.publication_policy() is None:
            raise RecipeConfigError(
                f"GEPARecipe keeps a candidate by GEPA's validation pass: evolution.evaluation.policy must be "
                f"{ValidationMeanPolicy.policy_name}, not {self.evaluation_settings.policy}. The archive reads the "
                "validation scores of both trees from that evaluation. For another policy, use "
                "reef.recipe.harness:HarnessEvolutionRecipe with evolution.method: recipes.gepa:GEPA"
            )
        try:
            ValidationMeanPolicy.check_statistic(self.evaluation_settings.statistic)
        except ValueError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def stages(self) -> PipelineSettings:
        """The pipeline's stages, whose job stage takes the method's ``minibatch_size`` as its ``job_samples``: one
        job is one minibatch, and a deployment sets the size once, in ``evolution.method.config``.

        Raise ``RecipeConfigError`` when ``recipe.jobs.job-samples`` gives another size.
        """
        stages = super().stages()
        sample2job = stages.sample2job
        stage_class = sample2job.plugin_class
        try:
            method = HarnessAlgorithm.reference(self.evolution.method, setting="evolution.method")
            if method.plugin_class is not GEPA or not issubclass(stage_class, TraceJobData):
                # ``check_method`` refuses another method; a stage of another kind keeps its own job size.
                return stages
            minibatch_size = GEPASettings.parse(method.config, plugin_class=GEPA).minibatch_size
            configured = TraceJobDataSettings.parse(sample2job.config, plugin_class=stage_class).job_samples
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
        if configured is not None and configured != minibatch_size:
            raise RecipeConfigError(
                f"recipe.jobs.job-samples is {configured} and evolution.method.config.minibatch_size is "
                f"{minibatch_size}: one job of GEPA is one minibatch. Remove recipe.jobs.job-samples; GEPARecipe "
                "sets it from minibatch_size"
            )
        # The stage's config takes the hyphen and the field spelling of a key; the size goes in once.
        config = {key: value for key, value in sample2job.config.items() if key.replace("-", "_") != "job_samples"}
        return replace(stages, sample2job=replace(sample2job, config={**config, "job_samples": minibatch_size}))

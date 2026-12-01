"""The ACE recipe: Agentic Context Engineering (arXiv:2510.04618) on Reef.

ACE grows a playbook of short lessons in the rules that the agent reads. The served agent is ACE's Generator: it
works with the playbook in its context. After each run, a Reflector model finds the lessons of the run and tags
the playbook's bullets as helpful or harmful, and a Curator model writes the new bullets. Code merges them.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one reported run to the next playbook:

1. ``traces.py`` — which traces of a job are runs, and what the Reflector reads of one run.
2. ``algorithm.py`` — ``ACE.run``: the steps of one job, with the Reflector's and the Curator's calls.
3. ``playbook.py`` — the playbook, the merge, and its block in ``rules.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.ace.algorithm import ACE, RULES_FILE, ACESettings
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.harness import NoEvaluationPolicy
from reef.harness.adapters import get_adapter
from reef.recipe.errors import RecipeConfigError
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.samples.traces import TraceSamples
from reef.train.harness_backend import Method
from reef.train.sample2job.traces import TraceJobData


@dataclass(frozen=True, kw_only=True)
class ACERecipe(HarnessEvolutionRecipe):
    """ACE: a playbook of lessons in the agent's rules, grown from the agent's own runs.

    Values: the fields of ``HarnessEvolutionRecipe``; the recipe adds none. Every value also meets two conditions,
    which ``__post_init__`` checks: the tree of ``evolution.adapter`` takes the file ``rules.md``, and the
    ``model`` of ``evolution.method.config`` is ``served`` or the name of an ``evolution.models`` entry.
    Purpose: a deployment selects it as ``recipes.ace.recipe:ACERecipe``. A client reports each session of the
    agent. Each report becomes one trace, and each trace starts one job: ``ACE.run`` reflects on the run and
    writes the playbook into ``rules.md``. Each playbook that passes the tree check is kept, and no task runs.
    A deployment sets the options of the method under ``evolution.method.config`` (``ACESettings``).
    """

    # control: what a report holds. One report names the model calls of one session of the agent and gives the
    # session's score. ACE needs no correct answer: the Reflector judges the run from its trace.
    report = ScoredRolloutReport
    # samples: what a reported run becomes. TraceSamples makes one trace of each report: the session as Reef
    # served it, with the report's score and feedback. A deployment without reports names InferenceSamples in
    # pipeline.record2sample; each model call is then one trace without a score.
    samples = TraceSamples
    # control: the runs of one step. TraceJobData takes one trace for each job unless the deployment sets
    # recipe.jobs.job_samples, so the playbook learns from each run before the next run reads it.
    jobs = TraceJobData
    # training: ACE.run makes the step's tree. For each run of the job, the Reflector tags the bullets and the
    # Curator adds bullets. Then code removes the harmful bullets and the bullets past the cap, and writes the
    # playbook into its block of rules.md.
    algorithm = ACE
    # evaluation: whether the step's tree is kept. NoEvaluationPolicy keeps each playbook that passes the tree
    # check and runs no task: ACE has no selection step, and the helpful and harmful counts remove a bad bullet.
    # A deployment that sets evolution.evaluation.policy to floor or compare selects on its own tasks.
    evaluation = NoEvaluationPolicy

    def __post_init__(self) -> None:
        super().__post_init__()
        adapter = self.evolution.adapter
        if get_adapter(adapter).layout.locate(RULES_FILE) is None:
            raise RecipeConfigError(
                f"ACE writes its playbook into {RULES_FILE}, and the {adapter} harness tree takes no such file: "
                "set evolution.adapter to an adapter whose tree has rules"
            )
        try:
            reference = Method.reference(self.evolution.method, setting="evolution.method")
            settings = ACESettings.parse(reference.config, plugin_class=ACE)
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
        if settings.model != "served" and settings.model not in self.models:
            raise RecipeConfigError(
                f"evolution.method.config.model names {settings.model!r}, which is neither served nor an "
                "evolution.models entry"
            )


__all__ = ["ACERecipe"]

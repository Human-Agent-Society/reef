"""The Meta-Harness recipe: full-history search over complete harness trees, scored on fixed evaluation tasks.

Meta-Harness (Lee et al., arXiv:2603.28052) searches the harness of a fixed model. A proposer reads the whole
search so far: every earlier candidate with its files, its scores and the records of its runs. It branches from
any candidate and proposes one new harness, and the search keeps every candidate, also the ones that scored
lower.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one training request to one decision:

1. ``population.py`` — the candidates of the history that a proposal may branch from.
2. ``excerpts.py`` — what a prompt shows of the candidates' evaluation runs.
3. ``algorithm.py`` — ``MetaHarness.run``: the steps of one job, with the proposer's call and the checks of its
   reply (``proposal.py``).
4. ``evaluation.py`` — the proposed tree is kept when its mean score is above the head tree's.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.meta_harness.algorithm import MetaHarness, MetaHarnessSettings
from recipes.meta_harness.evaluation import KeepHigherMean
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.harness.adapters import get_adapter
from reef.recipe.config_fields import config_field
from reef.recipe.errors import RecipeConfigError
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.samples.traces import TraceSamples
from reef.train.harness_backend import Method
from reef.train.sample2job.traces import TraceJobData


@dataclass(frozen=True, kw_only=True)
class MetaHarnessRecipe(HarnessEvolutionRecipe):
    """Meta-Harness: one proposed harness tree for each training request, from the whole search history.

    Values: the fields of ``HarnessEvolutionRecipe``; ``training_mode`` is ``manual`` unless the deployment sets
    it. Every value also meets two conditions, which ``__post_init__`` checks: the ``model`` of
    ``evolution.method.config`` names an ``evolution.models`` entry, and each of its ``components`` is a part of
    the tree of ``evolution.adapter``.
    Purpose: a deployment selects it as ``recipes.meta_harness.recipe:MetaHarnessRecipe``. Each
    ``POST /reef/train`` runs one job: ``MetaHarness.run`` proposes one tree, the evaluation scores it and the
    head tree on the deployment's tasks, and the tree is kept when its mean score is higher. A deployment sets the
    options of the method under ``evolution.method.config`` (``MetaHarnessSettings``), the proposer model under
    ``evolution.models``, and the tasks and the scorer under ``evolution.evaluation``.
    """

    #: A training request starts each job, and its text is the proposer's instruction. The search reads the
    #: history, not reported runs, so a report starts no job.
    training_mode: str = config_field(
        "manual",
        help=(
            "manual starts a job only for a POST /reef/train request, one proposal for each request. auto also "
            "starts a job for each reported run."
        ),
    )

    # control: what a report holds. The search needs no report. A deployment that also reports runs gives each
    # run's score.
    report = ScoredRolloutReport
    # samples: what a reported run becomes. TraceSamples makes one trace of each report. The search does not read
    # traces: it reads the evaluation runs of the candidates from the history (excerpts.py).
    samples = TraceSamples
    # control: the runs of one step. In manual mode TraceJobData gives each job its training request and the
    # runs that the request names, normally none. The request's text reaches the proposer as its instruction.
    jobs = TraceJobData
    # training: MetaHarness.run makes the step's tree. One proposer model reads the population of the history,
    # branches from any candidate, and returns one complete tree. The job checks the tree and leaves it as the
    # candidate.
    algorithm = MetaHarness
    # evaluation: whether the step's tree is kept. KeepHigherMean scores the tree and the head tree on the same
    # tasks and keeps the tree when its mean score is higher. A tree that is not kept stays in the history, and a
    # later proposal may branch from it.
    evaluation = KeepHigherMean

    def __post_init__(self) -> None:
        super().__post_init__()
        try:
            reference = Method.reference(self.evolution.method, setting="evolution.method")
            settings = MetaHarnessSettings.parse(reference.config, plugin_class=MetaHarness)
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc
        if settings.model not in self.models:
            raise RecipeConfigError(
                f"the Meta-Harness proposer model {settings.model!r} is not declared under evolution.models; "
                "the harness under test must not propose its own improvements"
            )
        adapter = self.evolution.adapter
        layout = get_adapter(adapter).layout
        unsupported = [part for part in settings.components if part not in layout.parts]
        if unsupported:
            raise RecipeConfigError(
                f"evolution.method.config.components names {', '.join(unsupported)}, not a part of the {adapter} "
                f"tree: {', '.join(layout.parts)}"
            )


__all__ = ["MetaHarnessRecipe"]

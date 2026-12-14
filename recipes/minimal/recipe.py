"""The minimal weight recipe: fine-tune the served model on the agent runs that pass the client's check.

The recipe class names one class for each step of the loop, by the service that runs it.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.minimal.report import RunReport
from recipes.minimal.samples import PassedRuns
from reef.control.recipe import WeightTrainingRecipe
from reef.evaluation.activation import AlwaysActivate


@dataclass(frozen=True, kw_only=True)
class MinimalRecipe(WeightTrainingRecipe):
    """Fine-tune the served model on each agent run that passes the client's check.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``minimal``.
    Purpose: a deployment selects it as ``recipes.minimal.recipe:MinimalRecipe``. A client reports every run with
    the score of its check (``RunReport``). Each run that scores at least ``min_score`` becomes one trajectory sample
    (``PassedRuns``), and each job trains the built-in ``sft`` algorithm on its samples.
    """

    name: str = "minimal"

    # control: what a report holds. Control refuses a report that this type does not parse.
    report = RunReport
    # samples: what a report becomes. The samples service calls PassedRuns.make_sample once for each report.
    samples = PassedRuns
    # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
    algorithm = "sft"
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

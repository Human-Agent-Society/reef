"""The TTT-Discover recipe: Learning to Discover at Test Time (arXiv:2601.16175) on Reef.

A harness searches for a better solution of one problem, and the served model trains while it searches. One
step of the search is a grid of rollouts: ``groups_per_step`` comparison groups of ``rollouts_per_group`` sibling
rollouts. When the grid is complete, one optimizer step trains on it, and the next grid runs on the new weights.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow one report to one optimizer step:

1. ``report.py`` — a report is one rollout's score and its place in the grid.
2. ``samples.py`` — a rollout becomes one sample; the samples of a step wait until the grid is complete.
3. ``jobs.py`` — one complete step is the data of one job, without its constant-reward groups.

Each job trains the built-in ``tttd`` algorithm of the training backend:

4. ``reef.train.entropic_advantages`` — the adaptive-entropic advantage of each rollout, from the rewards of its
   group.
5. ``reef.train.slime_backend.objectives.tttd`` and ``reef.train.tinker_backend.objectives.tttd`` —
   ``prepare_job`` computes the advantages once for each job.
6. ``reef.train.slime_backend.objectives.tttd.worker`` — the KL penalty to the frozen base model, and the
   importance-sampling loss. On Tinker, ``TttdTinkerAlgorithm`` shapes the same advantages for Tinker's built-in
   loss.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.reports.tttd import TTTDGroupedRolloutReport
from reef.evaluation.activation import AlwaysActivate
from reef.samples.tttd import TTTDSamples
from reef.train.jobs.tttd import TTTDJobData


@dataclass(frozen=True, kw_only=True)
class TTTDRecipe(WeightTrainingRecipe):
    """TTT-Discover: one complete grid of rollouts, one optimizer step, on the ``tttd`` algorithm.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``tttd``.
    Purpose: a deployment selects it as ``recipes.tttd.recipe:TTTDRecipe``. A client reports each rollout with its
    score and its place in the step's grid. Each complete step becomes the data of one job, and each job trains
    the built-in ``tttd`` algorithm on it, with Slime or with Tinker. A deployment sets the grid under
    ``recipe.samples`` (``TTTDSettings``) and the size of a job under ``recipe.jobs``. On Slime it sets ``kl-coef``
    in ``training.options``.
    """

    name: str = "tttd"

    # control: what a report holds. One rollout's score, its step, and its group and rollout numbers in the grid
    # of the step.
    report = TTTDGroupedRolloutReport
    # samples: what a report becomes. TTTDSamples.make_sample makes the rollout one sample. The samples of a step
    # become ready together, when every slot of the grid has a report.
    samples = TTTDSamples
    # samples, the data of one job: TTTDJobData lays one complete step out as its groups, and leaves out each
    # group whose rollouts all have the same reward. Each group is one comparison set.
    jobs = TTTDJobData
    # training: the built-in tttd algorithm of the training backend, which Slime and Tinker both hold. Once for
    # each job, prepare_job computes the adaptive-entropic advantage of each rollout from its whole comparison set.
    # At each optimizer step, the loss is the importance-sampling loss on those advantages, with a KL penalty to
    # the frozen base model: Slime's GPU workers compute it, and Tinker gets it shaped for its built-in loss.
    algorithm = "tttd"
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

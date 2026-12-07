"""The CORAL recipe: test-time training of the served model on the graded attempts of a CORAL task.

CORAL's coding agents work on one problem, and each attempt starts from a parent commit. The attempts of one
parent are siblings: scored rollouts from one shared start. That is the shape of a TTT-Discover comparison
group, so the recipe trains the ``tttd`` algorithm of ``recipes.tttd`` (adaptive-entropic leave-one-out
advantages, a KL penalty to the frozen base model, an importance-sampling loss) and writes no training code of
its own. The recipe's only method setting is the group barrier, ``group_size`` under ``recipe.samples``.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow one attempt to one optimizer step:

1. ``reporter.py`` — the client's side: one finalized attempt as one ``POST /reef/report``.
2. ``samples.py`` — an attempt becomes one sample; the siblings of a parent wait until the group is complete.
3. ``jobs.py`` — complete sibling groups are the data of one job, each group one comparison set.
4. ``recipes/tttd/slime/algorithm.py``, ``recipes/tttd/slime/worker.py`` and ``recipes/tttd/tinker.py`` — the
   training of a job, as in TTT-Discover.

Deployment reference: ``recipes.beta.coral.recipe:CoralRecipe``. Run from the repository checkout, which also
holds ``recipes.tttd``; ``reef serve`` finds it beside the example config.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.beta.coral.jobs import CoralJobData
from recipes.beta.coral.samples import CoralSamples
from recipes.tttd.slime.algorithm import TttdAlgorithm
from recipes.tttd.tinker import TttdTinkerAlgorithm
from reef.control.recipe.base import WeightTrainingRecipe
from reef.evaluation.activation import AlwaysActivate


@dataclass(frozen=True, kw_only=True)
class CoralRecipe(WeightTrainingRecipe):
    """CORAL test-time training: each complete group of sibling attempts trains on the ``tttd`` algorithm.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``coral``.
    Purpose: a deployment selects it as ``recipes.beta.coral.recipe:CoralRecipe``. CORAL's watcher reports each
    finalized attempt with the grader's score. The scored attempts of one parent commit form a group, and each
    job trains the ``tttd`` algorithm on complete groups, with Slime or with Tinker. A deployment sets
    ``group_size`` under ``recipe.samples`` (``CoralSettings``) and the size of a job under ``recipe.jobs``.
    """

    name: str = "coral"

    # control: no report type of its own. Control checks the score and the references of a report; CoralSamples
    # reads the attempt's coordinates from the report's metadata.coral.
    report = None
    # samples: what a report becomes. CoralSamples.make_sample makes the attempt one sample. The samples of one
    # parent commit become ready together, when group_size siblings have a score.
    samples = CoralSamples
    # samples, the data of one job: CoralJobData gives each sample its sibling group as its comparison set.
    jobs = CoralJobData
    # training: TTT-Discover's classes, one for each backend. Once for each job, prepare_job computes the
    # adaptive-entropic advantage of each attempt from its sibling group. At each optimizer step, the loss is
    # TTT-Discover's importance-sampling loss with the KL penalty to the frozen base model.
    algorithm = (TttdAlgorithm, TttdTinkerAlgorithm)
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

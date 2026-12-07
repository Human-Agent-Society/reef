"""The SAO recipe: Single-Rollout Asynchronous Optimization (arXiv:2607.07508) on Reef.

"Single rollout" is one rollout for each prompt. A method with comparison groups samples several rollouts of one
prompt and waits for the slowest of them. SAO has no group: each scored rollout becomes a sample when its report
arrives, and the next job takes the samples that wait. A critic (a value model) takes the place of the group. Its
values give each token of a rollout an advantage, so one rollout of a prompt is enough.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow one report to one optimizer step:

1. ``samples.py`` — a scored rollout becomes one sample; a rollout of an older artifact trains up to a bound.
2. ``jobs.py`` — a job holds the samples that wait, as they come: single rollouts of different prompts.
3. ``slime/algorithm.py`` — SAO trains a critic beside the actor: the settings, the schedule of the two models,
   and ``train``, which runs the critic's updates and then the actor's update. ``slime/rows.py`` holds the row
   that a sample becomes.
4. ``slime/worker.py`` — the advantages from the critic's values, and the policy loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from recipes.sao.jobs import SAOJobData
from recipes.sao.samples import SAOSamples
from recipes.sao.slime.algorithm import SaoAlgorithm
from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.reports import ScoredRolloutReport
from reef.evaluation.activation import AlwaysActivate


@dataclass(frozen=True, kw_only=True)
class SAORecipe(WeightTrainingRecipe):
    """Single-Rollout Asynchronous Optimization: the served model learns from single scored rollouts.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``sao``.
    Purpose: a deployment selects it as ``recipes.sao.recipe:SAORecipe``. A client reports one rollout with its
    score. Each report becomes one sample, and each job trains the ``sao`` algorithm on its samples with Slime.
    Slime's ``--global-batch-size`` rollouts, from as many prompts, form one optimizer step. The paper trains 128
    (§4.1): the critic needs that many samples in a step to learn. A batch size of 1, one step for each rollout,
    is a smoke setting and not the paper's estimator.
    A deployment sets the options of the samples under ``recipe.samples`` (``SampleAssemblySettings``), the size of a
    job under ``recipe.jobs`` (``job-samples``), and the options of the algorithm under ``recipe.algorithm``: how far
    a rollout may lag (``max-artifact-lag``), and ``SaoSettings``, the ``--sao-*`` flags of Slime. Slime's own
    settings stay in ``training.options``: the critic (``use-critic``, ``critic-lr``), the schedule
    (``critic-steps-per-actor``, ``num-critic-only-steps``), the bounds of the importance ratio (``eps-clip``,
    ``eps-clip-high``) and the GAE parameters (``gamma``, ``lambd``).
    """

    name: str = "sao"
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": "set the SAO algorithm's options in recipe.algorithm"
    }

    # control: what a report holds. One rollout and its score: the report references the rollout's last model
    # call, and the score is the reward of the whole rollout.
    report = ScoredRolloutReport
    # samples: what a report becomes. SAOSamples.make_sample makes the rollout one trajectory sample with the
    # score as its reward. Each rollout trains by itself. A rollout that lags more than the algorithm's
    # max_artifact_lag artifacts behind the served one does not train.
    samples = SAOSamples
    # samples, the data of one job: SAOJobData holds the samples as they come: job_samples single rollouts,
    # with no comparison group.
    jobs = SAOJobData
    # training: SaoAlgorithm trains a critic beside the actor. Its train method runs the critic's updates and then
    # the actor's update; during the critic-only warmup the actor waits (SaoSchedule). Its worker module holds
    # the advantages from the critic's values and the policy loss with the masked importance ratio.
    algorithm = SaoAlgorithm
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

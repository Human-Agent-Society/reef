"""The SDPO recipe: Self-Distillation Policy Optimization (arXiv:2601.20802) on Reef.

Each question is sampled several times from one policy. A correct attempt becomes the demonstration for the other
attempts at its question. The served model is its own teacher: it reads the question with the demonstration, or
with the environment's feedback, and its next-token distributions over the student's own reply are the target of
a per-token divergence.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow the reports of one sampling step to one optimizer step:

1. ``report.py`` — a report holds one attempt's score and its coordinates in the step's grid.
2. ``samples.py`` — the reports of one step wait for the complete grid; each attempt becomes one sample.
3. ``jobs.py`` — one step is one job; a correct sibling's reply goes into the teacher's request.
4. ``slime/algorithm.py`` — every job trains; the settings of the loss, and the row that a sample becomes.
5. ``slime/worker.py`` — the self-teacher's pass before each step, and the loss of each step.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from recipes.sdpo.jobs import SDPOJobData
from recipes.sdpo.report import SDPOReport
from recipes.sdpo.samples import SDPOSamples
from recipes.sdpo.slime.algorithm import SdpoAlgorithm
from reef.control.recipe.base import WeightTrainingRecipe
from reef.evaluation.activation import AlwaysActivate


@dataclass(frozen=True, kw_only=True)
class SDPORecipe(WeightTrainingRecipe):
    """Self-Distillation Policy Optimization: the served model learns from its own correct attempts.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``sdpo``.
    Purpose: a deployment selects it as ``recipes.sdpo.recipe:SDPORecipe``. A client samples a grid of
    ``groups_per_step`` questions by ``rollouts_per_group`` attempts from one policy artifact, and reports each
    attempt with its score and its coordinates. The complete grid becomes one job, and the job trains the
    ``sdpo`` algorithm on it with Slime, as one optimizer step. A deployment sets the grid and the teacher's two
    token limits under ``recipe.samples`` (``SDPOSettings``), the choice of the demonstration and of the feedback
    under ``recipe.jobs`` (``SDPODemonstrationSettings``), and the options of the loss under ``recipe.algorithm``
    (``SdpoSettings``, the ``--sdpo-*`` flags of Slime).
    """

    name: str = "sdpo"
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": "set the SDPO algorithm's options in recipe.algorithm"
    }

    # control: what a report holds. One attempt at one question: the receipt of its model call, its score, its
    # step, group and rollout, and the environment's feedback as the report's teacher_context.
    report = SDPOReport
    # samples: what the reports become. SDPOGrouping holds the reports of one step until its grid is complete,
    # and discards a step that two policies sampled. SDPOSamples.make_sample keeps each attempt's call as one
    # sample.
    samples = SDPOSamples
    # samples, the data of one job: SDPOJobData.make_job_data takes one complete step. For each attempt it finds
    # the first correct sibling, and writes the teacher's request: the question with that sibling's reply.
    jobs = SDPOJobData
    # training: SdpoAlgorithm trains every job as one optimizer step. It sends each sample's teacher sequence and
    # weight to the GPU workers. Its worker module holds the self-teacher's pass before the step, and the loss
    # of the step: a Jensen-Shannon divergence on the student's top-K ids.
    algorithm = SdpoAlgorithm
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

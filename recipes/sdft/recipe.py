"""The SDFT recipe: Self-Distillation Fine-Tuning (arXiv:2601.19897) on Reef.

The served model is its own teacher. The teacher reads the request with a demonstration added. Its next-token
distributions over the student's own reply are the target of a per-token KL divergence.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow one report to one optimizer step:

1. ``samples.py`` — the report's demonstration goes into the teacher's request.
2. ``slime/algorithm.py`` — every job trains; the settings of the loss, and the row that a sample becomes.
3. ``slime/worker.py`` — the self-teacher's pass before each step, and the KL loss of each step.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from recipes.sdft.samples import SDFTSamples
from recipes.sdft.slime.algorithm import SdftAlgorithm
from reef.core.reports import TeacherContextReport
from reef.evaluation.activation import AlwaysActivate
from reef.recipe.base import WeightTrainingRecipe
from reef.train.sample2job import DistillJobData


@dataclass(frozen=True, kw_only=True)
class SDFTRecipe(WeightTrainingRecipe):
    """Self-Distillation Fine-Tuning: the served model learns from demonstrations on its own replies.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``sdft``.
    Purpose: a deployment selects it as ``recipes.sdft.recipe:SDFTRecipe``. A client reports one model call with
    a demonstration of the reply. Each report becomes one sample, and each job trains the ``sdft`` algorithm on
    its samples with Slime. With a Slime ``--global-batch-size`` of 1 a report trains as soon as it arrives.
    A deployment sets the options of the samples under ``recipe.samples`` (``SDFTSettings``) and the options of
    the loss under ``recipe.algorithm`` (``SdftSettings``, the ``--sdft-*`` flags of Slime).
    """

    name: str = "sdft"
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": "set the SDFT algorithm's options in recipe.algorithm"
    }

    # control: what a report holds. The demonstration is the report's teacher_context; its references name the
    # one model call that the demonstration answers.
    report = TeacherContextReport
    # samples: what a report becomes. SDFTSamples.make_sample keeps the student's call as the sample and adds the
    # teacher's request: the student's request with the demonstration block.
    samples = SDFTSamples
    # control: the data of one job. DistillJobData holds the samples as they come.
    jobs = DistillJobData
    # training: SdftAlgorithm trains every job. At each optimizer step it sends each sample's teacher sequence to
    # the GPU workers. Its worker module holds the self-teacher's pass before the step and the KL loss of the step.
    algorithm = SdftAlgorithm
    # evaluation: every new version serves at once. The deployment's activation section can name another rule.
    evaluation = AlwaysActivate

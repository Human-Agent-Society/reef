"""The OPD recipe: on-policy distillation from a separate, frozen teacher on Reef.

The student answers prompts by itself. A larger or better model with the same token ids, the teacher, reads the
student's exact token sequence and gives its log-probability of each token that the student sampled. The loss is
the reverse KL between the student and the teacher, estimated at those tokens. The method follows the on-policy
distillation recipe of tinker-cookbook (thinking-machines-lab/tinker-cookbook at ``dfe4d77e8e8c``).

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in
this order to follow one report to one optimizer step:

1. ``samples.py`` — the student's call is the sample; the teacher's request is the student's own request.
2. ``slime/algorithm.py`` — every job trains; the settings of the loss, the row that a sample becomes, and
   where the teacher runs.
3. ``slime/worker.py`` — the teacher's scores before each step, and the loss of each step.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipes.opd.samples import OPDSamples
from recipes.opd.slime.algorithm import OpdAlgorithm
from reef.core.reports import TeacherContextReport
from reef.evaluation.activation import AlwaysActivate
from reef.recipe.base import WeightTrainingRecipe
from reef.train.sample2job import DistillJobData


@dataclass(frozen=True, kw_only=True)
class OPDRecipe(WeightTrainingRecipe):
    """On-policy distillation: the student learns from a separate teacher's scores of its own replies.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``opd``.
    Purpose: a deployment selects it as ``recipes.opd.recipe:OPDRecipe``. A client reports one model call with an
    empty ``teacher_context``. Each report becomes one sample, and each job trains the ``opd`` algorithm on its
    samples with Slime. A Slime ``--global-batch-size`` of replies is one optimizer step; the client waits for
    the new artifact before it samples the next batch. A deployment sets the longest sequence that trains under
    ``recipe.samples`` (``DistillSamplesSettings``), and the teacher's checkpoint and the options of the loss
    under ``recipe.algorithm`` (``OpdSettings``, the ``--opd-*`` flags of Slime). A teacher engine is the
    deployment's ``teacher`` section.
    """

    name: str = "opd"

    # control: what a report holds. The report's references name the one model call that trains; its
    # teacher_context is empty, because the teacher reads no more than the student.
    report = TeacherContextReport
    # samples: what a report becomes. OPDSamples.make_sample keeps the student's call as the sample. Its teacher
    # request names no messages: the teacher's sequence is the student's own token sequence.
    samples = OPDSamples
    # control: the data of one job. DistillJobData holds the samples as they come.
    jobs = DistillJobData
    # training: OpdAlgorithm trains every job. The teacher is a separate, frozen model: an engine that the
    # training service asks before each step, or a checkpoint that the GPU workers run. Its worker module holds
    # the teacher's scores before the step, and the loss of the step: the reverse KL at each sampled token.
    algorithm = OpdAlgorithm
    # evaluation: every new version serves at once. The deployment's activation section can name another rule.
    evaluation = AlwaysActivate

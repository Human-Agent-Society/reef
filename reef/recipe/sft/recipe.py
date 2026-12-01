"""The SFT recipe: supervised fine-tuning of the served model on target responses.

The recipe class names one class for each step of the loop, by the service that runs it. Read the files in this
order to follow one report to one job:

1. ``samples.py`` — the report's recorded request and its target response become one sample.
2. ``jobs.py`` — a job holds its samples as they come, uploaded trajectories and imported train tasks too.

The ``sft`` algorithm is built in: each training backend that supports it has its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from reef.core.job_data import SampleKind
from reef.core.reports import TeacherContextReport
from reef.evaluation.activation import AlwaysActivate
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.sft.jobs import SFTJobData
from reef.recipe.sft.samples import SFTSamples


@dataclass(frozen=True, kw_only=True)
class SFTRecipe(WeightTrainingRecipe):
    """Supervised fine-tuning: the token cross-entropy of a target response, on Slime's ``sft_loss``.

    Each report references one recorded request. The target is the report's
    demonstration (``teacher_context``) or the recorded response, for example
    an imported dataset example. SDFT uses the same report contract. Thus the
    two methods can train on the same reports.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``sft``.
    Purpose: a deployment selects it as ``reef.recipe.sft:SFTRecipe``.

    The recipe names the report type, the built-in ``sft`` algorithm, and its stages ``SFTSamples`` and
    ``SFTJobData``. ``SFTJobData`` also takes trajectory items (``POST /reef/namespaces/{owner}/data``), which train
    with every agent turn that is not an ``is_copied_context`` step. The training component renders every sample
    with the model's chat template. The ``pipeline`` section of the deployment configures the stages:

    * ``recipe.samples``: ``target`` and ``max_tokens``.
    * ``recipe.jobs.job_samples`` (required): the fewest
      samples of one job. Slime cuts a job's data into optimizer steps of
      ``--global-batch-size`` samples.
    * ``recipe.jobs.buffer_size``: the most samples that one
      job takes; later samples wait for later jobs.
    * ``recipe.config.job_parameters``: the parameters of every trajectory job, for
      example ``scheduling.packing_length`` to count steps in packs of tokens.

    A trajectory job trains the ``sft`` objective. The recipe gives task jobs no
    parameters, so an imported train task trains only for a request. The
    request's ``parameters`` name its objective and its rollouts in the
    backend's own shape, such as an RL step after SFT.

    Configure the optimizer in ``training.options``.
    """

    name: str = "sft"
    refused_sections: ClassVar[Mapping[str, str]] = {
        "optimization": "SFT has no objective options; configure the optimizer with training.options"
    }

    # control: what a report holds. The demonstration is the report's teacher_context; its references name the
    # one model call whose request trains.
    report = TeacherContextReport
    # samples: what a report becomes. SFTSamples.make_sample puts the target response after the recorded request,
    # as the only turn that trains.
    samples = SFTSamples
    # control: the data of one job. SFTJobData holds the samples as they come, and also takes uploaded
    # trajectories and imported train tasks.
    jobs = SFTJobData
    # training: the built-in sft algorithm. Every job trains, with cross-entropy on each turn that trains.
    algorithm = "sft"
    # evaluation: every new version serves at once. The deployment's activation section can name another rule.
    evaluation = AlwaysActivate

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        # The override stays, because ``algorithm`` names the objective of every sample kind and SFT names it for
        # trajectory jobs only: a task job takes its objective and its rollouts from its request.
        return {"trajectory": super().default_parameters()["trajectory"]}

    @classmethod
    def configured_parameters(cls, job_parameters: Mapping[str, Any] | None) -> Mapping[SampleKind, Mapping[str, Any]]:
        """SFT trains trajectories: a task job takes its parameters from its request."""
        return {"trajectory": super().configured_parameters(job_parameters)["trajectory"]}

"""The dataset recipe: train the served model with Slime on a prompt dataset.

The recipe class names one class for each step of the loop, by the service that runs it. The loop starts at a
training request, not at a report: ``jobs.py`` makes the job of one request, and Slime does the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.evaluation.activation import AlwaysActivate
from reef.recipe.base import WeightTrainingRecipe
from reef.recipe.dataset.jobs import DatasetJobData
from reef.samples import NoSamples


@dataclass(frozen=True, kw_only=True)
class DatasetRecipe(WeightTrainingRecipe):
    """Slime-native training on a prompt dataset: one dataset job per training request.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``dataset``.
    Purpose: a deployment selects it as ``reef.recipe.dataset:DatasetRecipe`` on the Slime backend, in the
    ``manual`` training mode.

    The request's ``parameters`` (or ``recipe.config.job_parameters``)
    hold ``dataset``: ``{"path": <JSONL>, "epochs": 1}``, and optionally
    ``save_interval`` in rollouts. Configure the rollout, the reward model,
    the advantage estimator and the optimizer in ``training.options``, as for
    Slime itself; see "Dataset jobs on Slime" in the configuration reference.
    """

    name: str = "dataset"

    # control: the recipe has no report type. It trains on no report, and control checks only the score and the
    # references of a report.
    report = None
    # samples: the recipe makes no sample. The prompts of a job come from the dataset that the job's parameters name.
    samples = NoSamples
    # samples, the data of one job: DatasetJobData makes one job with no samples for each training request, with
    # the request's parameters over the recipe's.
    jobs = DatasetJobData
    # training: the built-in slime_dataset algorithm of the Slime backend. Slime rolls the dataset's prompts out,
    # rewards them and trains them with its own options.
    algorithm = "slime_dataset"
    # evaluation: every new version serves at once. The deployment's activation section can name another rule.
    evaluation = AlwaysActivate

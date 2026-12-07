"""The built-in dataset recipe: train the served model with Slime on a prompt dataset, Slime-native.

A deployment selects the recipe as ``reef.control.recipe.dataset:DatasetRecipe`` on the Slime backend, with
``data.training_mode: manual``. The loop starts at a training request, not at a report: each request
(``POST /reef/train``) whose ``parameters`` hold ``dataset`` becomes one dataset job
(``reef.train.jobs.dataset``). Slime rolls the dataset's prompts out, rewards them and trains them with the
job's ``options`` and the deployment's ``training.options``.

The ``slime_dataset`` algorithm belongs to Slime
(``reef.train.slime_backend.objectives``): ``SlimeNativeAlgorithm`` of
``reef.train.slime_backend.objectives.native``, whose loss family is ``slime``. It leaves the training signal to Slime.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.control.recipe.base import WeightTrainingRecipe
from reef.evaluation.activation import AlwaysActivate
from reef.samples import NoSamples
from reef.train.jobs.dataset import DatasetJobData


@dataclass(frozen=True, kw_only=True)
class DatasetRecipe(WeightTrainingRecipe):
    """Slime-native training on a prompt dataset: one dataset job per training request.

    Values: the fields of ``WeightTrainingRecipe``; ``name`` is ``dataset``.
    Purpose: a deployment selects it as ``reef.control.recipe.dataset:DatasetRecipe`` on the Slime backend, in the
    ``manual`` training mode.

    The request's ``parameters`` (or ``recipe.config.job_parameters``)
    hold ``dataset``: ``{"path": <JSONL>, "epochs": 1}``, and optionally
    ``save_interval`` in rollouts. Set the rollout batch, the advantage
    estimator and the optimizer in the job's ``options``, and the reward model
    in ``training.options``; see "Dataset jobs on Slime" in the configuration
    reference.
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
    # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
    evaluation = AlwaysActivate

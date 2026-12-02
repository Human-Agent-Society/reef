"""Training domain: the loop, and the pluggable backends that execute it.

One package, mirroring how a well-scoped training subsystem is usually
organized: a :class:`Trainer` that turns raw records into reserved, typed
job data (:class:`TrainingPipeline` and its two stages) and trains it. A
trainer submits each job's data to a training component through
``reef.train.jobs.JobLoop``; a harness evolution step is a job of the harness
training component (``reef.train.harness_backend.component``).
The GPU stack is reached by full path so importing ``reef.train`` itself stays light.

Each training component owns, in its own package, its job parameters, its
algorithm base class and built-in algorithms, and how the component cuts the
data into optimizer steps (``schedule``). The Slime and Tinker packages share
only ``reef.train.objectives``: the base class ``WeightAlgorithm``, what its
``prepare_job`` returns (``TrainingSignal``), the form of a recipe's
declaration (``RecipeObjectives``) and the resolution of a job's algorithm by
name (``resolve_algorithm``).
A harness step runs the recipe's candidate evaluation (``reef.evaluation``)
inside its job, between prepare and settle.

The package does not import recipes, service assembly or ``reef.inference``.
The harness evolution recipe lives in ``reef.recipe.harness``.
``reef.train.component`` defines ``TrainingComponent`` and ``TrainingJob``, and
builds a component from its config. ``slime_backend.component`` and
``tinker_backend.component`` are training components over
``reef.train.local_jobs.LocalJobComponent``; Reef's service layer assembles
them. Each component
saves checkpoints, and an inference runtime serves the published ones:
Tinker's sampler (``reef.inference.tinker``) reads the checkpoint manifest of
a snapshot, and ``reef.inference.serving`` loads a snapshot's weight files.
Tinker SDK imports stay inside its client adapter, and method loss policy
remains in the recipe package.

Tests and deployment configuration stay at repository level, never inside an
integration subtree: ``tests/slime_backend/`` for runtime internals,
``tests/plugin_contracts/`` for package boundaries, ``tests/api/``
for service-facing contracts, with runnable examples owned by their method
packages.
"""

from reef.core.compat import older_names
from reef.samples.context import PipelineContext
from reef.train.backend import PreparedHarnessJob
from reef.train.pipeline import TrainingPipeline
from reef.train.sample2job import Jobs
from reef.train.trainer import ComponentTrainer, Trainer
from reef.train.types import JobData, Sample, TaskSample, TrainingCommit, TrajectorySample

__all__ = [
    "ComponentTrainer",
    "JobData",
    "Jobs",
    "PipelineContext",
    "PreparedHarnessJob",
    "Sample",
    "TaskSample",
    "Trainer",
    "TrainingCommit",
    "TrainingPipeline",
    "TrajectorySample",
]

#: The older names of the classes that this package exports (``reef.core.compat``).
__getattr__ = older_names(__name__, globals(), {"Sample2Job": "Jobs"})

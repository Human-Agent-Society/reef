"""Jobs: the classes that size a job and shape the samples of the next job into the job's data.

Reef reuses records in a pipeline of two stages::

    record ─► samples ─► sample ─► jobs ─► job data

The samples stage is ``reef.samples``; this package is the jobs stage.

The training pipeline (``reef.control.trainers.pipeline.TrainingPipeline``) stores the
samples of each ready record set unit as data items that the scenario uses. In
``auto``, the next job takes the first ``buffer_size`` untrained samples in
store order, and the rest of each group that those touch; when it holds at
least ``job_samples`` samples, the pipeline gives its samples to this stage. In
``manual``, a request names the samples of its job. The stage makes one ``JobData`` value, and Reef submits
one training job for it. The training framework cuts the job's data into its
own optimizer batches.

Entry point: ``Jobs`` in ``base.py``. A recipe that arranges the samples of a job writes ``make_job_data``
and names the class in its attribute ``jobs``; every other recipe keeps the default of its base class.

* ``NoJobData`` (``base.py``): the no-update default; it never makes job data.
* ``DistillJobData`` (``distill.py``): samples as they come; the distillation
  samples classes use it.
* ``SiblingDemonstrationJobData`` (``grid.py``): one complete sampling grid of ``reef.samples.grid`` as one job,
  with a correct sibling's reply as each teacher's demonstration.
* ``TTTDJobData`` (``tttd.py``): one complete step of ``reef.samples.tttd`` as one job, without its constant-reward
  groups, each group one comparison set.
* ``TraceJobData`` (``traces.py``): harness evolution's trace samples as they
  come, in every training mode, and ``TrainTaskJobData``: offline harness
  evolution, which also trains the scenario's imported train tasks.
* ``SFTJobData`` (``sft.py``): the SFT recipe's samples as they come, with uploaded ATIF trajectories and
  imported train tasks.
* ``GeneratedTaskJobData`` (``generated_tasks.py``): the generated tasks of the next job as one task job.
* ``DatasetJobData`` (``dataset.py``): one job with no samples for each training request of the dataset recipe.

Everything numeric about a method, such as advantages and the loss family,
lives in its backend training objective, not here. The package depends only
on ``reef.core``, ``reef.observability`` and ``reef.samples``, the stage before it, whose samples class
``Jobs.from_config`` receives.
"""

from reef.train.jobs.base import Jobs, JobsSettings, NoJobData
from reef.train.jobs.distill import DistillJobData

__all__ = [
    "DistillJobData",
    "Jobs",
    "JobsSettings",
    "NoJobData",
]

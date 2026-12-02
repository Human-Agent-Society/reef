"""Sample to job: the stage that sizes a job and shapes the samples of the next job into the job's data.

Reef reuses records in a pipeline of two stages::

    record ─► record2sample ─► sample ─► sample2job ─► job data

The training pipeline (``reef.train.pipeline.TrainingPipeline``) stores the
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
* ``DistillJobData`` (``distill.py``): samples as they come; the distilling
  recipes and the SFT recipe use it.
* ``TraceJobData`` (``traces.py``): harness evolution's trace samples as they
  come, in every training mode, and ``TrainTaskJobData``: offline harness
  evolution, which also trains the scenario's imported train tasks.

Everything numeric about a method, such as advantages and the loss family,
lives in its backend training objective, not here. The package depends only
on ``reef.core``, ``reef.observability``, ``reef.samples.context``,
``reef.storage.scenario.samples``, and the two earlier stage
packages, whose classes ``Jobs.from_config`` receives.
"""

from reef.core.compat import older_names
from reef.train.sample2job.base import Jobs, JobsSettings, NoJobData
from reef.train.sample2job.distill import DistillJobData

__all__ = [
    "DistillJobData",
    "Jobs",
    "JobsSettings",
    "NoJobData",
]

#: The older names of the classes that this package exports (``reef.core.compat``).
__getattr__ = older_names(__name__, globals(), {"Sample2Job": "Jobs", "Sample2JobSettings": "JobsSettings"})

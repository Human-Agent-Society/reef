"""Control: the data of one SAO job, the scored rollouts that wait, as they come.

Control calls ``make_job_data`` with the samples of the next job: in the training mode ``auto`` when
``job_samples`` samples wait, and for the samples that a training request names. SAO has no comparison group and
no slowest rollout to wait for. A job is single rollouts of different prompts, in the order in which the samples
service stored them.

A deployment sets ``job_samples`` to Slime's ``--global-batch-size``, so that one job is one optimizer step. The
paper trains 128 rollouts in a step (arXiv:2607.07508, §4.1). With 1, each rollout trains by itself, which is a
smoke setting.
"""

from __future__ import annotations

from reef.core.job_data import JobData, Sample
from reef.train.sample2job import Sample2Job


class SAOJobData(Sample2Job):
    """SAO's job stage: the data of a job is its samples, in store order.

    Values: the fields of ``Sample2Job``; ``settings`` is a ``Sample2JobSettings`` (``job_samples`` and
    ``buffer_size``, which a deployment sets under ``recipe.jobs``).
    Purpose: ``SAORecipe.jobs`` names it. The training service renders each sample and checks the rendered
    tokens; this stage reads no sample.
    """

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)


__all__ = ["SAOJobData"]

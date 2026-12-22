"""Job data of distillation samples; ``reef.samples.distill`` makes the samples."""

from __future__ import annotations

from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData
from reef.train.jobs.base import Jobs


class DistillJobData(Jobs):
    """Put the samples into one job's data as they come, in store order."""

    # The data of a job is its samples in order, so the data of a job is the data of its batches.
    builds_job_data_in_batches = True

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)

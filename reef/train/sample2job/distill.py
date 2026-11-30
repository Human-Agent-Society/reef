"""Job data of distillation samples; ``reef.samples.distill`` makes the samples."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.job_data import JobData, Sample
from reef.samples import Record2Sample
from reef.samples.context import PipelineContext
from reef.train.sample2job.base import Sample2Job, Sample2JobSettings


class DistillJobData(Sample2Job):
    """Put the samples into one job's data as they come, in store order."""

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = Sample2JobSettings.parse(config, plugin_class=cls)
        return cls(context, settings.buffer_size, settings.job_samples)

    # The data of a job is its samples in order, so the data of a job is the data of its batches.
    builds_job_data_in_batches = True

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)

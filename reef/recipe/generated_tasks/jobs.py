"""Control: the data of one task job, the generated tasks of the next job as they come.

Control calls ``GeneratedTaskJobData.make_job_data`` with the task samples of the next job, and submits the data
to the training service. The training service rolls the tasks out on its own sampler and trains on their rollouts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.core.plugins import PluginConfigError
from reef.recipe.generated_tasks.samples import GeneratedTaskSamples
from reef.samples import Record2Sample
from reef.samples.context import PipelineContext
from reef.train.sample2job import Sample2Job
from reef.train.types import JobData, Sample

DEFAULT_BUFFER_SIZE = 4


class GeneratedTaskJobData(Sample2Job):
    """The tasks of the next job as one task job's data: the ``TaskSample`` values themselves.

    The generated tasks train like any other sample. A job takes at least ``job_samples``
    tasks, 1 by default, and at most ``buffer_size``, 4 by default or ``job_samples`` when that is more. The
    training component rolls the tasks out on its own sampler and trains on their rollouts (a task job; see the
    training component's job parameters). The commit that submits the job counts the tasks trained;
    ``GeneratedTaskSamples.job_ended`` saves their results when the job ends. Imported train tasks train the same
    way; only generated tasks get results. With a training pool (``GeneratedTaskSettings.pool_capacity``), the
    generated tasks train again, and imported tasks still train once.
    """

    accepts_imported_tasks = True

    # The stage has a ``from_config`` of its own, because it needs more than its settings: the samples stage must
    # be ``GeneratedTaskSamples``, which saves the results of the tasks. Its constructor gives the job size its
    # defaults.
    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(record2sample, GeneratedTaskSamples):
            raise PluginConfigError(f"{cls.__name__} needs GeneratedTaskSamples, not {type(record2sample).__name__}")
        stage = cls(context, buffer_size=settings.buffer_size, job_samples=settings.job_samples)
        stage.settings = settings
        return stage

    def __init__(
        self, context: PipelineContext, *, buffer_size: int | None = None, job_samples: int | None = None
    ) -> None:
        job_samples = 1 if job_samples is None else job_samples
        buffer_size = max(DEFAULT_BUFFER_SIZE, job_samples) if buffer_size is None else buffer_size
        super().__init__(context, buffer_size, job_samples)

    # The data of a job is its samples in order, so the data of a job is the data of its batches.
    builds_job_data_in_batches = True

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples)

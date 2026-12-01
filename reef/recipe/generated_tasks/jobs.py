"""Samples, the data of one task job: the generated tasks of the next job as they come, and the Designer replies
that the job carries.

Control calls ``GeneratedTaskJobData.make_job_data`` with the task samples of the next job, and submits the data
to the training service. The training service rolls the tasks out on its own sampler and trains on their rollouts.
With ``designer_delay`` above 0, the data also carries the Designer replies of earlier generations
(``JobData.delayed``), which the stage reads from the task store.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Self

from reef.core.job_data import DelayedSample
from reef.core.plugins import PluginConfigError
from reef.recipe.generated_tasks.generation import carried_generations, task_round, train_rounds_of, trained_rounds
from reef.recipe.generated_tasks.results import designer_replies
from reef.recipe.generated_tasks.samples import GeneratedTaskSamples
from reef.recipe.generated_tasks.training import TASK_STORE_NAME
from reef.samples import Samples
from reef.samples.context import PipelineContext
from reef.storage.data.tasks import TaskStore
from reef.train.sample2job import Jobs
from reef.train.types import JobData, Sample

logger = logging.getLogger(__name__)

DEFAULT_BUFFER_SIZE = 4


class GeneratedTaskJobData(Jobs):
    """The tasks of the next job as one task job's data: the ``TaskSample`` values themselves, and the Designer
    replies that the job carries.

    The generated tasks train like any other sample. A job takes at least ``job_samples``
    tasks, 1 by default, and at most ``buffer_size``, 4 by default or ``job_samples`` when that is more. The
    training component rolls the tasks out on its own sampler and trains on their rollouts (a task job; see the
    training component's job parameters). The commit that submits the job counts the tasks trained;
    ``GeneratedTaskSamples.job_ended`` saves their results when the job ends. Imported train tasks train the same
    way; only generated tasks get results. With a training pool (``GeneratedTaskSettings.pool_capacity``), the
    generated tasks train again, and imported tasks still train once.

    ``designer_delay`` is the samples stage's setting, a non-negative int. Above 0, the context gives the
    training backend's ``DelayedSampleLimit`` and the scenario session's task storage and samples, and the job
    data's ``delayed`` holds the Designer replies that the job carries (``delayed_samples``). The stage reads them
    from the task store and the scenario's samples, so control builds the data in whichever process it runs. Such
    data is built for each job at once, not in batches (``builds_job_data_in_batches``). The constructor refuses
    other values.
    """

    accepts_imported_tasks = True

    # The stage has a ``from_config`` of its own, because it needs more than its settings: the samples stage must
    # be ``GeneratedTaskSamples``, which saves the results of the tasks. Its constructor gives the job size its
    # defaults. The stage also takes its ``designer_delay`` from the samples stage.
    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(record2sample, GeneratedTaskSamples):
            raise PluginConfigError(f"{cls.__name__} needs GeneratedTaskSamples, not {type(record2sample).__name__}")
        stage = cls(
            context,
            buffer_size=settings.buffer_size,
            job_samples=settings.job_samples,
            designer_delay=record2sample.designer_delay,
        )
        stage.settings = settings
        return stage

    def __init__(
        self,
        context: PipelineContext,
        *,
        buffer_size: int | None = None,
        job_samples: int | None = None,
        designer_delay: int = 0,
    ) -> None:
        job_samples = 1 if job_samples is None else job_samples
        buffer_size = max(DEFAULT_BUFFER_SIZE, job_samples) if buffer_size is None else buffer_size
        super().__init__(context, buffer_size, job_samples)
        if isinstance(designer_delay, bool) or not isinstance(designer_delay, int) or designer_delay < 0:
            raise PluginConfigError("designer_delay must be a non-negative integer")
        #: The rounds after which a generation's Designer replies train; 0 trains none.
        self.designer_delay = designer_delay
        # Without Designer replies, the data of a job is its samples in order, so the data of a job is the data of
        # its batches. The replies that a job carries depend on every round of its tasks, and the delayed sample
        # limit counts them, so a stage that carries them builds the data of each job at once.
        self.builds_job_data_in_batches = designer_delay == 0
        #: The delayed samples that a task job of the training component trains.
        self.delayed_sample_limit = context.delayed_sample_limit
        #: The scenario's samples as this trainer reads them, whose train counts name the rounds that trained.
        self.samples = context.samples
        #: The task store that holds the Designer replies (``designer_replies``); None with ``designer_delay`` 0.
        self.task_store: TaskStore | None = None
        if designer_delay > 0:
            if self.delayed_sample_limit is None:
                raise PluginConfigError(
                    "recipe.samples.designer_delay above 0 needs a training component whose task jobs train delayed samples"
                )
            if context.task_storage is None or context.samples is None:
                raise PluginConfigError(
                    "recipe.samples.designer_delay above 0 needs the task storage and the samples of a scenario"
                )
            self.task_store = context.task_storage.open(TASK_STORE_NAME)

    def make_job_data(self, samples: tuple[Sample, ...], data_id: str) -> JobData:
        return JobData(data_id, samples, delayed=self.delayed_samples(samples))

    def delayed_samples(self, samples: tuple[Sample, ...]) -> tuple[DelayedSample, ...]:
        """The Designer replies that the job data of ``samples`` carries, each with its advantage.

        The data carries the samples of ``designer(g)`` for each generation g whose carrier round has a task in
        ``samples`` and no task that a committed job trained, in generation order and then record ID order. Of
        those, it holds the ones that ``delayed_sample_limit`` keeps (``DelayedSampleLimit.trainable``), and logs
        the others. A generation without ``designer(g)``, which the generator did not take, carries nothing. With
        ``designer_delay`` 0 the result is empty.
        """
        if self.task_store is None or self.samples is None or self.delayed_sample_limit is None:
            return ()
        rounds = {number for sample in samples if (number := task_round(sample)) is not None}
        if not rounds:
            return ()
        train_rounds = train_rounds_of(self.task_store)
        carrying = [
            (round_number, generations)
            for round_number in sorted(rounds)
            if (generations := carried_generations(round_number, train_rounds, self.designer_delay))
        ]
        if not carrying:
            return ()
        # The train counts page every task of the scenario, so only a round that carries replies reads them.
        trained = trained_rounds(self.samples)
        carried: list[DelayedSample] = []
        for round_number, generations in carrying:
            if round_number in trained:
                continue
            for generation in generations:
                replies = designer_replies(self.task_store, generation)
                if replies is not None:
                    carried.extend(replies.samples)
        kept = self.delayed_sample_limit.trainable(carried)
        if len(kept) < len(carried):
            logger.warning(
                "scenario %r leaves %d of %d Designer replies out of a task job: the training component trains at "
                "most %d delayed samples, each from %s",
                self.scenario,
                len(carried) - len(kept),
                len(carried),
                self.delayed_sample_limit.count,
                self.delayed_sample_limit.distribution,
            )
        return kept

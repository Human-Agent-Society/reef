"""The ``generate_tasks`` items of the samples service: the generation rounds of a generated-task stage.

A trainer whose samples class is ``GeneratedTaskSamples`` runs rounds of task generation (``reef.samples.
generated_tasks``). Control keeps the stage: it decides when a round is due and which source sessions it takes, and
queues the round as one ``generate_tasks`` item (``QueuedGenerations``). It also queues an item that only sends the
generator the results of finished task jobs. The item names the samples class and its config, as the scenario's
mounted recipe gives them, the generation, and the record IDs of the round's source sessions.

The samples service builds the samples class, with its task generator, for the trainer of each item, and runs the
job with the class's ``GenerationRunner`` (``TaskGeneration``): it generates, checks and publishes the tasks in the
scenario's task store, and keeps no state between items. Control reads how the job ended, and reads the published
train tasks from the task store.

The items of one trainer share a serial key, so its generator gets one job at a time, also across a restart of
control and across samples replicas.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.job_data import TaskSample
from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_bool,
    read_object,
    read_optional_int,
    read_optional_object,
    read_optional_text,
    read_string,
    read_text,
    read_texts,
)
from reef.core.plugins import import_plugin_class
from reef.core.reports import Report
from reef.execution.jobs import Failed
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    GenerationRequests,
    GenerationRunner,
    generation_receipt,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GenerationSettings, generation_runner_of
from reef.samples.generated_tasks.training import TASK_STORE_NAME, published_train_tasks, readable_task_item
from reef.samples.service.making import (
    SAMPLES_QUEUE,
    SampleSources,
    ScenarioStores,
    class_reference,
    read_records,
    trainer_context,
    trainer_task_storage,
)
from reef.storage.coordination.contracts import WorkKind
from reef.storage.coordination.work_queue import JsonValue, WorkQueue
from reef.storage.data.tasks import TaskStore

logger = logging.getLogger(__name__)

#: The kind of the item that runs one job of a trainer's generation rounds.
GENERATE_TASKS_KIND = "generate_tasks"


@dataclass(frozen=True)
class TaskWork(Message):
    """The payload of a ``generate_tasks`` item: one job of the generation rounds of a trainer.

    JSON keys:

    - ``component`` (string): the non-empty name of the trainer's component.
    - ``trainer`` (string): the trainer's key in its scenario: empty for a scenario with one trainer, else
      ``component``. The job uses the trainer's task store.
    - ``samples`` (string): the samples class, a ``GeneratedTaskSamples``, as ``package.module:ClassName``.
    - ``samples_config`` (object): the config that the class parses in ``Samples.from_config``.
    - ``report_type`` (string or null): the recipe's report type, as ``package.module:ClassName``; null for a recipe
      without one.
    - ``generation`` (integer or null): the non-negative number of the generation to run; null for a job that only
      sends the generator the results that it has not received.
    - ``source_record_ids`` (list of string): the distinct IDs of the round's source records, in the order that the
      generator gets them; empty for a delivery, and for a generation without sources.
    - ``generation_settings`` (object or null): the settings of the recipe's generation runner
      (``GenerationSettings``). The service builds the runner from them and builds no samples class. Null, or no
      key, in an item of an older control, which the service runs with the samples class.

    Purpose: control writes it (``QueuedGenerations``); the samples service's ``TaskGeneration`` reads it.
    """

    component: str
    trainer: str
    samples: str
    samples_config: Mapping[str, JsonValue]
    report_type: str | None
    generation: int | None
    source_record_ids: tuple[str, ...] = ()
    generation_settings: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if not self.component or not self.samples:
            raise MessageError("task work names its component and its samples class")
        if self.trainer not in ("", self.component):
            raise MessageError("the trainer of task work is empty or its component")
        if self.generation is not None and self.generation < 0:
            raise MessageError("a generation number is non-negative")
        if self.generation is None and self.source_record_ids:
            raise MessageError("a delivery names no source record")
        if len(set(self.source_record_ids)) != len(self.source_record_ids):
            raise MessageError("the source record IDs of task work are distinct")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "component": self.component,
            "trainer": self.trainer,
            "samples": self.samples,
            "samples_config": dict(self.samples_config),
            "report_type": self.report_type,
            "generation": self.generation,
            "source_record_ids": list(self.source_record_ids),
            "generation_settings": None if self.generation_settings is None else dict(self.generation_settings),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_text(value, "component"),
            read_string(value, "trainer"),
            read_text(value, "samples"),
            read_object(value, "samples_config"),
            read_optional_text(value, "report_type"),
            read_optional_int(value, "generation"),
            read_texts(value, "source_record_ids", default=()),
            read_optional_object(value, "generation_settings"),
        )


@dataclass(frozen=True)
class GeneratedTasks(Message):
    """The result of a ``generate_tasks`` item: how its job ended.

    JSON keys:

    - ``generation`` (integer or null): the generation of the item's ``TaskWork``; null for a delivery.
    - ``is_complete`` (boolean): whether the generation is complete in the task store; true for a delivery.
    - ``error`` (string): empty, or the failure: of the generation's last attempt for an incomplete generation, why
      a complete generation ended after its failed attempts, or a delivery to the generator that failed.

    The train tasks that a complete generation published are in the task store; control reads them there.

    Purpose: ``TaskGeneration`` makes it from the runner's outcome; ``QueuedGenerations`` reads it.
    """

    generation: int | None
    is_complete: bool
    error: str

    def __post_init__(self) -> None:
        if self.generation is None and not self.is_complete:
            raise MessageError("a delivery is complete")
        if not self.is_complete and not self.error:
            raise MessageError("an incomplete generation names its error")

    def to_json(self) -> dict[str, JsonValue]:
        return {"generation": self.generation, "is_complete": self.is_complete, "error": self.error}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_optional_int(value, "generation"), read_bool(value, "is_complete"), read_string(value, "error")
        )


#: The kind of the samples queue that runs one job of a trainer's generation rounds.
GENERATE_TASKS_KIND_CONTRACT = WorkKind(
    GENERATE_TASKS_KIND,
    "Run one job of a trainer's task generation rounds: a generation, or a delivery of results to the generator.",
    TaskWork,
    GeneratedTasks,
    EmptyMessage,
)


class TaskGeneration:
    """Runs the job of a ``generate_tasks`` item.

    Values: ``sources`` opens the stores of each item's scenario. ``environ`` is the deployment's environment, which
    the samples class and its task generator read in ``from_config``, as they do when control builds them.
    Purpose: the samples service's ``SamplesWorker`` calls ``run`` for each ``generate_tasks`` item.
    """

    def __init__(self, sources: SampleSources, environ: Mapping[str, str]) -> None:
        self.sources = sources
        self.environ = environ

    def run(self, scenario: str, work: TaskWork) -> GeneratedTasks:
        """Run the job of ``work``, an item of ``scenario``: build the samples class for its trainer, read the
        source records that the scenario still holds, in order, and run the job with the class's runner on the
        trainer's task store.

        Raise ``TypeError`` for a class that is no ``GeneratedTaskSamples``. A runner that raises fails the item.
        """
        with self.sources.opened(scenario) as stores:
            task_store = trainer_task_storage(stores, work.trainer).open(TASK_STORE_NAME)
            if work.generation_settings is not None:
                # The runner and its generator come from the recipe's settings; no samples class is built.
                context = trainer_context(scenario, stores, work.trainer, None)
                settings = GenerationSettings.from_json(work.generation_settings)
                runner = generation_runner_of(scenario, task_store, settings, environ=self.environ)
            else:
                context, runner = self.class_runner(scenario, stores, work, task_store)
            if work.generation is None:
                delivered = asyncio.run(runner.run(DeliveryJob(receipt=DELIVERY_RECEIPT)))
                return GeneratedTasks(None, True, delivered.error)
            records = read_records(stores, context, work.source_record_ids)
            job = GenerationJob(
                receipt=generation_receipt(work.generation),
                generation=work.generation,
                source_records=tuple(
                    records[record_id] for record_id in work.source_record_ids if record_id in records
                ),
            )
            outcome = asyncio.run(runner.run(job))
            if not isinstance(outcome, GenerationOutcome):
                raise TypeError("a generation job ends with a GenerationOutcome")
            return GeneratedTasks(outcome.generation, outcome.is_complete, outcome.error)

    def class_runner(
        self, scenario: str, stores: ScenarioStores, work: TaskWork, task_store: TaskStore
    ) -> tuple[PipelineContext, GenerationRunner]:
        """The context and runner of an item without ``generation_settings``, which an older control wrote: built
        from the samples class that the item names. Raise ``TypeError`` for a class that is no
        ``GeneratedTaskSamples``."""
        samples_class = import_plugin_class(work.samples, GeneratedTaskSamples, setting="generate_tasks samples")
        report_type = (
            None
            if work.report_type is None
            else import_plugin_class(work.report_type, Report, setting="generate_tasks report_type")
        )
        context = trainer_context(scenario, stores, work.trainer, report_type)
        samples = samples_class.from_config(work.samples_config, context=context, environ=self.environ)
        if not isinstance(samples, GeneratedTaskSamples):
            raise TypeError(f"generate_tasks runs a GeneratedTaskSamples, not {type(samples).__name__}")
        return context, samples.generation_runner(scenario, task_store)


class QueuedGenerations(GenerationRequests):
    """Sends the generation and delivery jobs of one trainer's stage to the samples service as ``generate_tasks``
    items, one at a time, and reads how each ended.

    Values: ``queue`` holds the items. ``scenario``, ``component`` and ``trainer`` name the trainer, as ``TaskWork``
    does. ``samples_class`` is the ``package.module:ClassName`` of the trainer's ``GeneratedTaskSamples``, which the
    service builds from ``samples_config``; ``report_type`` is the
    trainer's report contract, or None. ``task_store`` is the trainer's task store, from which a complete generation's
    train tasks are read. ``sent`` is the item that runs and its job, or None. ``waiting`` holds the generation jobs
    that wait for it, in order. ``delivery_waits`` says whether a delivery waits for it. ``closed`` is set by
    ``close``.

    ``submit`` keeps the job and queues it when no item of this stage runs. A generation job sends the results first,
    so a waiting delivery goes out with it. ``poll`` reads the item that runs: when it ended, it gives the job's
    outcome and queues the next job. A finished item gives a ``GenerationOutcome`` with the train tasks that the store
    holds for the generation, or a ``DeliveryOutcome``; an item that failed for good, or that the queue no longer
    holds, gives ``Failed``.

    Purpose: control gives one to a generated-task stage with rounds when it has the samples queue
    (``reef.control.trainers.builder.send_samples``). The items that a restart leaves run before the new ones, as they
    share the serial key; the new stage does not read them, and reads their tasks from the store at its next start.
    """

    def __init__(
        self,
        queue: WorkQueue,
        scenario: str,
        *,
        component: str,
        trainer: str,
        samples_class: str,
        samples_config: Mapping[str, JsonValue],
        report_type: type[Report] | None,
        generation: GenerationSettings,
        task_store: TaskStore | None,
    ) -> None:
        self.queue = queue
        self.scenario = scenario
        self.component = component
        self.trainer = trainer
        self.samples_class = samples_class
        self.samples_config = dict(samples_config)
        self.report_type = report_type
        self.generation = generation
        self.task_store = task_store
        self.sent: tuple[str, GenerationJob | DeliveryJob] | None = None
        self.waiting: list[GenerationJob] = []
        self.delivery_waits = False
        self.closed = False

    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        if self.closed:
            return False
        if isinstance(job, DeliveryJob):
            self.delivery_waits = True
        else:
            self.waiting.append(job)
        self.send_next()
        return True

    def send_next(self) -> None:
        """Queue the next job when no item of this stage runs: the first waiting generation, else a waiting
        delivery."""
        if self.sent is not None:
            return
        job: GenerationJob | DeliveryJob
        if self.waiting:
            job = self.waiting.pop(0)
            generation: int | None = job.generation
            source_record_ids = tuple(dict.fromkeys(record.agent_record_id for record in job.source_records))
        elif self.delivery_waits:
            job, generation, source_record_ids = DeliveryJob(receipt=DELIVERY_RECEIPT), None, ()
        else:
            return
        # A generation sends the results that wait before it runs.
        self.delivery_waits = False
        work = TaskWork(
            self.component,
            self.trainer,
            self.samples_class,
            self.samples_config,
            None if self.report_type is None else class_reference(self.report_type),
            generation,
            source_record_ids,
            # The service builds the runner from these; the samples class above serves a service of the release
            # before, during a deploy.
            self.generation.to_json(),
        )
        serial_key = f"{GENERATE_TASKS_KIND}:{self.scenario}:{self.component}"
        item_id = f"{serial_key}:{uuid.uuid4().hex}"
        self.queue.append(
            GENERATE_TASKS_KIND_CONTRACT.new_work(
                SAMPLES_QUEUE, item_id, self.scenario, GENERATE_TASKS_KIND, work, serial_key=serial_key
            )
        )
        self.sent = (item_id, job)

    def poll(self) -> list[GenerationOutcome | DeliveryOutcome | Failed]:
        if self.sent is None:
            return []
        item_id, job = self.sent
        item = self.queue.read(SAMPLES_QUEUE, item_id)
        if item is not None and not item.final:
            return []
        self.sent = None
        result = None if item is None else GENERATE_TASKS_KIND_CONTRACT.result_of(item)
        outcome: GenerationOutcome | DeliveryOutcome | Failed
        if result is None:
            logger.error(
                "scenario %r: the samples service did not finish %s (%s): %s",
                self.scenario,
                job.receipt,
                item_id,
                "the queue no longer holds it" if item is None else item.error,
            )
            outcome = Failed(job.receipt)
        elif isinstance(job, DeliveryJob):
            outcome = DeliveryOutcome(receipt=job.receipt, error=result.error)
        else:
            outcome = GenerationOutcome(
                receipt=job.receipt,
                generation=job.generation,
                tasks=self.published_tasks(job.generation) if result.is_complete else (),
                is_complete=result.is_complete,
                error=result.error,
            )
        self.send_next()
        return [outcome]

    def published_tasks(self, generation: int) -> tuple[TaskSample, ...]:
        """The samples of the train tasks that ``generation`` published, from the trainer's task store; a task whose
        files cannot be read now is left out (``readable_task_item``)."""
        if self.task_store is None:
            return ()
        tasks = (
            readable_task_item(self.task_store, self.scenario, published, stored)
            for published, stored in published_train_tasks(self.task_store)
            if published == generation
        )
        return tuple(task for task in tasks if task is not None)

    def close(self) -> None:
        self.closed = True


__all__ = [
    "GENERATE_TASKS_KIND",
    "GENERATE_TASKS_KIND_CONTRACT",
    "GeneratedTasks",
    "QueuedGenerations",
    "TaskGeneration",
    "TaskWork",
]

"""The ``make_samples`` items of the samples service: the samples of record sets that control formed.

Control forms the record sets of a trainer and queues one ``make_samples`` item for a page of them. The item names
the samples class and its config, as the scenario's mounted recipe gives them, and the record IDs of each set. The
samples service reads the records, builds each set as the stage built it, and calls the class's ``make_samples`` for
each set (``SampleMaker``). It keeps no state of the trainer between items: control reads the result and holds or
ends each set. A class whose ``make_samples`` calls a model, as a judge does, gets its sets made on
``Samples.model_call_concurrency`` threads at once.

A ``make_samples`` item has a ``SampleWork`` payload and a ``MadeSamples`` result. A samples class that raises fails
the item, as a broken training contract fails a record selection.
"""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Self

from reef.core.job_data import Sample, sample_from_dict, sample_to_dict
from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_object,
    read_optional_text,
    read_string,
    read_text,
    read_texts,
    stored_object,
)
from reef.core.plugins import PluginConfigError, import_plugin_class
from reef.core.records_types import AgentRecord
from reef.core.reports import Report
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportCandidate, ReportContext, report_score
from reef.samples.service.records import TrainerRecords
from reef.samples.sets import RecordSet, SingleRecordSet
from reef.samples.trajectories import TrajectorySet
from reef.storage.coordination.contracts import WorkKind
from reef.storage.coordination.work_queue import JsonValue, WorkQueue
from reef.storage.data.tasks import ComponentTaskStorage, TaskStorage
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.samples import SampleStore
from reef.storage.scenario.store import ScenarioStorage

logger = logging.getLogger(__name__)

#: The queue of sample work.
SAMPLES_QUEUE = "samples"
#: The kind of the item that makes the samples of record sets that control formed.
MAKE_SAMPLES_KIND = "make_samples"
#: The kinds of record set that a ``make_samples`` item names, each built as its stage builds it.
SET_KINDS = ("record", "report", "trajectory")
#: What the samples service made of one record set.
SET_STATUSES = ("ready", "skipped", "missing")
#: The most record sets that one ``make_samples`` item holds; a step that forms more sets queues more items.
SETS_PER_ITEM = 32


@dataclass(frozen=True)
class SetToMake(Message):
    """One record set of a ``make_samples`` item: its ID, its kind, its records, and the call after a run.

    JSON keys:

    - ``set_id`` (string): the non-empty ID of the set in its stage.
    - ``kind`` (string): one of ``SET_KINDS``. ``record`` is a ``SingleRecordSet``: one record, whose ID is
      ``set_id``. ``trajectory`` is a ``TrajectorySet``: the calls of one run, oldest first, the last named
      ``set_id``. ``report`` is a ``ReportCandidate``: the calls of the report's trajectories in reference order, then
      the report, which is named ``set_id``.
    - ``record_ids`` (list of string): the non-empty, distinct IDs of the set's records, in the order of the set.
    - ``next_record_id`` (string or null): for a ``trajectory`` set, the ID of the call after the run that the class
      reads (``TrajectorySet.next_call``), which is not one of ``record_ids``; null when the class reads none, and
      for another kind. An item without the key has none.

    Purpose: control writes it in a ``SampleWork``; ``SampleMaker`` reads it and builds the set.
    """

    set_id: str
    kind: str
    record_ids: tuple[str, ...]
    next_record_id: str | None = None

    def __post_init__(self) -> None:
        if not self.set_id:
            raise MessageError("a set to make names its set_id")
        if self.kind not in SET_KINDS:
            raise MessageError(f"a set kind is one of {SET_KINDS}, not {self.kind!r}")
        if not self.record_ids or len(set(self.record_ids)) != len(self.record_ids):
            raise MessageError("a set to make holds one or more distinct record IDs")
        if self.kind == "record" and len(self.record_ids) != 1:
            raise MessageError("a record set of kind record holds one record")
        if self.record_ids[-1] != self.set_id:
            raise MessageError("a set to make is named after its last record")
        if self.next_record_id is not None and (self.kind != "trajectory" or self.next_record_id in self.record_ids):
            raise MessageError("only a trajectory set names a next record, and it is not one of the set's records")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "set_id": self.set_id,
            "kind": self.kind,
            "record_ids": list(self.record_ids),
            "next_record_id": self.next_record_id,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_text(value, "set_id"),
            read_text(value, "kind"),
            read_texts(value, "record_ids"),
            read_optional_text(value, "next_record_id"),
        )


@dataclass(frozen=True)
class SampleWork(Message):
    """The payload of a ``make_samples`` item: the record sets of one trainer, and the samples class that makes their
    samples.

    JSON keys:

    - ``component`` (string): the non-empty name of the trainer's component.
    - ``trainer`` (string): the trainer's key in its scenario: empty for a scenario with one trainer, else
      ``component``. The samples class reads the task stores and the samples of that trainer.
    - ``samples`` (string): the samples class, as ``package.module:ClassName``.
    - ``samples_config`` (object): the config that the class parses in ``Samples.from_config``.
    - ``report_type`` (string or null): the recipe's report type, as ``package.module:ClassName``; null for a recipe
      without one.
    - ``sets`` (list of object): one or more ``SetToMake`` with distinct set IDs.
    - ``source`` (string or null, optional): the digest of the recipe source that ``samples`` is a class of
      (``reef.control.recipe.sources``); null or absent for an installed class. Only a sample worker builds such a
      class (``SampleMaker``).

    Purpose: control writes it for a page of the record sets that a trainer's stage formed; the samples service's
    ``SampleMaker`` reads it.
    """

    component: str
    trainer: str
    samples: str
    samples_config: Mapping[str, JsonValue]
    report_type: str | None
    sets: tuple[SetToMake, ...]
    source: str | None = None

    def __post_init__(self) -> None:
        if not self.component or not self.samples:
            raise MessageError("sample work names its component and its samples class")
        if self.trainer not in ("", self.component):
            raise MessageError("the trainer of sample work is empty or its component")
        if not self.sets:
            raise MessageError("sample work holds one or more sets")
        set_ids = [record_set.set_id for record_set in self.sets]
        if len(set(set_ids)) != len(set_ids):
            raise MessageError("the sets of sample work have distinct IDs")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "component": self.component,
            "trainer": self.trainer,
            "samples": self.samples,
            "samples_config": dict(self.samples_config),
            "report_type": self.report_type,
            "sets": [record_set.to_json() for record_set in self.sets],
            **({} if self.source is None else {"source": self.source}),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        sets = value.get("sets")
        if not isinstance(sets, list):
            raise MessageError("sets must be a list")
        return cls(
            read_text(value, "component"),
            read_string(value, "trainer"),
            read_text(value, "samples"),
            read_object(value, "samples_config"),
            read_optional_text(value, "report_type"),
            tuple(SetToMake.from_json(stored_object(record_set, "a set")) for record_set in sets),
            read_optional_text(value, "source"),
        )


@dataclass(frozen=True)
class MadeSet(Message):
    """What the samples service made of one record set.

    JSON keys:

    - ``set_id`` (string): the non-empty ID of the set, as the ``SetToMake`` named it.
    - ``status`` (string): one of ``SET_STATUSES``. ``ready``: the samples class made one or more samples.
      ``skipped``: the class made none, so the set cannot train. ``missing``: the scenario no longer holds a record of
      the set, so the class was not asked.
    - ``samples`` (list of object): the samples of a ``ready`` set, each as ``sample_to_dict`` writes it; empty for
      another status.

    Purpose: ``SampleMaker`` makes it; control holds a ready set and ends another.
    """

    set_id: str
    status: str
    samples: tuple[Sample, ...] = ()

    def __post_init__(self) -> None:
        if not self.set_id:
            raise MessageError("a made set names its set_id")
        if self.status not in SET_STATUSES:
            raise MessageError(f"a made set's status is one of {SET_STATUSES}, not {self.status!r}")
        if (self.status == "ready") != bool(self.samples):
            raise MessageError("a ready set holds one or more samples, and a set of another status holds none")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "set_id": self.set_id,
            "status": self.status,
            "samples": [sample_to_dict(sample) for sample in self.samples],
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        samples = value.get("samples")
        if not isinstance(samples, list):
            raise MessageError("samples must be a list")
        try:
            made = tuple(sample_from_dict(stored_object(sample, "a sample")) for sample in samples)
        except (KeyError, TypeError, ValueError) as exc:
            raise MessageError(f"a made sample does not read back: {exc}") from exc
        return cls(read_text(value, "set_id"), read_text(value, "status"), made)


@dataclass(frozen=True)
class MadeSamples(Message):
    """The result of a ``make_samples`` item: what the samples service made of each of its sets.

    JSON keys:

    - ``sets`` (list of object): one ``MadeSet`` for each set of the item's ``SampleWork``, in the same order.

    Purpose: ``SampleMaker`` makes it, the samples service stores it, and control reads it.
    """

    sets: tuple[MadeSet, ...]

    def to_json(self) -> dict[str, JsonValue]:
        return {"sets": [made.to_json() for made in self.sets]}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        sets = value.get("sets")
        if not isinstance(sets, list):
            raise MessageError("sets must be a list")
        return cls(tuple(MadeSet.from_json(stored_object(made, "a made set")) for made in sets))


#: The kind of the samples queue that makes the samples of record sets.
MAKE_SAMPLES_KIND_CONTRACT = WorkKind(
    MAKE_SAMPLES_KIND,
    "Make the samples of record sets that control formed, with the samples class that the item names.",
    SampleWork,
    MadeSamples,
    EmptyMessage,
)


@dataclass(frozen=True)
class ScenarioStores:
    """The stores of one scenario that a ``make_samples`` item reads.

    Values: ``records`` is the record store, ``tasks`` opens the scenario's task stores, and ``samples`` is the
    scenario's sample store, or None for a scenario without one: then only the scenario's own records are read.
    Purpose: ``SampleSources.opened`` gives it to ``SampleMaker``.
    """

    records: RecordStore
    tasks: TaskStorage
    samples: SampleStore | None


class SampleSources(ABC):
    """Opens the stores of a scenario for the samples service.

    Purpose: the process that runs the samples service gives one to its ``SampleMaker``.
    """

    @abstractmethod
    def opened(self, scenario: str) -> AbstractContextManager[ScenarioStores]:
        """The stores of ``scenario``, open until the block ends."""


class SampleWorkers(ABC):
    """Runs the samples class of a ``make_samples`` item out of the samples service's process, where the deployment
    runs its recipes (``reef.control.recipe.host``).

    Operations: ``make(scenario, work, records)`` returns what the class of ``work`` makes of each set of ``work``, in
    the order of its sets, as ``made_set`` defines it; ``records`` holds the records of the sets by ID. It raises as
    the class raised, and raises another error when the place where the class runs fails. ``close`` ends every place
    that it started. Purpose: a ``SampleMaker`` with one never imports a recipe's samples class.
    """

    @abstractmethod
    def make(self, scenario: str, work: SampleWork, records: Mapping[str, AgentRecord]) -> MadeSamples:
        """What the samples class of ``work`` makes of its sets."""

    @abstractmethod
    def close(self) -> None:
        """End every place that this object started."""


class SampleMaker:
    """Makes the samples of a ``make_samples`` item.

    Values: ``sources`` opens the stores of each item's scenario. ``environ`` is the deployment's environment, which
    the samples class reads in ``from_config``, as it does when control builds it. ``workers`` runs the samples class
    out of this process (``SampleWorkers``), or is None to run it here.
    Purpose: the samples service's ``SamplesWorker`` calls ``make`` for each ``make_samples`` item.
    """

    def __init__(
        self, sources: SampleSources, environ: Mapping[str, str], workers: SampleWorkers | None = None
    ) -> None:
        self.sources = sources
        self.environ = environ
        self.workers = workers

    def make(self, scenario: str, work: SampleWork) -> MadeSamples:
        """The samples of each set of ``work``, a ``make_samples`` item of ``scenario``, in the order of its sets.

        The class is built for the trainer of ``work``, with the trainer's task stores and samples. A set whose
        records, or next record, the scenario no longer holds is ``missing``. A class with a positive
        ``model_call_concurrency`` makes that many sets at once. A class that raises fails the item. With ``workers``,
        this process reads the records of the sets, and the workers make the samples. Without them, an item of a
        recipe source fails: this process never imports uploaded code.
        """
        if self.workers is not None:
            with self.sources.opened(scenario) as stores:
                records = read_records(
                    stores, trainer_context(scenario, stores, work.trainer, None), work_records(work)
                )
            return self.workers.make(scenario, work, records)
        if work.source is not None:
            raise PluginConfigError(
                f"{work.samples} is a class of recipe source {work.source}, and this samples service makes samples in "
                "its own process: the deployment sets reef.recipe_host"
            )
        samples_class = import_plugin_class(work.samples, Samples, setting="make_samples samples")
        report_type = (
            None
            if work.report_type is None
            else import_plugin_class(work.report_type, Report, setting="make_samples report_type")
        )
        with self.sources.opened(scenario) as stores:
            context = trainer_context(scenario, stores, work.trainer, report_type)
            samples = samples_class.from_config(work.samples_config, context=context, environ=self.environ)
            records = read_records(stores, context, work_records(work))
            if samples.model_call_concurrency <= 0:
                return MadeSamples(
                    tuple(made_set(samples, record_set, records, report_type) for record_set in work.sets)
                )
            with ThreadPoolExecutor(
                max_workers=samples.model_call_concurrency, thread_name_prefix="make-samples"
            ) as threads:
                made = threads.map(lambda record_set: made_set(samples, record_set, records, report_type), work.sets)
                return MadeSamples(tuple(made))


def work_records(work: SampleWork) -> list[str]:
    """The IDs of the records of the sets of ``work``, and of their next records."""
    record_ids = [record_id for record_set in work.sets for record_id in record_set.record_ids]
    return record_ids + [record_set.next_record_id for record_set in work.sets if record_set.next_record_id]


def trainer_task_storage(stores: ScenarioStores, trainer: str) -> TaskStorage:
    """The task storage of the trainer ``trainer`` of a scenario with ``stores`` (empty for a scenario with one
    trainer)."""
    return stores.tasks if not trainer else ComponentTaskStorage(stores.tasks, trainer)


def trainer_context(
    scenario: str, stores: ScenarioStores, trainer: str, report_type: type[Report] | None
) -> PipelineContext:
    """The context in which the samples service builds the samples class of the trainer ``trainer`` of ``scenario``
    (empty for a scenario with one trainer): the reads of the trainer's task stores and samples, and a reader of its
    records (``TrainerRecords``) when the scenario has a sample store. The class gets no store."""
    return PipelineContext(
        scenario=scenario,
        report_type=report_type,
        task_reads=trainer_task_storage(stores, trainer),
        sample_listing=stores.samples,
        trainer=trainer,
        records=None if stores.samples is None else TrainerRecords(stores.records, stores.samples),
    )


def read_records(
    stores: ScenarioStores, context: PipelineContext, record_ids: Sequence[str]
) -> Mapping[str, AgentRecord]:
    """The records of ``record_ids`` that the trainer of ``context`` reads, by ID: from ``context.records``, else from
    the scenario's record store. A record that neither holds is left out."""
    if context.records is None:
        return stores.records.read_many(context.scenario, list(record_ids))
    return context.records.read_many(list(record_ids))


def made_set(
    samples: Samples, record_set: SetToMake, records: Mapping[str, AgentRecord], report_type: type[Report] | None
) -> MadeSet:
    """What ``samples`` makes of ``record_set``, whose records and next record ``records`` holds by ID: ``missing``
    when it lacks one."""
    held = [records[record_id] for record_id in record_set.record_ids if record_id in records]
    next_call = None if record_set.next_record_id is None else records.get(record_set.next_record_id)
    if len(held) != len(record_set.record_ids) or (record_set.next_record_id is not None and next_call is None):
        logger.warning("the samples service makes no sample of set %s: a record of it is gone", record_set.set_id)
        return MadeSet(record_set.set_id, "missing")
    result = samples.make_samples(built_set(record_set, held, next_call, report_type))
    if not result.samples:
        return MadeSet(record_set.set_id, "skipped")
    return MadeSet(record_set.set_id, "ready", result.samples)


def built_set(
    record_set: SetToMake,
    records: Sequence[AgentRecord],
    next_call: AgentRecord | None,
    report_type: type[Report] | None,
) -> RecordSet:
    """The record set that ``record_set`` names, of its ``records`` in order and the run's ``next_call``, as its stage
    builds it: a report's payload is parsed by ``report_type`` and scored by ``report_score``."""
    if record_set.kind == "record":
        return SingleRecordSet(set_id=record_set.set_id, record=records[0])
    if record_set.kind == "trajectory":
        return TrajectorySet(set_id=record_set.set_id, calls=tuple(records), next_call=next_call)
    report = records[-1]
    parsed = None if report_type is None else report_type.from_dict(report.payload)
    context = ReportContext(report, report_score(report), tuple(records[:-1]), parsed)
    return ReportCandidate(set_id=record_set.set_id, context=context)


def class_reference(declared: type) -> str:
    """The ``package.module:ClassName`` of the class ``declared``, as ``import_plugin_class`` reads it."""
    return f"{declared.__module__}:{declared.__qualname__}"


def set_to_make(record_set: RecordSet) -> SetToMake:
    """``record_set``, a set that a stage formed, as a ``make_samples`` item names it. Raise ``TypeError`` for a set
    of a kind that the item cannot name."""
    next_call = None
    if isinstance(record_set, ReportCandidate):
        kind = "report"
    elif isinstance(record_set, TrajectorySet):
        kind, next_call = "trajectory", record_set.next_call
    elif isinstance(record_set, SingleRecordSet):
        kind = "record"
    else:
        raise TypeError(f"a make_samples item names no record set of type {type(record_set).__name__}")
    next_record_id = None if next_call is None else next_call.agent_record_id
    return SetToMake(str(record_set.set_id), kind, record_set.record_ids(), next_record_id)


class QueuedSampleSets:
    """Sends the record sets of one trainer to the samples service as ``make_samples`` items, and reads the results.

    Values: ``queue`` holds the items. ``scenario``, ``component`` and ``trainer`` name the trainer, as
    ``SampleWork`` does. ``samples_class`` is the ``package.module:ClassName`` of the trainer's samples class, which
    the service builds from ``samples_config`` for the trainer, from the recipe source ``source`` when it is not None;
    ``report_type`` is the trainer's report contract, or None. ``unsent`` holds the sets that ``keep`` took, in the
    order of ``keep``. ``sent`` holds the sets of each item that control queued and has not read, by item ID.

    ``keep`` takes sets, and ``flush`` queues the kept sets, at most ``SETS_PER_ITEM`` in one item.
    ``take_results`` reads the items that ended and returns each set with what the service made of it: a finished
    item gives each set's ``MadeSet``, and a failed item a ``skipped`` one for each of its sets. An item that the
    queue no longer holds sends its sets again.

    Purpose: control's training pipeline holds one when its process does not run the samples service, or when the
    trainer's samples class calls a model (``reef.control.trainers.builder.send_samples``). It queues the sets of the
    recipe's ``RequestSamples`` decisions and gives the results back as ``SamplesMade`` events. The items that a
    restart leaves are not read: the trainer reads its records again, and the stage forms the sets again and asks
    again.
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
        source: str | None = None,
    ) -> None:
        self.queue = queue
        self.scenario = scenario
        self.component = component
        self.trainer = trainer
        self.samples_class = samples_class
        self.samples_config = dict(samples_config)
        self.report_type = report_type
        self.source = source
        self.unsent: list[SetToMake] = []
        self.sent: dict[str, tuple[SetToMake, ...]] = {}

    def keep(self, sets: tuple[SetToMake, ...]) -> None:
        """Keep ``sets`` for the next ``flush``."""
        self.unsent.extend(sets)

    def flush(self) -> None:
        """Queue the kept sets, at most ``SETS_PER_ITEM`` in one item."""
        unsent, self.unsent = self.unsent, []
        for start in range(0, len(unsent), SETS_PER_ITEM):
            sets = tuple(unsent[start : start + SETS_PER_ITEM])
            work = SampleWork(
                self.component,
                self.trainer,
                self.samples_class,
                self.samples_config,
                None if self.report_type is None else class_reference(self.report_type),
                sets,
                self.source,
            )
            item_id = f"{MAKE_SAMPLES_KIND}:{self.scenario}:{self.component}:{uuid.uuid4().hex}"
            self.queue.append(
                MAKE_SAMPLES_KIND_CONTRACT.new_work(SAMPLES_QUEUE, item_id, self.scenario, MAKE_SAMPLES_KIND, work)
            )
            self.sent[item_id] = sets

    def take_results(self) -> tuple[tuple[SetToMake, MadeSet], ...]:
        """Each set of the items that ended since the last call, with what the service made of it, in item order."""
        if not self.sent:
            return ()
        items = {item.id: item for item in self.queue.read_items(SAMPLES_QUEUE, list(self.sent))}
        results: list[tuple[SetToMake, MadeSet]] = []
        for item_id in list(self.sent):
            item = items.get(item_id)
            if item is not None and not item.final:
                continue
            sets = self.sent.pop(item_id)
            if item is None:
                self.unsent.extend(sets)
                continue
            result = MAKE_SAMPLES_KIND_CONTRACT.result_of(item)
            if result is None:
                logger.error(
                    "scenario %r: the samples service failed %s, so its %d record sets do not train: %s",
                    self.scenario,
                    item_id,
                    len(sets),
                    item.error,
                )
                made: dict[str, MadeSet] = {}
            else:
                made = {made_set.set_id: made_set for made_set in result.sets}
            results.extend((sent, made.get(sent.set_id) or MadeSet(sent.set_id, "skipped")) for sent in sets)
        return tuple(results)


class StoredSampleSources(SampleSources):
    """Opens a session of each scenario from its storage, and closes it when the block ends.

    Values: ``storage`` is the deployment's scenario storage, without the data sync of a session that a scenario
    opens when it loads. Purpose: the process that runs the samples service gives it to its ``SampleMaker``.
    """

    def __init__(self, storage: ScenarioStorage) -> None:
        self.storage = storage

    @contextmanager
    def opened(self, scenario: str) -> Iterator[ScenarioStores]:
        session = self.storage.open(scenario)
        try:
            yield ScenarioStores(session.records, session.tasks, self.storage.sample_store(scenario, session))
        finally:
            session.close()


__all__ = [
    "MAKE_SAMPLES_KIND",
    "MAKE_SAMPLES_KIND_CONTRACT",
    "SAMPLES_QUEUE",
    "SETS_PER_ITEM",
    "SET_KINDS",
    "SET_STATUSES",
    "MadeSamples",
    "MadeSet",
    "QueuedSampleSets",
    "SampleMaker",
    "SampleSources",
    "SampleWork",
    "SampleWorkers",
    "ScenarioStores",
    "SetToMake",
    "StoredSampleSources",
    "built_set",
    "made_set",
    "read_records",
    "set_to_make",
    "trainer_context",
    "trainer_task_storage",
    "work_records",
]

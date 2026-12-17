"""Queue contracts for record selection, sample creation and generated tasks.

Control runs selections. The samples service makes the requested sets and
generates tasks. Each selection reports progress for its current attempt.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.protocol.base import JsonValue
from reef.protocol.message import (
    EmptyMessage,
    Message,
    MessageError,
    read_bool,
    read_int,
    read_number,
    read_object,
    read_optional_int,
    read_optional_number,
    read_optional_object,
    read_optional_text,
    read_string,
    read_text,
    read_texts,
    stored_object,
)
from reef.protocol.queue import HELD_STATES, QueueContract, WorkItem, WorkKind
from reef.protocol.samples import Sample, sample_from_dict, sample_to_dict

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
        if not isinstance(self.set_id, str) or not self.set_id:
            raise MessageError("a set to make names its set_id")
        if self.kind not in SET_KINDS:
            raise MessageError(f"a set kind is one of {SET_KINDS}, not {self.kind!r}")
        if (
            not self.record_ids
            or not all(isinstance(record, str) and record for record in self.record_ids)
            or len(set(self.record_ids)) != len(self.record_ids)
        ):
            raise MessageError("a set to make holds one or more distinct record IDs")
        if self.kind == "record" and len(self.record_ids) != 1:
            raise MessageError("a record set of kind record holds one record")
        if self.record_ids[-1] != self.set_id:
            raise MessageError("a set to make is named after its last record")
        if self.next_record_id is not None and (
            not isinstance(self.next_record_id, str)
            or not self.next_record_id
            or self.kind != "trajectory"
            or self.next_record_id in self.record_ids
        ):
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
        if (
            not isinstance(self.component, str)
            or not self.component
            or not isinstance(self.samples, str)
            or not self.samples
        ):
            raise MessageError("sample work names its component and its samples class")
        if not isinstance(self.samples_config, Mapping):
            raise MessageError("samples_config must be a JSON object")
        read_optional_text({"report_type": self.report_type}, "report_type")
        if self.trainer not in ("", self.component):
            raise MessageError("the trainer of sample work is empty or its component")
        read_optional_text({"source": self.source}, "source")
        if not self.sets or not all(isinstance(entry, SetToMake) for entry in self.sets):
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
        if not isinstance(self.set_id, str) or not self.set_id:
            raise MessageError("a made set names its set_id")
        if self.status not in SET_STATUSES:
            raise MessageError(f"a made set's status is one of {SET_STATUSES}, not {self.status!r}")
        if not all(isinstance(sample, Sample) for sample in self.samples):
            raise MessageError("a made set holds trajectory or task samples")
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

    def __post_init__(self) -> None:
        if not all(isinstance(entry, MadeSet) for entry in self.sets):
            raise MessageError("sets must contain made sets")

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
        if (
            not isinstance(self.component, str)
            or not self.component
            or not isinstance(self.samples, str)
            or not self.samples
        ):
            raise MessageError("task work names its component and its samples class")
        if not isinstance(self.samples_config, Mapping):
            raise MessageError("samples_config must be a JSON object")
        read_optional_text({"report_type": self.report_type}, "report_type")
        if self.trainer not in ("", self.component):
            raise MessageError("the trainer of task work is empty or its component")
        if self.generation is not None and (type(self.generation) is not int or self.generation < 0):
            raise MessageError("a generation number is non-negative")
        if self.generation_settings is not None and not isinstance(self.generation_settings, Mapping):
            raise MessageError("generation_settings must be a JSON object")
        if self.generation is None and self.source_record_ids:
            raise MessageError("a delivery names no source record")
        if not all(isinstance(record, str) and record for record in self.source_record_ids) or len(
            set(self.source_record_ids)
        ) != len(self.source_record_ids):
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
        read_optional_int({"generation": self.generation}, "generation")
        read_bool({"is_complete": self.is_complete}, "is_complete")
        read_string({"error": self.error}, "error")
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


#: The kind of the item that makes samples of a trainer's new records.
RECORD_SELECTION_KIND = "record_selection"


#: The sources that request a selection: accepted records, a data sync, a commit, a scenario reload, background
#: work that still runs, a set that waits for time, the samples service's end of a ``make_samples`` or
#: ``generate_tasks`` item, and the delete of the scenario, after which the selection makes nothing.
TRIGGERS = ("records", "data", "commit", "reload", "background", "due", "made", "delete")


#: The start of the metadata key that holds when a trigger first requested a selection: ``trigger:<name>``.
TRIGGER_METADATA_PREFIX = "trigger:"
TRIGGER_METADATA_KEYS = frozenset(f"{TRIGGER_METADATA_PREFIX}{trigger}" for trigger in TRIGGERS)
TRIGGER_METADATA_PATTERN = f"{TRIGGER_METADATA_PREFIX}<name>"
#: The metadata key that holds the counts so far of the attempt that runs (``SelectionProgress``).
PROGRESS_METADATA_KEY = "progress"
#: The metadata key that holds the wait, in seconds, before a selection's look at background work.
BACKGROUND_POLL_METADATA_KEY = "background_poll_seconds"


@dataclass(frozen=True)
class RecordSelection(Message):
    """The payload of a ``record_selection`` item: the trainer whose new records to make samples of.

    JSON keys:

    - ``scenario`` (string): the non-empty name of the item's scenario. It is written but not read: readers use the
      item's scenario, and the key stays so that the stored JSON does not change.
    - ``component`` (string): the non-empty name of the trainer's component.

    Purpose: control and the samples service store it in ``request_selection``; the samples service's
    ``SamplesWorker`` and control's sample processing pages (``reef.control.operations.sample_processing``) read it.
    """

    scenario: str
    component: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.scenario, str)
            or not self.scenario
            or not isinstance(self.component, str)
            or not self.component
        ):
            raise MessageError("a record selection names its scenario and its component")

    def to_json(self) -> dict[str, JsonValue]:
        return {"scenario": self.scenario, "component": self.component}

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(read_text(value, "scenario"), read_text(value, "component"))


@dataclass(frozen=True)
class SelectionProgress(Message):
    """The counts so far of one attempt of a selection: the object in a ``record_selection`` item's
    ``metadata["progress"]``.

    JSON keys:

    - ``attempt`` (integer): the attempt that wrote the counts, from 1.
    - ``records_read`` (integer): the records that the attempt read so far, from 0.
    - ``samples_created`` (integer): the samples that the attempt stored so far, from 0.
    - ``at`` (number): when the attempt wrote the counts, in seconds since the epoch.

    Purpose: the samples service writes it in ``ItemSelection.progress``; control's ``running_progress`` reads it for
    the sample processing pages.
    """

    attempt: int
    records_read: int
    samples_created: int
    at: float

    def __post_init__(self) -> None:
        read_int({"attempt": self.attempt}, "attempt", minimum=1)
        read_int({"records_read": self.records_read}, "records_read")
        read_int({"samples_created": self.samples_created}, "samples_created")
        read_number({"at": self.at}, "at")

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "attempt": self.attempt,
            "records_read": self.records_read,
            "samples_created": self.samples_created,
            "at": self.at,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        return cls(
            read_int(value, "attempt", minimum=1),
            read_int(value, "records_read"),
            read_int(value, "samples_created"),
            read_number(value, "at"),
        )


def selection_key(scenario: str, component: str) -> str:
    """The ``serial_key`` of the record selection of one trainer."""
    return f"{RECORD_SELECTION_KIND}:{scenario}:{component}"


def selection_triggers(item: WorkItem) -> list[JsonValue]:
    """The triggers of the selection ``item``, each ``{"name", "at"}``, oldest first; empty for an older item."""
    found = sorted(
        (at, name.removeprefix(TRIGGER_METADATA_PREFIX))
        for name, at in item.metadata.items()
        if name.startswith(TRIGGER_METADATA_PREFIX) and isinstance(at, (int, float))
    )
    return [{"name": name, "at": at} for at, name in found]


def running_progress(item: WorkItem) -> SelectionProgress | None:
    """The counts so far of the attempt of the selection ``item`` that runs now; None when ``item`` is not held or
    its attempt wrote no counts yet. The counts of an earlier attempt do not count."""
    progress = item.metadata.get(PROGRESS_METADATA_KEY)
    if item.state not in HELD_STATES or not isinstance(progress, dict):
        return None
    counts = SelectionProgress.from_json(progress)
    return counts if counts.attempt == item.attempt_count else None


@dataclass(frozen=True)
class ProducedSamples(Message):
    """The result of a ``record_selection`` item: what one record selection did.

    Every stored result has ``changed`` and ``background``. A result of an older release can lack the other four
    keys, and a missing key reads as null. The counts describe this completed attempt only, not earlier failed
    attempts.

    JSON keys:

    - ``changed`` (boolean): whether the selection gave the trainer something new to build a job from: a new stored
      sample or a new training request. It is true when ``samples_created`` is more than 0.
    - ``background`` (boolean): whether background work of the stages still runs, so that the samples service looks
      again later.
    - ``records_read`` (integer or null): the records that the attempt replayed, ignored records included, from 0;
      null when unavailable.
    - ``samples_created`` (integer or null): the samples that the attempt inserted, from 0; null when unavailable.
    - ``due_in_seconds`` (number or null): the seconds, finite and from 0, until a set that waits for time alone is
      due, such as a trajectory at the end of its idle time; null when no set waits for time.
    - ``record_sequences`` (list of integer or null): ``[first, last]``, the first and last data sequence of the
      scenario's own records that the attempt read, with ``1 <= first <= last``; null when it read none of them.

    Purpose: the samples service makes it in ``SampleProducers.produce`` and its ``SamplesWorker`` stores it; control's
    ``StoreChangesWatcher`` wakes the trainer's worker only when ``changed`` is true, and the sample processing pages
    show it.
    """

    changed: bool
    background: bool
    records_read: int | None = None
    samples_created: int | None = None
    due_in_seconds: float | None = None
    record_sequences: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        for count in (self.records_read, self.samples_created):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("sample processing counts must be non-negative integers or None")
        due = self.due_in_seconds
        if due is not None and (isinstance(due, bool) or not isinstance(due, (int, float)) or not 0 <= due < math.inf):
            raise ValueError("due_in_seconds must be a non-negative finite number or None")
        if not isinstance(self.changed, bool) or not isinstance(self.background, bool):
            raise TypeError("changed and background are booleans")
        if self.samples_created and not self.changed:
            raise ValueError("new samples must change the trainer's input")
        if self.record_sequences is not None:
            first, last = self.record_sequences
            if not 1 <= first <= last:
                raise ValueError("record_sequences is a pair of positive sequences, the first not after the last")

    def to_json(self) -> dict[str, JsonValue]:
        sequences = self.record_sequences
        return {
            "changed": self.changed,
            "background": self.background,
            "records_read": self.records_read,
            "samples_created": self.samples_created,
            "due_in_seconds": self.due_in_seconds,
            "record_sequences": None if sequences is None else list(sequences),
        }

    @classmethod
    def from_json(cls, value: Mapping[str, JsonValue]) -> Self:
        sequences = value.get("record_sequences")
        pair: tuple[int, int] | None = None
        if isinstance(sequences, list) and len(sequences) == 2:
            first, last = sequences
            if type(first) is int and type(last) is int:
                pair = (first, last)
        if sequences is not None and pair is None:
            raise MessageError("record_sequences must be a pair of integers or null")
        fields = (
            read_bool(value, "changed"),
            read_bool(value, "background"),
            read_optional_int(value, "records_read"),
            read_optional_int(value, "samples_created"),
            read_optional_number(value, "due_in_seconds"),
        )
        try:
            return cls(*fields, record_sequences=pair)
        except ValueError as exc:
            raise MessageError(str(exc)) from exc


#: The kind of the samples queue that makes the samples of a trainer's new records.
RECORD_SELECTION_KIND_CONTRACT = WorkKind(
    RECORD_SELECTION_KIND,
    "Make samples of the records that one trainer has not used yet, and store them as data items of the scenario.",
    RecordSelection,
    ProducedSamples,
    EmptyMessage,
)

#: The samples queue: control and the samples service ask for selections, which control runs; control asks for the
#: samples of record sets and for the jobs of generation rounds, which the samples service runs.
SAMPLES_CONTRACT = QueueContract(
    SAMPLES_QUEUE,
    "The record selections of each trainer, one at a time per trainer, each of which turns new records into "
    "samples; the samples of record sets that control formed; and the jobs of a trainer's task generation rounds, "
    "one at a time per trainer.",
    producers=("control", "samples"),
    consumers=("control", "samples"),
    kinds=(RECORD_SELECTION_KIND_CONTRACT, MAKE_SAMPLES_KIND_CONTRACT, GENERATE_TASKS_KIND_CONTRACT),
    metadata={
        TRIGGER_METADATA_PATTERN: "A number: when the trigger <name> (one of TRIGGERS) first asked for the "
        "selection, in seconds since the epoch. The sample processing pages list them, and the samples service "
        "drops a deleted scenario when the trigger delete asked.",
        PROGRESS_METADATA_KEY: "A SelectionProgress: the counts so far of the attempt that runs. The sample "
        "processing pages show the counts of the current attempt.",
        BACKGROUND_POLL_METADATA_KEY: "A number: the seconds that the selection waited before it looked again at "
        "background work. The samples worker doubles it for the next look while nothing changes.",
    },
)


def service_item_component(item: WorkItem) -> str:
    """The component of the trainer that ``item``, a ``make_samples`` or ``generate_tasks`` item, works for."""
    if item.kind == GENERATE_TASKS_KIND:
        return GENERATE_TASKS_KIND_CONTRACT.payload_of(item).component
    return MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).component

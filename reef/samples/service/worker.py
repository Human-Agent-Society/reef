"""The ``samples`` queue: control's record selections, and the samples that the samples service makes for them.

Control does not make samples on the training path. When a scenario accepts records, and after each commit, control
adds a ``record_selection`` item for each trainer that trains to the ``samples`` queue. A ``SamplesWorker`` in the
control process takes the item and has a ``SampleProducers`` run the trainer's step: the trainer's stage reads the new
records and forms record sets, and the samples become data items that the scenario uses. Control's trainer reads
them and builds jobs from them. Slow work (judges, task generation, and the rollouts of generated tasks) never holds
the training path.

The samples of the record sets come from the samples service. Control queues them as ``make_samples`` items
(``reef.samples.service.making``), and a ``SamplesWorker`` given a ``SampleMaker`` makes them. A process that runs
control and the samples service makes the samples of a class that calls no model in its selections. The generation
rounds of a generated-task stage are ``generate_tasks`` items (``reef.samples.service.generating``), which a
``SamplesWorker`` given a ``TaskGeneration`` runs. When an item of either kind ends, that worker asks for the next
selection of its trainer (trigger ``made``), which takes in the result.

A ``record_selection`` item:

- ``id`` is ``record_selection:<scenario>:<component>:<number>``, where ``number`` is the store's change sequence
  when it adds the item (``WorkQueue.request``); the store looks for a queued item and adds one in one change, so two
  requests at once add one item;
- ``serial_key`` is ``record_selection:<scenario>:<component>``, so one worker at a time selects the records of one
  trainer, in order;
- ``payload`` is a ``RecordSelection``, and ``result`` is the ``ProducedSamples`` of the selection.

A selection reads every record that its trainer has not used yet when it runs. So a request adds nothing while a
selection of the same trainer waits in the queue; it adds one when the trainer's selections are final or running.
A stage can also make samples without a new record: when background work ends, or when a set that waits for time
is due. The worker then asks for the next selection at that time.

Each request names its trigger (``TRIGGERS``). The item records the time of the first request of each trigger in
``metadata["trigger:<name>"]``, so a reader can tell why the selection ran (RFC #1267). While a selection runs, its
counts so far are in ``metadata["progress"]``. The worker keeps the log of each attempt (``QueueWorker.keeps_log``).

A background job that a selection submits asks for the next selection when it ends (``SelectionRequest``), so its
result does not wait for a look. While background work runs, the worker also looks again as a fallback: the next
selection waits twice as long as the last one, from ``BACKGROUND_POLL_SECONDS`` up to ``MAX_BACKGROUND_POLL_SECONDS``.
A selection that changed something resets the wait. The wait is in ``metadata["background_poll_seconds"]`` of the
next selection.
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

from reef.core.messages import (
    EmptyMessage,
    Message,
    MessageError,
    read_bool,
    read_int,
    read_number,
    read_optional_int,
    read_optional_number,
    read_text,
)
from reef.execution.jobs import JOB_LISTENER, JobListener
from reef.execution.workers import QueueWorker
from reef.samples.service.generating import GENERATE_TASKS_KIND, GENERATE_TASKS_KIND_CONTRACT, TaskGeneration
from reef.samples.service.making import MAKE_SAMPLES_KIND, MAKE_SAMPLES_KIND_CONTRACT, SAMPLES_QUEUE, SampleMaker
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.work_queue import HELD_STATES, JsonValue, WorkItem, WorkLeaseLostError, WorkQueue

#: The kind of the item that makes samples of a trainer's new records.
RECORD_SELECTION_KIND = "record_selection"
#: The first wait, in seconds, until a worker looks again at a trainer whose stages still run background work. A
#: ``BackgroundJobWorker`` job that ends asks for a selection at once; this look is for other background work.
BACKGROUND_POLL_SECONDS = 1.0
#: The longest wait, in seconds, between two fallback looks at background work that changed nothing.
MAX_BACKGROUND_POLL_SECONDS = 300.0
#: The sources that request a selection: accepted records, a data sync, a commit, a scenario reload, background
#: work that still runs, a set that waits for time, the samples service's end of a ``make_samples`` or
#: ``generate_tasks`` item, and the delete of the scenario, after which the selection makes nothing.
TRIGGERS = ("records", "data", "commit", "reload", "background", "due", "made", "delete")
#: The shortest time, in seconds, between two progress writes of one selection.
PROGRESS_INTERVAL_SECONDS = 1.0
#: The start of the metadata key that holds when a trigger first requested a selection: ``trigger:<name>``.
TRIGGER_METADATA_PREFIX = "trigger:"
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
        if not self.scenario or not self.component:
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


class Selection(ABC):
    """The attempt of a record selection that runs now, as a trainer sees it.

    Values: ``task_id`` is the ID of the selection's work item, a non-empty string.

    Purpose: the samples worker makes one for each attempt (``ItemSelection``); the trainer reports its counts so far
    (``progress``) and names ``task_id`` in the metadata of the samples that it stores (RFC #1267).
    """

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id

    @abstractmethod
    def progress(self, records_read: int, samples_created: int) -> None:
        """Report the records read and the samples created so far in this attempt."""

    def check_lease(self) -> None:
        """Raise ``WorkLeaseLostError`` when the worker of this attempt no longer holds its item; the trainer calls it
        before each write. The default holds always: no queue gives the attempt."""
        return

    def requested_by(self, trigger: str) -> bool:
        """Whether ``trigger`` (one of ``TRIGGERS``) requested this selection. The default is False: no queue item
        records the requests."""
        return False


class ItemSelection(Selection):
    """The attempt of the selection ``item`` that a samples worker runs: it writes the counts so far to the item's
    ``metadata["progress"]``, at most once in ``PROGRESS_INTERVAL_SECONDS``. The result holds the final counts.
    ``lease_lost`` is set once the worker no longer holds the item (``LeaseExtender``)."""

    def __init__(self, queue: WorkQueue, item: WorkItem, lease_lost: threading.Event | None = None) -> None:
        super().__init__(item.id)
        self.queue = queue
        self.item = item
        self.last_write = -math.inf
        self.lease_lost = threading.Event() if lease_lost is None else lease_lost

    def requested_by(self, trigger: str) -> bool:
        return f"{TRIGGER_METADATA_PREFIX}{trigger}" in self.item.metadata

    def check_lease(self) -> None:
        if self.lease_lost.is_set():
            raise WorkLeaseLostError(f"the samples worker no longer holds {self.item.id!r}")

    def progress(self, records_read: int, samples_created: int) -> None:
        now = time.monotonic()
        if now - self.last_write < PROGRESS_INTERVAL_SECONDS:
            return
        self.last_write = now
        progress = SelectionProgress(self.item.attempt_count, records_read, samples_created, time.time())
        self.queue.write_metadata(
            SAMPLES_QUEUE, self.item.id, PROGRESS_METADATA_KEY, progress.to_json(), lease=self.item
        )


def selection_key(scenario: str, component: str) -> str:
    """The ``serial_key`` of the record selection of one trainer."""
    return f"{RECORD_SELECTION_KIND}:{scenario}:{component}"


def request_selection(
    queue: WorkQueue, scenario: str, component: str, *, trigger: str, available_at: float | None = None
) -> WorkItem:
    """Ask for a selection of the new records of the trainer of ``component`` in ``scenario`` because of ``trigger``
    (one of ``TRIGGERS``); return the item that will read them: a queued one, or a new one."""
    if trigger not in TRIGGERS:
        raise ValueError(f"a selection trigger is one of {TRIGGERS}, not {trigger!r}")
    item = queue.request(
        SAMPLES_QUEUE,
        scenario,
        RECORD_SELECTION_KIND,
        selection_key(scenario, component),
        RecordSelection(scenario, component).to_json(),
        available_at=available_at,
    )
    key = f"{TRIGGER_METADATA_PREFIX}{trigger}"
    if key in item.metadata:
        return item
    return queue.write_metadata(SAMPLES_QUEUE, item.id, key, time.time()) or item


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
        f"{TRIGGER_METADATA_PREFIX}<name>": "A number: when the trigger <name> (one of TRIGGERS) first asked for the "
        "selection, in seconds since the epoch. The sample processing pages list them, and the samples service "
        "drops a deleted scenario when the trigger delete asked.",
        PROGRESS_METADATA_KEY: "A SelectionProgress: the counts so far of the attempt that runs. The sample "
        "processing pages show the counts of the current attempt.",
        BACKGROUND_POLL_METADATA_KEY: "A number: the seconds that the selection waited before it looked again at "
        "background work. The samples worker doubles it for the next look while nothing changes.",
    },
)


class SampleProducers(ABC):
    """Makes the samples of one trainer from its new records.

    Purpose: a ``SamplesWorker`` calls ``produce`` for each ``record_selection`` item it takes.
    """

    @abstractmethod
    def produce(self, scenario: str, component: str, selection: Selection) -> ProducedSamples:
        """Make samples of the records that the trainer of ``component`` in ``scenario`` has not used yet, and store
        them; return what the selection did. Report the counts so far to ``selection`` while the work runs. A
        scenario that is gone, or a trainer that trains nothing, makes nothing."""


class SelectionRequest(JobListener):
    """Asks for the next selection of the trainer of ``component`` in ``scenario`` when a background job that a
    selection submitted ends, with the trigger ``background``.

    Purpose: the samples worker sets one in ``JOB_LISTENER`` while a selection runs.
    """

    def __init__(self, queue: WorkQueue, scenario: str, component: str) -> None:
        self.queue = queue
        self.scenario = scenario
        self.component = component

    def job_ended(self) -> None:
        request_selection(self.queue, self.scenario, self.component, trigger="background")


class SamplesWorker(QueueWorker):
    """One worker of the samples queue.

    Values: as ``QueueWorker``, on the items of the samples queue. ``producers`` runs the record selections,
    ``maker`` makes the samples of ``make_samples`` items, and ``generation`` runs ``generate_tasks`` items; a worker
    takes the kinds of the ones that it has, at least one. A selection that names no component fails for good.

    Purpose: control starts one with ``producers``, and the samples service one with ``maker``, in one worker when a
    process runs both; the samples service starts another with ``generation`` and several ``slots``, so a long round
    never holds back a selection or a ``make_samples`` item (``start``, ``stop``). A selection that left work in
    the background asks for the next selection after the backoff wait (``background_poll_seconds``). A selection
    that left only a set that waits for time asks for the next selection after ``due_in_seconds``. A
    ``make_samples`` or ``generate_tasks`` item that finished, or failed for good, asks for the next selection of
    its trainer at once.
    """

    keeps_log = True

    def __init__(
        self,
        queue: WorkQueue,
        producers: SampleProducers | None,
        *,
        worker_id: str,
        poll_seconds: float = 0.2,
        maker: SampleMaker | None = None,
        generation: TaskGeneration | None = None,
        slots: int = 1,
    ) -> None:
        kinds = [
            kind
            for kind, runner in (
                (RECORD_SELECTION_KIND, producers),
                (MAKE_SAMPLES_KIND, maker),
                (GENERATE_TASKS_KIND, generation),
            )
            if runner is not None
        ]
        if not kinds:
            raise ValueError("a samples worker has producers, a maker, a task generation, or more of them")
        super().__init__(queue, SAMPLES_QUEUE, kinds, worker_id=worker_id, poll_seconds=poll_seconds, slots=slots)
        self.producers = producers
        self.maker = maker
        self.generation = generation

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        if item.kind == MAKE_SAMPLES_KIND:
            if self.maker is None:
                raise TypeError("this samples worker has no SampleMaker for make_samples items")
            return self.maker.make(item.scenario, MAKE_SAMPLES_KIND_CONTRACT.payload_of(item)).to_json()
        if item.kind == GENERATE_TASKS_KIND:
            if self.generation is None:
                raise TypeError("this samples worker has no TaskGeneration for generate_tasks items")
            return self.generation.run(item.scenario, GENERATE_TASKS_KIND_CONTRACT.payload_of(item)).to_json()
        if self.producers is None:
            raise TypeError("this samples worker has no SampleProducers for record selections")
        component = RECORD_SELECTION_KIND_CONTRACT.payload_of(item).component
        token = JOB_LISTENER.set(SelectionRequest(self.queue, item.scenario, component))
        try:
            produced = self.producers.produce(item.scenario, component, ItemSelection(self.queue, item, lease_lost))
        finally:
            JOB_LISTENER.reset(token)
        return produced.to_json()

    def fail(
        self, item: WorkItem, error: str, *, retryable: bool, metadata: Mapping[str, JsonValue] | None = None
    ) -> None:
        super().fail(item, error, retryable=retryable, metadata=metadata)
        if item.kind not in (MAKE_SAMPLES_KIND, GENERATE_TASKS_KIND):
            return
        stored = self.queue.read(SAMPLES_QUEUE, item.id)
        if stored is not None and stored.state == "failed":
            # The trainer's next selection ends the sets, or the round, of the item that failed for good.
            request_selection(self.queue, item.scenario, service_item_component(item), trigger="made")

    def item_finished(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        if item.kind in (MAKE_SAMPLES_KIND, GENERATE_TASKS_KIND):
            # The trainer's next selection takes in the samples, or the end of the round.
            request_selection(self.queue, item.scenario, service_item_component(item), trigger="made")
            return
        # The next selection is a new item: the finished one keeps its ID until it ends, and an add of the same ID
        # changes nothing.
        component = RECORD_SELECTION_KIND_CONTRACT.payload_of(item).component
        produced = ProducedSamples.from_json(result)
        if produced.background:
            delay = background_poll_seconds(item, changed=produced.changed)
            next_item = request_selection(
                self.queue, item.scenario, component, trigger="background", available_at=time.time() + delay
            )
            self.queue.write_metadata(SAMPLES_QUEUE, next_item.id, BACKGROUND_POLL_METADATA_KEY, delay)
        elif produced.due_in_seconds is not None:
            request_selection(
                self.queue,
                item.scenario,
                component,
                trigger="due",
                available_at=time.time() + produced.due_in_seconds,
            )


def service_item_component(item: WorkItem) -> str:
    """The component of the trainer that ``item``, a ``make_samples`` or ``generate_tasks`` item, works for."""
    if item.kind == GENERATE_TASKS_KIND:
        return GENERATE_TASKS_KIND_CONTRACT.payload_of(item).component
    return MAKE_SAMPLES_KIND_CONTRACT.payload_of(item).component


def background_poll_seconds(item: WorkItem, *, changed: bool) -> float:
    """The wait before the next look at background work after the selection ``item``: ``BACKGROUND_POLL_SECONDS``
    after a change, else twice the wait before ``item``, at most ``MAX_BACKGROUND_POLL_SECONDS``."""
    last = item.metadata.get(BACKGROUND_POLL_METADATA_KEY)
    if changed or not isinstance(last, (int, float)):
        return BACKGROUND_POLL_SECONDS
    return min(2 * float(last), MAX_BACKGROUND_POLL_SECONDS)


__all__ = [
    "BACKGROUND_POLL_METADATA_KEY",
    "BACKGROUND_POLL_SECONDS",
    "MAX_BACKGROUND_POLL_SECONDS",
    "PROGRESS_METADATA_KEY",
    "RECORD_SELECTION_KIND",
    "RECORD_SELECTION_KIND_CONTRACT",
    "SAMPLES_CONTRACT",
    "SAMPLES_QUEUE",
    "TRIGGERS",
    "TRIGGER_METADATA_PREFIX",
    "ItemSelection",
    "ProducedSamples",
    "RecordSelection",
    "SampleProducers",
    "SamplesWorker",
    "Selection",
    "SelectionProgress",
    "SelectionRequest",
    "background_poll_seconds",
    "request_selection",
    "running_progress",
    "selection_key",
    "selection_triggers",
]

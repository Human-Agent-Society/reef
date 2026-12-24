"""The ``make_samples`` items: the record sets that a training pipeline queues, and the samples made for them.

The pipeline forms the record sets of a trainer and queues one ``make_samples`` item for a page of them
(``QueuedSampleSets``). The item names the samples class and its config, and the record IDs of each set. The pipeline
reads the result and holds or ends each set.

A ``make_samples`` item has a ``SampleWork`` payload and a ``MadeSamples`` result.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping

from reef.core.plugins import class_reference
from reef.core.work.samples import (
    MAKE_SAMPLES_KIND,
    MAKE_SAMPLES_KIND_CONTRACT,
    SAMPLES_QUEUE,
    SETS_PER_ITEM,
    MadeSet,
    SampleWork,
    SetToMake,
)
from reef.protocol.base import JsonValue
from reef.protocol.reports import Report
from reef.samples.reports import ReportCandidate
from reef.samples.sets import RecordSet, SingleRecordSet
from reef.samples.trajectories import TrajectorySet
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)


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
    trainer's samples class calls a model. It queues the sets of the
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


__all__ = [
    "QueuedSampleSets",
    "set_to_make",
]

"""Queue lookups shared by evaluation settlement, call exports and the read routes."""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from collections.abc import Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

from reef.control.evaluations.progress import (
    RolloutCounts,
    RolloutPart,
    count_rollouts,
    evaluation_progress,
    rollout_part,
)
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    item_position,
    preparation_id,
    rollout_item_id,
    template_item_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import StoredEvaluation

#: The most snapshots that ``EvaluationWork.running_snapshot`` keeps, in the order of their last read: one for the
#: rollouts of an evaluation, and one for its templates on e2b.
RUNNING_ROLLOUTS_KEPT = 32


@dataclass
class RunningRollouts:
    """One ordered snapshot. Never carry counters over to a different set of item versions."""

    items: dict[str, WorkItem]
    counts: RolloutCounts | None = None
    #: How many items are in each ``RolloutPart``. The next snapshot counts only the items that changed.
    parts: Counter[RolloutPart] = field(default_factory=Counter)


class EvaluationWork:
    """Look up evaluation work without needing a scenario store or access to call bodies."""

    def __init__(self, queue: WorkQueue) -> None:
        self.queue = queue
        self.running_rollouts_kept: OrderedDict[tuple[str, str, str], tuple[int, RunningRollouts]] = OrderedDict()
        self.running_rollouts_lock = threading.Lock()

    def rollouts(
        self,
        evaluation_id: str,
        scenario: str,
        *,
        payload: bool = True,
        states: Collection[str] | None = None,
    ) -> tuple[WorkItem, ...]:
        """The rollout items of one evaluation, in task and repeat order. The queue reads only the items of this
        evaluation: their IDs start with one prefix.

        Without ``payload``, each item has an empty payload. Each rollout's payload repeats the evaluation's harness,
        and a harness tree holds its files: a read for the states or the scores of the rollouts leaves the payloads
        out, so it does not grow with the size of the harness. The ID of such an item gives its task and repeat
        (``item_position``); the item gives no ``EvaluationRollout``."""
        prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
        found = self.queue.items(
            EVALUATIONS_QUEUE,
            scenario=scenario,
            kind=EVALUATION_ROLLOUT_KIND,
            id_prefix=prefix,
            states=states,
            payload=payload,
        )
        return tuple(sorted(found, key=lambda item: item_position(item.id)[1:]))

    def rollout_items_by_id(self, item_ids: Sequence[str]) -> tuple[WorkItem, ...]:
        """The rollout items ``item_ids`` that the queue holds, in that order, without their payload
        (``rollouts``)."""
        if not item_ids:
            return ()
        return self.queue.read_items(EVALUATIONS_QUEUE, item_ids, payload=False)

    def running_rollouts(self, evaluation_id: str, scenario: str) -> tuple[WorkItem, ...]:
        """Return the current rollout items in task and repeat order."""
        return tuple(self.running_snapshot(evaluation_id, scenario).items.values())

    def running_templates(self, evaluation_id: str, scenario: str) -> dict[int, WorkItem]:
        """``templates(evaluation_id, scenario, payload=False)`` for an evaluation that has not ended."""
        items = self.running_snapshot(evaluation_id, scenario, TASK_TEMPLATE_KIND).items
        return {item_position(item_id)[1]: item for item_id, item in items.items()}

    def running_progress(self, scenario: str, stored: StoredEvaluation, now: float) -> dict[str, JsonValue] | None:
        """Reuse aggregation only for the exact snapshot returned by the change feed.

        Empty queues depend on a separate server preparation. Older results may supply missing task names.
        Concurrent readers can compute the same totals independently without holding a lock over decoding.
        """
        snapshot = self.running_snapshot(stored.evaluation_id, scenario)
        if not snapshot.items or stored.result is not None:
            return self.progress(stored, tuple(snapshot.items.values()), now)
        counts = snapshot.counts
        if counts is None or not counts.matches(stored.request):
            counts = count_rollouts(stored, tuple(snapshot.items.values()))
            snapshot.counts = counts
        # Callers may edit nested score levels and benchmark dictionaries.
        return deepcopy(counts.view(stored, now))

    def running_snapshot(
        self, evaluation_id: str, scenario: str, kind: str = EVALUATION_ROLLOUT_KIND
    ) -> RunningRollouts:
        """``rollouts(evaluation_id, scenario, payload=False)``, or the templates with ``TASK_TEMPLATE_KIND``, for an
        evaluation that has not ended. A client reads its status, and a settle its rollouts, again and again while few
        of them change.

        The reader keeps the items of the last ``RUNNING_ROLLOUTS_KEPT`` reads of different sets
        (``running_rollouts_kept``: the ``after_sequence`` of its next read, and the items by ID in task and
        repeat order). A read asks the queue only for the items that changed since (``WorkQueue.prefix_changes``).
        When the queue then counts another number of items than the reader holds, an item was removed, and the
        reader reads them all again (``PrefixChanges``). ``forget_rollouts`` drops what it keeps of an evaluation."""
        key = (scenario, evaluation_id, kind)
        with self.running_rollouts_lock:
            sequence, snapshot = self.running_rollouts_kept.get(key, (0, RunningRollouts({})))
        kept = snapshot.items
        if kind == EVALUATION_ROLLOUT_KIND:
            prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
        else:
            prefix = template_item_id(evaluation_id, 0).rsplit(":", 1)[0] + ":"
        changes = self.queue.prefix_changes(
            EVALUATIONS_QUEUE, sequence, scenario=scenario, kind=kind, id_prefix=prefix
        )
        if changes.items:
            # New objects: another thread may read the kept ones now.
            items = {**kept, **{item.id: item for item in changes.items}}
            parts = snapshot.parts.copy()
            for item in changes.items:
                if item.id in kept:
                    parts[rollout_part(kept[item.id])] -= 1
                parts[rollout_part(item)] += 1
            if len(items) != len(kept):
                items = dict(sorted(items.items(), key=lambda entry: item_position(entry[0])[1:]))
        else:
            items, parts = kept, snapshot.parts
        sequence = changes.sequence
        if len(items) != changes.count:
            # The whole read comes after the read of the changes, so it holds each change up to ``sequence``. A
            # sequence that it shows is no such bound: a queue can read the set in pages, one after the other.
            found = self.queue.items(EVALUATIONS_QUEUE, scenario=scenario, kind=kind, id_prefix=prefix, payload=False)
            items = {item.id: item for item in sorted(found, key=lambda item: item_position(item.id)[1:])}
            parts = Counter(map(rollout_part, found))
        if items is not kept:
            snapshot = RunningRollouts(items, parts=parts)
        with self.running_rollouts_lock:
            # A read that began later can have stored newer items already.
            if key not in self.running_rollouts_kept or self.running_rollouts_kept[key][0] <= sequence:
                self.running_rollouts_kept[key] = (sequence, snapshot)
                self.running_rollouts_kept.move_to_end(key)
                while len(self.running_rollouts_kept) > RUNNING_ROLLOUTS_KEPT:
                    self.running_rollouts_kept.popitem(last=False)
        return snapshot

    def kept_snapshot(self, evaluation_id: str, scenario: str) -> RunningRollouts | None:
        """The running snapshot of an evaluation whose rollouts an earlier call read, else None."""
        with self.running_rollouts_lock:
            kept = (scenario, evaluation_id, EVALUATION_ROLLOUT_KIND) in self.running_rollouts_kept
        return self.running_snapshot(evaluation_id, scenario) if kept else None

    def forget_rollouts(self, evaluation_id: str, scenario: str) -> None:
        """Drop what ``running_snapshot`` keeps of an evaluation, such as one that ended."""
        with self.running_rollouts_lock:
            for kind in (EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND):
                self.running_rollouts_kept.pop((scenario, evaluation_id, kind), None)

    def templates(self, evaluation_id: str, scenario: str, *, payload: bool = True) -> dict[int, WorkItem]:
        """The template items of one evaluation (``template_work``), by task index. Only an evaluation on e2b has
        them. Each item ID contains its task index, including when the caller omits payloads."""
        prefix = template_item_id(evaluation_id, 0).rsplit(":", 1)[0] + ":"
        found = self.queue.items(
            EVALUATIONS_QUEUE, scenario=scenario, kind=TASK_TEMPLATE_KIND, id_prefix=prefix, payload=payload
        )
        return {item_position(item.id)[1]: item for item in found}

    def preparation(self, evaluation_id: str) -> WorkItem | None:
        """Read the status and result of a dedicated start without loading the harness tree."""
        items = self.queue.read_items(SERVING_QUEUE, [preparation_id(evaluation_id)], payload=False)
        return items[0] if items else None

    def progress(self, stored: StoredEvaluation, items: Sequence[WorkItem], now: float) -> dict[str, JsonValue] | None:
        """A dedicated evaluation has a known plan and zero running rollouts while its server starts."""
        if not items and self.preparation(stored.evaluation_id) is None:
            return None
        return evaluation_progress(stored, items, now)

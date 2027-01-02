"""Select positions and task means independently of call totals and JSON rendering."""

from __future__ import annotations

import threading
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace

from reef.control.evaluations.progress import (
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_result,
    rollout_waits,
)
from reef.control.evaluations.work import EvaluationWork
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, item_position, rollout_item_id
from reef.core.work.queue import FINAL_STATES, WorkItem, WorkOutcome
from reef.protocol.evaluation.scores import RolloutScore, mean_score
from reef.storage.coordination.work_queue import QueueOutcomes
from reef.storage.scenario.evaluations import StoredEvaluation


@dataclass(frozen=True)
class RolloutPage:
    """Positions can include waiting work with no item. None omits means from plain pages."""

    positions: list[tuple[int, int]]
    items: list[WorkItem]
    total: int
    means: dict[int, float | None] | None


def page_positions(tasks: Sequence[int], width: int, offset: int, limit: int) -> list[tuple[int, int]]:
    """Slice the logical grid without materializing waits for tasks outside this page."""
    return [(tasks[k // width], k % width) for k in range(offset, min(offset + limit, len(tasks) * width))]


def task_means(items: Sequence[WorkItem], scenario: str, tasks: set[int] | None = None) -> dict[int, float | None]:
    """Use Reef's finite-score mean in numeric repeat order, including its overflow handling."""
    scores: dict[int, list[RolloutScore]] = {}
    for item in items:
        if item.scenario == scenario and item.state == "finished" and not rollout_waits(item):
            index = item_position(item.id)[1]
            if tasks is None or index in tasks:
                scores.setdefault(index, []).append(rollout_result(item).score)
    return {index: mean_score(values) for index, values in scores.items()}


def score_order(tasks: Sequence[int], means: dict[int, float | None]) -> list[int]:
    """Order tasks with a mean first. Stable ties retain request order."""
    return sorted(tasks, key=lambda index: (means.get(index) is None, means.get(index) or 0))


def matches(item: WorkItem | WorkOutcome, state: str) -> bool:
    if state == "running":
        return item.state in ("assigned", "running")
    return state == "failed" and rollout_ended(item) and not rollout_cancelled(item) and rollout_failed(item)


def matching_page(
    tasks: Sequence[int], matches_by_position: Iterable[tuple[int, int]], offset: int, limit: int
) -> tuple[list[tuple[int, int]], int]:
    """Filter in task order, keeping numeric repeats together even when a page cuts through a task."""
    grouped: dict[int, list[int]] = {}
    for index, repeat in matches_by_position:
        grouped.setdefault(index, []).append(repeat)
    positions: list[tuple[int, int]] = []
    total = 0
    for index in tasks:
        if repeats := grouped.get(index):
            start = max(0, offset - total)
            if start < len(repeats) and len(positions) < limit:
                positions.extend((index, repeat) for repeat in repeats[start : start + limit - len(positions)])
            total += len(repeats)
    return positions, total


def rollout_page(
    work: EvaluationWork,
    cache: RolloutOrders,
    scenario: str,
    stored: StoredEvaluation,
    *,
    offset: int,
    limit: int,
    state: str,
    benchmark: str | None,
    lowest_first: bool,
) -> RolloutPage:
    """Read just the positions needed by the requested page whenever the filter permits it."""
    evaluation_id = stored.evaluation_id
    request = stored.request
    per_task = request.rollouts_per_task
    task_indexes: Sequence[int] = range(len(request.task_names))
    if benchmark is not None:
        benchmarks = request.collection.benchmarks if request.collection is not None else ()
        names = next((set(names) for key, names in benchmarks if key == benchmark), set())
        task_indexes = [index for index, name in enumerate(request.task_names) if name in names]
    # A plain page already reads just its requested positions. For a benchmark we need
    # all repeats of each task on the page but no other tasks.
    if state == "all" and not lowest_first:
        positions = page_positions(task_indexes, per_task, offset, limit)
        if benchmark is None:
            items = work.rollout_items_by_id([rollout_item_id(evaluation_id, i, j) for i, j in positions])
            return RolloutPage(
                positions, [item for item in items if item.scenario == scenario], len(task_indexes) * per_task, None
            )
        page_tasks = dict.fromkeys(i for i, _ in positions)
        items = work.rollout_items_by_id(
            [rollout_item_id(evaluation_id, i, j) for i in page_tasks for j in range(per_task)]
        )
        means = task_means(items, scenario)
        return selected_page(scenario, evaluation_id, positions, items, len(task_indexes) * per_task, means)

    # Ranked pages already require every task's score. Apply the requested subset only
    # after ordering so the same snapshot serves different benchmarks and states.
    ranked = lowest_first and state in ("all", "failed", "running")
    failures = state == "failed" and benchmark is None
    if (ranked or failures) and (stored.finished_at is not None or isinstance(work.queue, QueueOutcomes)):
        cached = cache.page(work, scenario, stored, offset, limit, lowest_first, task_indexes, state)
        if cached is not None:
            return cached

    states: Collection[str] | None = None
    if not lowest_first:
        if state == "running":
            states = ("assigned", "running")
        elif state == "failed":
            states = FINAL_STATES
    if states is None and stored.finished_at is None:
        items = work.running_rollouts(evaluation_id, scenario)
    else:
        items = work.rollouts(evaluation_id, scenario, payload=False, states=states)
    means = task_means(items, scenario) if states is None else {}
    if lowest_first:
        task_indexes = score_order(task_indexes, means)
    if state == "all":
        positions = page_positions(task_indexes, per_task, offset, limit)
        return selected_page(scenario, evaluation_id, positions, items, len(task_indexes) * per_task, means)

    selected = set(task_indexes)

    def matching_positions() -> Iterable[tuple[int, int]]:
        for item in items:
            _, index, repeat = item_position(item.id)
            if index in selected and matches(item, state):
                yield index, repeat

    positions, total = matching_page(task_indexes, matching_positions(), offset, limit)
    if states is not None and positions:
        tasks = {index for index, _ in positions}
        if "finished" in states:
            means = task_means(items, scenario, tasks)
        else:
            # A task may have only a handful of existing items among millions of planned repeats.
            finished = [
                row
                for index in sorted(tasks)
                for row in work.queue.items(
                    EVALUATIONS_QUEUE,
                    id_prefix=rollout_item_id(evaluation_id, index, 0).rsplit(":", 1)[0] + ":",
                    payload=False,
                    states=("finished",),
                )
            ]
            means = task_means(finished, scenario, tasks)
    return selected_page(scenario, evaluation_id, positions, items, total, means)


def selected_page(
    scenario: str,
    evaluation_id: str,
    positions: list[tuple[int, int]],
    items: Sequence[WorkItem],
    total: int,
    means: dict[int, float | None] | None,
) -> RolloutPage:
    page_ids = {rollout_item_id(evaluation_id, i, j) for i, j in positions}
    return RolloutPage(
        positions,
        [
            item
            for item in items
            if item.id in page_ids and item.scenario == scenario and item.kind == EVALUATION_ROLLOUT_KIND
        ],
        total,
        None if means is None else {i: means.get(i) for i, _ in positions},
    )


@dataclass(frozen=True)
class RolloutOrder:
    """Only derived values. Each read still fetches the evaluation, page items and requested call totals."""

    key: tuple[str, str, float | None, int, int]
    sequence: int
    count: int
    means: dict[int, float | None]
    order: list[int]
    failed: list[tuple[int, int]]
    running: list[tuple[int, int]]


def build_order(
    key: tuple[str, str, float | None, int, int], rows: Sequence[WorkOutcome | WorkItem], sequence: int
) -> RolloutOrder | None:
    """Use the same decoder and numeric repeat order for a complete prefix and a narrow SQL read."""
    _, evaluation_id, _, n, width = key
    if len(rows) > n * width:
        return None
    # A prefix can also match a longer historical evaluation ID. Defer
    # unusual ID shapes to the original query rather than saving an ambiguous order.
    indexed: list[tuple[int, int, WorkOutcome | WorkItem]] = []
    for item in rows:
        owner, index, repeat = item_position(item.id)
        if (
            owner != evaluation_id
            or not (0 <= index < n and 0 <= repeat < width)
            or item.id != rollout_item_id(evaluation_id, index, repeat)
        ):
            return None
        indexed.append((index, repeat, item))
    indexed.sort(key=lambda row: row[:2])
    scores: dict[int, list[RolloutScore]] = {}
    failed: list[tuple[int, int]] = []
    running: list[tuple[int, int]] = []
    for index, repeat, item in indexed:
        if item.state == "finished" and not rollout_waits(item):
            score = rollout_result(item).score
            scores.setdefault(index, []).append(score)
            if score.is_failed:
                failed.append((index, repeat))
        elif matches(item, "running"):
            running.append((index, repeat))
        elif matches(item, "failed"):
            failed.append((index, repeat))
    means = {index: mean_score(values) for index, values in scores.items()}
    return RolloutOrder(key, sequence, len(rows), means, score_order(range(n), means), failed, running)


class RolloutOrders:
    """Keep one bounded order per reader. Queue retention can change an evaluation's page.

    The queue's change cursor detects replacements, its count detects removals. A hit must
    survive both checks around the ID lookup. Never hold the lock over store or queue I/O.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last: RolloutOrder | None = None

    def page(
        self,
        work: EvaluationWork,
        scenario: str,
        stored: StoredEvaluation,
        offset: int,
        limit: int,
        lowest_first: bool,
        tasks: Sequence[int],
        state: str,
    ) -> RolloutPage | None:
        evaluation_id = stored.evaluation_id
        n = len(stored.request.task_names)
        width = stored.request.rollouts_per_task
        # Small evaluations need no cache. Bound both the task order and the disjoint failed and running positions.
        cacheable = n * width <= 50_000
        if n * width < 100 or (not cacheable and not isinstance(work.queue, QueueOutcomes)):
            return None
        key = (scenario, evaluation_id, stored.finished_at, n, width)
        with self.lock:
            previous = self.last if self.last is not None and self.last.key == key else None
        prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
        queue = work.queue
        items: tuple[WorkItem, ...] | None = None
        entry = previous
        sequence = previous.sequence if previous is not None else 0
        if previous is not None or not isinstance(queue, QueueOutcomes):
            changes = queue.prefix_changes(
                EVALUATIONS_QUEUE, sequence, scenario=scenario, kind=EVALUATION_ROLLOUT_KIND, id_prefix=prefix
            )
            sequence = changes.sequence
            if previous is None or changes.items or changes.count != previous.count:
                # A delta may have the same size as the retained prefix and contain different rows.
                # Only a first read or an explicit full response can replace the entire order.
                if (previous is None or changes.complete) and changes.count == len(changes.items):
                    items = changes.items
                entry = None
        if entry is None:
            if items is not None:
                entry = build_order(key, items, sequence)
            elif isinstance(queue, QueueOutcomes):
                outcomes = queue.prefix_outcomes(
                    EVALUATIONS_QUEUE, scenario=scenario, kind=EVALUATION_ROLLOUT_KIND, id_prefix=prefix
                )
                sequence = max((row.changed_sequence for row in outcomes), default=0)
                entry = build_order(key, outcomes, sequence)
            if entry is None:
                if previous is not None:
                    self.forget(previous)
                return None
        if lowest_first:
            order = entry.order
            if len(tasks) != n:
                selected = set(tasks)
                order = [index for index in order if index in selected]
            if state == "all":
                positions = page_positions(order, width, offset, limit)
                total = len(order) * width
            else:
                matching = entry.failed if state == "failed" else entry.running
                positions, total = matching_page(order, matching, offset, limit)
        else:
            positions = entry.failed[offset : offset + limit]
            total = len(entry.failed)
        if items is None:
            items = (
                work.rollout_items_by_id([rollout_item_id(evaluation_id, i, j) for i, j in positions])
                if entry.count
                else ()
            )
            # The initial SQL read and the lookup can see different snapshots. Check both
            # replacements and retention before using or saving any derived ordering.
            after = queue.prefix_changes(
                EVALUATIONS_QUEUE, sequence, scenario=scenario, kind=EVALUATION_ROLLOUT_KIND, id_prefix=prefix
            )
            if after.items or after.count != entry.count:
                if previous is not None:
                    self.forget(previous)
                return None
            sequence = after.sequence
        page = selected_page(scenario, evaluation_id, positions, items, total, entry.means)
        # A filtered position cannot be waiting. Retention and a concurrent insertion
        # can cancel out in the prefix count between the two reads.
        if state != "all" and len(page.items) != len(positions):
            if previous is not None:
                self.forget(previous)
            return None
        with self.lock:
            if cacheable and (self.last is previous or self.last is None or self.last.key != key):
                self.last = replace(entry, sequence=sequence) if sequence != entry.sequence else entry
        return page

    def forget(self, entry: RolloutOrder) -> None:
        with self.lock:
            if self.last is entry:
                self.last = None

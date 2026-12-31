"""The reads of the artifact evaluations of a scenario: their status, their rollouts, and the calls and
trajectories of their rollouts.

``EvaluationReads`` answers the evaluation read routes (``reef.control.api.routes.evaluations``). It reads the evaluations
from the scenario's evaluation store, their rollouts from the ``evaluations`` work queue, and the kept calls of each
rollout from the data store. It changes no evaluation and no rollout: ``ArtifactEvaluations``
(``artifact_evaluations``) holds the operations that change them. No aiohttp types appear here.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from reef.control.evaluation_progress import (
    current_rollout_attempt,
    evaluation_progress,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_outcome,
    rollout_result,
    rollout_waits,
)
from reef.control.evaluation_reads_calls import EvaluationCallReads
from reef.core.errors import InternalError, ServiceUnavailableError
from reef.core.evaluation.calls import Caller, EvaluationCallTotals
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    agent_calls_kept,
    item_position,
    preparation_id,
    rollout_attempts,
    rollout_item_id,
    template_item_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import FINAL_STATES, WorkItem
from reef.protocol.base import JsonValue
from reef.protocol.evaluation.scores import RolloutScore, mean_benchmark_score, mean_score
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import RolloutCallTotals, sum_evaluation_calls
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import EvaluationSource, KeyedEvaluationStore, StoredEvaluation
from reef.storage.scenario.record_items import evaluation_call_items

#: The most ended evaluations whose progress one ``EndedProgress`` keeps.
ENDED_PROGRESS_ENTRIES = 10_000
#: The most evaluations whose rollouts ``EvaluationReads.running_rollouts`` keeps, in the order of their last read.
RUNNING_ROLLOUTS_KEPT = 16


@dataclass(frozen=True)
class ProgressEntry:
    """One cached evaluation end for status and summary queries.

    ``saved`` is true for a store result and false for a queue estimate after all visible rollouts ended.
    ``progress`` is None when there were neither rollouts nor a dedicated start. Otherwise it is a JSON
    object from ``evaluation_progress`` or its historical equivalent. The cache requires a ``benchmarks``
    list of objects. Each benchmark and the outer object have integer counts 0 <= scored <= total.
    Other fields can vary with the writer version. Readers recheck storage for estimates so a later
    settlement takes precedence, including a saved None.
    """

    progress: dict[str, JsonValue] | None
    saved: bool

    def __post_init__(self) -> None:
        if not isinstance(self.saved, bool):
            raise TypeError("saved must be a boolean")
        if self.progress is None:
            return
        benchmarks = self.progress.get("benchmarks")
        if not isinstance(benchmarks, list):
            raise ValueError("evaluation progress requires a benchmarks list")
        for row in (self.progress, *benchmarks):
            if not isinstance(row, dict):
                raise ValueError("benchmark progress must be an object")
            scored, total = row.get("scored"), row.get("total")
            if type(scored) is not int or type(total) is not int or not 0 <= scored <= total:
                raise ValueError("evaluation progress requires integer counts with 0 <= scored <= total")


class EndedProgress:
    """A bounded cache of progress by scenario, evaluation ID and finish time.

    A retry or resume gives the next end a different finish time. A running evaluation has no entry.
    Concurrent status queries share one lock for reads, updates and eviction. A saved value supersedes
    a provisional one for the same end. At capacity a new key evicts the least recently used key.
    """

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[str, str, float], ProgressEntry] = OrderedDict()
        self.lock = threading.Lock()

    def read(self, scenario: str, stored: StoredEvaluation) -> ProgressEntry | None:
        """Return the entry for this end, if present, and mark it as recently used."""
        if stored.finished_at is None:
            return None
        key = (scenario, stored.evaluation_id, stored.finished_at)
        with self.lock:
            if key not in self.entries:
                return None
            self.entries.move_to_end(key)
            return self.entries[key]

    def add(self, scenario: str, evaluation_id: str, finished_at: float, entry: ProgressEntry) -> None:
        """Keep the first queue result until the store supplies progress for this end."""
        key = (scenario, evaluation_id, finished_at)
        with self.lock:
            if not entry.saved and key in self.entries:
                return
            self.entries[key] = entry
            if len(self.entries) > ENDED_PROGRESS_ENTRIES:
                self.entries.popitem(last=False)


#: The most rollouts whose calls a read of every rollout of an evaluation reads one rollout at a time, while the
#: data store does not know the call totals yet. Above it, the read takes all the calls of the evaluation in one pass.
SINGLE_ROLLOUT_READS = 256


def agent_counts(totals: RolloutCallTotals) -> dict[int, int]:
    """The number of agent calls of each attempt in ``totals``, by attempt, as ``agent_calls_kept`` reads them."""
    return {attempt: found.count for (attempt, caller), found in totals.items() if caller == "agent"}


def rollout_attempt_views(item: WorkItem) -> list[dict[str, JsonValue]]:
    """The per-attempt history of ``item``, ordered from attempt 1 to ``item.attempt_count``.

    Each entry has ``{attempt, outcome, error, cause, score, trial_exception, started_at, ended_at}``. Recorded entries
    come from ``ATTEMPTS_METADATA``; the latest attempt falls back to ``item``'s current state when running or not yet
    archived. Earlier unrecorded attempts on an older item read as ``deferred`` when ``deferred_attempt_count``
    accounts for all of them, and ``unknown`` otherwise.
    """
    if item.attempt_count < 1:
        return []
    recorded = rollout_attempts(item)
    current = None if item.attempt_count in recorded else current_rollout_attempt(item)
    if item.state in ("assigned", "running"):
        latest_outcome: str | None = "running"
    elif item.attempt_count in recorded:
        latest_outcome = recorded[item.attempt_count].outcome
    elif current is not None:
        latest_outcome = current.outcome
    else:
        latest_outcome = None
    all_earlier_deferred = item.deferred_attempt_count == item.attempt_count or (
        item.deferred_attempt_count == item.attempt_count - 1 and latest_outcome != "deferred"
    )
    entries: list[dict[str, JsonValue]] = []
    for number in range(1, item.attempt_count + 1):
        if number == item.attempt_count and item.state in ("assigned", "running"):
            entries.append(
                {
                    "attempt": number,
                    "outcome": "running",
                    "error": None,
                    "cause": None,
                    "score": None,
                    "trial_exception": None,
                    "started_at": item.attempt_started_at,
                    "ended_at": None,
                }
            )
            continue
        record = recorded.get(number)
        if record is None and number == item.attempt_count:
            record = current
        if record is not None:
            attempt_started = record.started_at
            if attempt_started is None and number == item.attempt_count:
                attempt_started = item.attempt_started_at
            entries.append(
                {
                    "attempt": number,
                    "outcome": record.outcome,
                    "error": record.error,
                    "cause": record.cause,
                    "score": None if record.score is None else record.score.to_json(),
                    "trial_exception": record.trial_exception,
                    "started_at": attempt_started,
                    "ended_at": record.ended_at,
                }
            )
        else:
            entries.append(
                {
                    "attempt": number,
                    "outcome": "deferred" if all_earlier_deferred else "unknown",
                    "error": None,
                    "cause": None,
                    "score": None,
                    "trial_exception": None,
                    "started_at": None,
                    "ended_at": None,
                }
            )
    return entries


def evaluation_summary(view: Mapping[str, object]) -> dict[str, object]:
    """``view``, the status of one evaluation (``EvaluationReads.status_json``), as a list of summaries gives it.

    A request can name thousands of tasks, and a result holds a score for each rollout. The summary has neither:
    ``request`` has no ``task_names``, its ``collection`` has no ``benchmarks``, and ``policy_evaluation`` keeps only
    ``harness``. ``tasks_digest`` is the SHA-256 of the compact JSON, with sorted keys, of ``[task_names,
    collection name, collection benchmarks, collection average]``; the last three are null without a collection.
    Two evaluations with the same digest ran the same tasks with the same averaging.
    """
    request = dict(cast(Mapping[str, object], view["request"]))
    collection = cast("Mapping[str, object] | None", request.get("collection"))
    tasks = [
        request.pop("task_names", None),
        collection and collection.get("name"),
        collection and collection.get("benchmarks"),
        collection and collection.get("average"),
    ]
    if collection is not None:
        request["collection"] = {name: value for name, value in collection.items() if name != "benchmarks"}
    policy = cast("Mapping[str, object] | None", view["policy_evaluation"])
    return {
        **view,
        "request": request,
        "policy_evaluation": None if policy is None else {"harness": policy.get("harness")},
        "tasks_digest": hashlib.sha256(json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }


class EvaluationReads(EvaluationCallReads):
    """Reads the artifact evaluations of a service's scenarios, their rollouts, and the calls of their rollouts.

    Values: ``source`` supplies scoped evaluation reads and owners. ``queue`` holds the rollouts.
    The reader extends ``EvaluationCallReads`` with rollout pages
    and evaluation status. ``ended_progress`` keeps the
    progress of ended evaluations for ``status_json``, and ``ended_summaries`` keeps their summaries for
    ``summaries_json``, at most ``ENDED_PROGRESS_ENTRIES``, in the order of their last use; ``ended_summaries_lock``
    guards ``ended_summaries``.

    Purpose: service assembly shares one reader across evaluation queries and result processing. The read routes
    call ``get``, ``newest``, ``newest_for_list``, ``status_json``, ``summaries_json``, ``rollout_page_json``,
    ``rollouts_json``, ``calls_json``, ``call_json``, ``trajectories_json``, ``exported_rollouts`` and
    ``rollout_trajectories``. No method changes an evaluation or a rollout. ``status_json`` caches saved progress.
    ``rollout_views`` caches the call totals of an ended rollout.
    """

    def __init__(self, source: EvaluationSource, queue: WorkQueue, store: DataStore | None) -> None:
        super().__init__(source, queue, store)
        self.ended_progress = EndedProgress()
        self.ended_summaries: OrderedDict[tuple[str, str, float], dict[str, object]] = OrderedDict()
        self.ended_summaries_lock = threading.Lock()
        self.running_rollouts_kept: OrderedDict[tuple[str, str], tuple[int, dict[str, WorkItem]]] = OrderedDict()
        self.running_rollouts_lock = threading.Lock()

    def running_rollouts(self, evaluation_id: str, scenario: str) -> tuple[WorkItem, ...]:
        """``rollouts(evaluation_id, scenario, payload=False)`` for an evaluation that has not ended, whose status a
        client reads again and again while few of its rollouts change.

        The reader keeps the items of the last read of each of ``RUNNING_ROLLOUTS_KEPT`` evaluations
        (``running_rollouts_kept``: the ``after_sequence`` of its next read, and the items by ID in task and
        repeat order). A read asks the queue only for the items that changed since (``WorkQueue.prefix_changes``).
        When the queue then counts another number of items than the reader holds, an item was removed, and the
        reader reads them all again (``PrefixChanges``). ``forget_rollouts`` drops what it keeps of an evaluation."""
        key = (scenario, evaluation_id)
        with self.running_rollouts_lock:
            sequence, kept = self.running_rollouts_kept.get(key, (0, {}))
        prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
        changes = self.queue.prefix_changes(
            EVALUATIONS_QUEUE, sequence, scenario=scenario, kind=EVALUATION_ROLLOUT_KIND, id_prefix=prefix
        )
        if changes.items:
            # A new dict: another thread may read ``kept`` now.
            items = {**kept, **{item.id: item for item in changes.items}}
            if len(items) != len(kept):
                items = dict(sorted(items.items(), key=lambda entry: item_position(entry[0])[1:]))
        else:
            items = kept
        sequence = changes.sequence
        if len(items) != changes.count:
            # The whole read comes after the read of the changes, so it holds each change up to ``sequence``. A
            # sequence that it shows is no such bound: a queue can read the set in pages, one after the other.
            items = {item.id: item for item in self.rollouts(evaluation_id, scenario, payload=False)}
        with self.running_rollouts_lock:
            # A read that began later can have stored newer items already.
            if self.running_rollouts_kept.get(key, (0, {}))[0] <= sequence:
                self.running_rollouts_kept[key] = (sequence, items)
                self.running_rollouts_kept.move_to_end(key)
                while len(self.running_rollouts_kept) > RUNNING_ROLLOUTS_KEPT:
                    self.running_rollouts_kept.popitem(last=False)
        return tuple(items.values())

    def forget_rollouts(self, evaluation_id: str, scenario: str) -> None:
        """Drop the rollouts that ``running_rollouts`` keeps of an evaluation, such as one that ended."""
        with self.running_rollouts_lock:
            self.running_rollouts_kept.pop((scenario, evaluation_id), None)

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

    def rollout_page_json(
        self,
        scenario: str,
        evaluation_id: str,
        *,
        offset: int,
        limit: int,
        calls: bool,
        state: str = "all",
        benchmark: str | None = None,
        lowest_first: bool = False,
    ) -> dict[str, object] | None:
        """The requested rollout page. The total counts rollouts in the current filter."""
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        request = stored.request
        per_task = request.rollouts_per_task
        task_indexes: Sequence[int] = range(len(request.task_names))
        if benchmark is not None:
            benchmarks = request.collection.benchmarks if request.collection is not None else ()
            names = next((set(names) for key, names in benchmarks if key == benchmark), set())
            task_indexes = [index for index, name in enumerate(request.task_names) if name in names]
        items: tuple[WorkItem, ...] | None = None
        means: dict[int, float | None] = {}
        needs_all_items = state != "all" or lowest_first
        include_task_means = needs_all_items or benchmark is not None
        filtered_states: Collection[str] | None = None
        if needs_all_items:
            if not lowest_first:
                if state == "running":
                    filtered_states = ("assigned", "running")
                elif state == "failed":
                    filtered_states = FINAL_STATES
            if filtered_states is None and stored.finished_at is None:
                items = self.running_rollouts(evaluation_id, scenario)
            else:
                items = self.rollouts(evaluation_id, scenario, payload=False, states=filtered_states)
        elif include_task_means:
            page_tasks = task_indexes[offset // per_task : (offset + limit - 1) // per_task + 1]
            item_ids = [
                rollout_item_id(evaluation_id, index, repeat) for index in page_tasks for repeat in range(per_task)
            ]
            items = self.rollout_items_by_id(item_ids)
        if include_task_means and filtered_states is None:
            scores: dict[int, list[RolloutScore]] = {}
            for item in items or ():
                if item.scenario == scenario and item.state == "finished" and not rollout_waits(item):
                    scores.setdefault(item_position(item.id)[1], []).append(rollout_result(item).score)
            means = {index: mean_score(values) for index, values in scores.items()}
        if lowest_first:
            task_indexes = sorted(task_indexes, key=lambda index: (means.get(index) is None, means.get(index) or 0))
        if state == "all":
            total = len(task_indexes) * per_task
            positions = [
                (task_indexes[position // per_task], position % per_task)
                for position in range(offset, min(offset + limit, total))
            ]
            if items is None:
                item_ids = [rollout_item_id(evaluation_id, index, repeat) for index, repeat in positions]
                items = self.rollout_items_by_id(item_ids)
        else:
            selected_tasks = set(task_indexes)
            matching: dict[int, list[int]] = {}
            for item in items or ():
                _, index, repeat = item_position(item.id)
                if index not in selected_tasks or rollout_waits(item):
                    continue
                if (state == "running" and item.state in ("assigned", "running")) or (
                    state == "failed" and rollout_ended(item) and not rollout_cancelled(item) and rollout_failed(item)
                ):
                    matching.setdefault(index, []).append(repeat)
            matching_positions = [(index, repeat) for index in task_indexes for repeat in matching.get(index, ())]
            total = len(matching_positions)
            positions = matching_positions[offset : offset + limit]
            if filtered_states is not None and positions:
                page_task_set = {index for index, _ in positions}
                if "finished" in filtered_states:
                    mean_source: list[WorkItem] | tuple[WorkItem, ...] = items or ()
                else:
                    # Query existing finished items per page task instead of loading the whole evaluation history
                    # or synthesizing rollouts_per_task absent IDs.
                    mean_source = [
                        found
                        for index in sorted(page_task_set)
                        for found in self.queue.items(
                            EVALUATIONS_QUEUE,
                            id_prefix=rollout_item_id(evaluation_id, index, 0).rsplit(":", 1)[0] + ":",
                            payload=False,
                            states=("finished",),
                        )
                    ]
                scores = {}
                for item in mean_source:
                    if item.scenario == scenario and item.state == "finished" and not rollout_waits(item):
                        index = item_position(item.id)[1]
                        if index in page_task_set:
                            scores.setdefault(index, []).append(rollout_result(item).score)
                means = {index: mean_score(values) for index, values in scores.items()}
        page_ids = {rollout_item_id(evaluation_id, index, repeat) for index, repeat in positions}
        views = self.rollout_views(
            scenario,
            stored,
            [item for item in items or () if item.id in page_ids and item.scenario == scenario],
            positions=positions,
            calls=calls,
        )
        page: dict[str, object] = {"rollouts": views, "total": total, "offset": offset}
        if include_task_means:
            page["task_means"] = {index: means.get(index) for index, _ in positions}
        return page

    def rollouts_json(self, scenario: str, evaluation_id: str, *, calls: bool = True) -> list[dict[str, Any]] | None:
        """The rollouts of one evaluation, in task and repeat order, each as ``{task, task_index, repeat, state,
        attempt_count, started_at, ended_at, score, outcome, rewards, error, cause, trial_exception, truncated_calls,
        calls, verifier_calls, latest_calls}``; None when ``scenario`` has no evaluation ``evaluation_id``.

        ``state`` is the rollout's queue state, or ``waiting`` for a rollout that ``max_concurrent_rollouts`` keeps
        out of the queue yet, also one that a retry or a resume runs again (``rollout_waits``). ``started_at`` and
        ``ended_at`` are its work item's times; a rollout that waits to run again has no ``ended_at``, ``score`` or
        ``error``. ``outcome`` is the state of its ``RolloutOutcome``, and null until the rollout ended
        (``rollout_ended``).
        ``score`` is the rollout's ``RolloutScore`` as JSON once it finished, else null; ``rewards`` is every reward
        of its verifier (``verifier_rewards``, RFC #1297), and null when it has none, as for a rollout that finished
        before Reef kept them; ``error`` is the reason of a failed rollout, else null. ``calls`` is the ``EvaluationCallTotals`` of the rollout's kept agent calls as JSON,
        or null when the data store keeps no agent call of it; ``verifier_calls`` is the same for its verifier calls.
        ``latest_calls`` gives the agent totals for ``attempt_count`` only, or null without a kept call for it.
        It reads the call totals that the data store keeps (``EvaluationCallTotalStore.read``), and the calls of an
        ended rollout whose totals miss agent calls, which it repairs; until the store knows every total, it reads
        the metadata of the calls. With ``calls`` false, it reads the queue only and omits all three totals.
        """
        stored = self.get(scenario, evaluation_id)
        if stored is None:
            return None
        if stored.finished_at is None:
            items = self.running_rollouts(evaluation_id, scenario)
        else:
            items = self.rollouts(evaluation_id, scenario, payload=False)
        return self.rollout_views(scenario, stored, items, calls=calls)

    def rollout_items_by_id(self, item_ids: Sequence[str]) -> tuple[WorkItem, ...]:
        """The rollout items ``item_ids`` that the queue holds, in that order, without their payload
        (``EvaluationReads.rollouts``)."""
        if not item_ids:
            return ()
        return self.queue.read_items(EVALUATIONS_QUEUE, item_ids, payload=False)

    def rollout_views(
        self,
        scenario: str,
        stored: StoredEvaluation,
        items: Sequence[WorkItem],
        *,
        calls: bool,
        positions: Sequence[tuple[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Render all rollouts, or the specified positions in their requested order."""
        views: dict[tuple[int, int], dict[str, Any]] = {}
        for item in items:
            # The items can come without their payload, so the ID gives the rollout's task and repeat.
            _, task_index, repeat = item_position(item.id)
            waits = rollout_waits(item)
            result = (
                EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" and not waits else None
            )
            outcome = rollout_outcome(item) if rollout_ended(item) else None
            views[task_index, repeat] = {
                "task": stored.request.task_names[task_index],
                "task_index": task_index,
                "repeat": repeat,
                "state": "waiting" if waits else item.state,
                "attempt_count": item.attempt_count,
                "stopped_attempt_count": item.stopped_attempt_count,
                "deferred_attempt_count": item.deferred_attempt_count,
                "attempts": rollout_attempt_views(item),
                "started_at": item.started_at,
                "attempt_started_at": item.attempt_started_at,
                "ended_at": None if waits else item.ended_at,
                "score": None if result is None else result.score.to_json(),
                "outcome": None if outcome is None else outcome.state,
                "rewards": None if result is None or result.rewards is None else dict(result.rewards),
                # A rollout that finished with a failed score keeps its reason in its result. A rollout that
                # waits for a retry shows no result of its last attempt.
                "error": None if waits else (item.error if result is None else result.error),
                # A cancel or a stop ended a rollout whose work did not fail, so it has no cause, as in the progress.
                "cause": None if outcome is None else outcome.cause,
                "trial_exception": None if result is None else result.trial_exception,
                "truncated_calls": None if result is None else result.truncated_calls,
            }
        request = stored.request
        ordered: Iterator[tuple[int, int]]
        if positions is None:
            ordered = (
                divmod(position, request.rollouts_per_task)
                for position in range(len(request.task_names) * request.rollouts_per_task)
            )
        else:
            ordered = iter(positions)
        listed = [
            views.get((index, repeat))
            or {
                "task": request.task_names[index],
                "task_index": index,
                "repeat": repeat,
                "state": "waiting",
                "attempt_count": 0,
                "stopped_attempt_count": 0,
                "deferred_attempt_count": 0,
                "attempts": [],
                "started_at": None,
                "attempt_started_at": None,
                "ended_at": None,
                "score": None,
                "outcome": None,
                "rewards": None,
                "error": None,
                "cause": None,
                "trial_exception": None,
                "truncated_calls": None,
            }
            for index, repeat in ordered
        ]
        if not calls:
            return listed
        evaluation_id = stored.evaluation_id
        by_position = {item_position(item.id)[1:]: item for item in items}
        place = self.call_store(scenario)
        wanted = None if positions is None else [(view["task_index"], view["repeat"]) for view in listed]
        kept = None if place is None else place[0].call_totals.read(place[1], scenario, evaluation_id, wanted)
        if kept is None:
            kept = self.added_up_calls(scenario, stored, listed, by_position, every_rollout=positions is None)
        elif place is not None:
            for view in listed:
                position = (view["task_index"], view["repeat"])
                queued = by_position.get(position)
                if (
                    queued is None
                    or not rollout_ended(queued)
                    or agent_calls_kept(queued, agent_counts(kept.get(position, {})))
                ):
                    continue
                # An ended rollout whose totals miss agent calls: an older writer kept them without totals.
                summed = sum_evaluation_calls(
                    item.metadata
                    for item in evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=position)
                )
                totals = summed.get((scenario, evaluation_id, *position), {})
                kept[position] = totals
                if agent_calls_kept(queued, agent_counts(totals)):
                    place[0].call_totals.write(place[1], scenario, evaluation_id, position, totals)
        fields: tuple[tuple[Caller, str], ...] = (("agent", "calls"), ("verifier", "verifier_calls"))
        for view in listed:
            of_rollout = kept.get((view["task_index"], view["repeat"]), {})
            latest = of_rollout.get((view["attempt_count"], "agent"))
            view["latest_calls"] = None if latest is None else latest.to_json()
            for attempt_view in view["attempts"]:
                attempt_number = attempt_view["attempt"]
                attempt_calls = of_rollout.get((attempt_number, "agent"))
                attempt_verifier = of_rollout.get((attempt_number, "verifier"))
                attempt_view["calls"] = None if attempt_calls is None else attempt_calls.to_json()
                attempt_view["verifier_calls"] = None if attempt_verifier is None else attempt_verifier.to_json()
            for caller, field in fields:
                parts = [found for (_, of_caller), found in of_rollout.items() if of_caller == caller]
                view[field] = (
                    None
                    if not parts
                    else EvaluationCallTotals(
                        sum(part.count for part in parts),
                        sum(part.failed for part in parts),
                        sum(part.prompt_tokens for part in parts),
                        sum(part.completion_tokens for part in parts),
                    ).to_json()
                )
        return listed

    def added_up_calls(
        self,
        scenario: str,
        stored: StoredEvaluation,
        listed: Sequence[Mapping[str, Any]],
        by_position: Mapping[tuple[int, int], WorkItem],
        *,
        every_rollout: bool,
    ) -> dict[tuple[int, int], RolloutCallTotals]:
        """The ``RolloutCallTotals`` of the rollouts ``listed`` of ``stored``, from their kept calls, while the data
        store does not know the call totals yet. A rollout that no worker took has no call, so it is not read. With
        ``every_rollout`` and more than ``SINGLE_ROLLOUT_READS`` rollouts to read, one pass reads all the calls of
        the evaluation."""
        place = self.call_store(scenario)
        unread: list[tuple[int, int]] = []
        for view in listed:
            position = (view["task_index"], view["repeat"])
            queued = by_position.get(position)
            # An ended evaluation can outlive its items, and keeps their calls.
            if not (queued.attempt_count == 0 if queued is not None else stored.finished_at is None):
                unread.append(position)
        if place is None or not unread:
            return {}
        evaluation_id = stored.evaluation_id
        kept: Iterator[StoredItem]
        if every_rollout and len(unread) > SINGLE_ROLLOUT_READS:
            kept = evaluation_call_items(*place, scenario, evaluation_id, content=False)
        else:
            kept = (
                call_item
                for position in unread
                for call_item in evaluation_call_items(
                    *place, scenario, evaluation_id, content=False, rollout=position
                )
            )
        summed = sum_evaluation_calls(item.metadata for item in kept)
        return {
            position: summed[(scenario, evaluation_id, *position)]
            for position in unread
            if (scenario, evaluation_id, *position) in summed
        }

    def status_json(
        self,
        scenario: str,
        evaluations: Sequence[StoredEvaluation],
        *,
        score_levels: bool = False,
        include_task_digests: bool = False,
    ) -> list[dict[str, object]]:
        """Each of ``evaluations`` as the status routes answer it: ``StoredEvaluation.to_json`` and its
        ``progress`` (``evaluation_progress``), null without rollouts or a dedicated server request. It reads the rollouts
        of these evaluations only, not those of the scenario's other evaluations, and not those of an ended
        evaluation whose progress, or lack of rollouts, ``ended_progress`` or the evaluation store keeps
        (``EvaluationStore.keep_ended_progress``). ``include_task_digests`` passes to ``StoredEvaluation.to_json``:
        when it is true, the request of each evaluation that pinned its task files has ``task_digests``."""
        return [
            view
            for view, saved in self.status_views(
                scenario, evaluations, score_levels=score_levels, include_task_digests=include_task_digests
            )
        ]

    def status_views(
        self,
        scenario: str,
        evaluations: Sequence[StoredEvaluation],
        *,
        score_levels: bool = False,
        include_task_digests: bool = False,
    ) -> Iterator[tuple[dict[str, object], bool]]:
        """Yield each status and whether that view used saved progress, so only settled summaries enter the cache."""
        now = time.time()
        cached = [self.ended_progress.read(scenario, stored) for stored in evaluations]
        unread = [
            stored.evaluation_id
            for stored, entry in zip(evaluations, cached, strict=True)
            if stored.finished_at is not None and (entry is None or not entry.saved)
        ]
        stored_progress: dict[str, tuple[float, dict[str, JsonValue] | None]] = {}
        if unread:
            try:
                with self.source.evaluation_store(scenario) as store:
                    stored_progress = store.ended_progress(unread)
            except (InternalError, ServiceUnavailableError, OSError):
                if any(
                    stored.finished_at is not None and entry is None
                    for stored, entry in zip(evaluations, cached, strict=True)
                ):
                    raise
        for stored, entry in zip(evaluations, cached, strict=True):
            if stored.evaluation_id in stored_progress:
                finished_at, progress = stored_progress[stored.evaluation_id]
                if stored.finished_at != finished_at:
                    # The queue and the stored progress now describe a later attempt.
                    yield {**stored.to_json(include_task_digests=include_task_digests), "progress": None}, False
                    continue
                if progress is not None and not stored.request.task_names and progress.get("total") == 0:
                    # Earlier versions counted an absent task plan as zero planned rollouts.
                    total = sum(cast(int, progress.get(key, 0)) for key in ("ended", "cancelled"))
                    if stored.result is not None:
                        total = len(stored.result.scores.tasks) * stored.result.scores.count
                    scored = cast(int, progress["scored"])
                    total = max(total, scored)
                    progress = {**progress, "total": total, "scored_share": scored / total if total else None}
                    levels = progress.get("score_levels")
                    if isinstance(levels, dict):
                        progress["score_levels"] = {**levels, "pending": 0}
                if progress is not None and "trial_end_known" not in progress:
                    # Progress that an older Reef kept has no trial-end counts: none of its rollouts has a known end.
                    unknown: dict[str, JsonValue] = {"trial_end_known": 0, "timed_out": 0, "truncated": 0}
                    progress = {
                        **unknown,
                        **progress,
                        "benchmarks": [
                            {**unknown, **cast(dict[str, JsonValue], row)}
                            for row in cast(list[JsonValue], progress["benchmarks"])
                        ],
                    }
                if progress is not None and "failed_by_cause" not in progress:
                    # Progress that an older Reef kept did not count causes. Its rollouts can still name theirs, so a
                    # count of each as a harness error could disagree with them: the counts are unknown.
                    rows = [progress, *cast(list[dict[str, JsonValue]], progress["benchmarks"])]
                    with_causes: list[dict[str, JsonValue]] = [
                        {
                            **row,
                            "failed_by_cause": None,
                            "scored_share": (
                                cast(int, row["scored"]) / cast(int, row["total"]) if row["total"] else None
                            ),
                        }
                        for row in rows
                    ]
                    progress = {**with_causes[0], "benchmarks": cast(list[JsonValue], with_causes[1:])}
                collection = stored.request.collection
                if progress is not None and collection is not None and collection.average == "benchmark":
                    # Older progress averaged only the benchmarks with scores. Their separate means survived retention.
                    benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                    progress = {
                        **progress,
                        "mean_score": mean_benchmark_score(
                            cast(float | None, row["mean_score"]) for row in benchmarks
                        ),
                    }
                entry = ProgressEntry(progress, saved=True)
                self.ended_progress.add(scenario, stored.evaluation_id, finished_at, entry)
            elif entry is not None:
                progress = entry.progress
            else:
                if stored.finished_at is None:
                    items = self.running_rollouts(stored.evaluation_id, scenario)
                else:
                    self.forget_rollouts(stored.evaluation_id, scenario)
                    items = self.rollouts(stored.evaluation_id, scenario, payload=False)
                progress = self.progress(stored, items, now)
                if stored.finished_at is not None:
                    current = self.get(scenario, stored.evaluation_id)
                    if current is None or current.finished_at != stored.finished_at:
                        yield {**stored.to_json(include_task_digests=include_task_digests), "progress": None}, False
                        continue
                if stored.finished_at is not None and all(rollout_ended(item) for item in items):
                    self.ended_progress.add(
                        scenario, stored.evaluation_id, stored.finished_at, ProgressEntry(progress, saved=False)
                    )
            if progress is not None and not score_levels:
                benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                progress = {key: value for key, value in progress.items() if key != "score_levels"}
                progress["benchmarks"] = [
                    {key: value for key, value in benchmark.items() if key != "score_levels"}
                    for benchmark in benchmarks
                ]
            view = {**stored.to_json(include_task_digests=include_task_digests), "progress": progress}
            yield view, entry is not None and entry.saved

    def summaries_json(self, scenario: str, *, limit: int = 50) -> list[dict[str, object]]:
        """At most ``limit`` evaluations of ``scenario``, newest first, each as its ``evaluation_summary`` with its
        ``progress`` and its ``start_id``: the ID of the start that made it, null for a start without an ID.

        The summary of an ended evaluation does not change until a retry or a resume gives it a new
        ``finished_at``. ``ended_summaries`` keeps it under ``(scenario, evaluation_id, finished_at)``, once
        ``ended_progress`` holds its saved progress, for at most ``ENDED_PROGRESS_ENTRIES`` evaluations in the order of
        their last use. So a list reads and parses the request and the result of an ended evaluation once.
        """
        with self.source.evaluation_store(scenario) as store:
            ends = store.newest_ends(limit=limit)
            with self.ended_summaries_lock:
                kept = {
                    evaluation_id: self.ended_summaries[key]
                    for evaluation_id, finished_at in ends
                    if finished_at is not None
                    and (key := (scenario, evaluation_id, finished_at)) in self.ended_summaries
                }
                for evaluation_id, finished_at in ends:
                    if evaluation_id in kept:
                        self.ended_summaries.move_to_end((scenario, evaluation_id, cast(float, finished_at)))
            read = store.read_for_list([evaluation_id for evaluation_id, _ in ends if evaluation_id not in kept])
            listed = [evaluation_id for evaluation_id, _ in ends]
            start_ids = store.start_ids(listed) if isinstance(store, KeyedEvaluationStore) else {}
        for stored, (view, saved) in zip(read, self.status_views(scenario, read), strict=True):
            summary = kept[stored.evaluation_id] = evaluation_summary(view)
            if stored.finished_at is not None and saved:
                with self.ended_summaries_lock:
                    self.ended_summaries[(scenario, stored.evaluation_id, stored.finished_at)] = summary
                    if len(self.ended_summaries) > ENDED_PROGRESS_ENTRIES:
                        self.ended_summaries.popitem(last=False)
        # An evaluation that was deleted between the two reads is not listed.
        return [
            {**kept[evaluation_id], "start_id": start_ids.get(evaluation_id)}
            for evaluation_id in listed
            if evaluation_id in kept
        ]

    def newest(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario``, newest first."""
        with self.source.evaluation_store(scenario) as store:
            return store.newest(limit=limit)

    def newest_for_list(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario`` for an HTTP list, newest first."""
        with self.source.evaluation_store(scenario) as store:
            return store.newest_for_list(limit=limit)


__all__ = [
    "EvaluationReads",
]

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
from collections import Counter, OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any, cast

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_progress import (
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_failure_cause,
    rollout_result,
    rollout_waits,
)
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.operations.evaluation_trajectories import (
    StoredCalls,
    attempt_trajectories,
    iter_attempt_trajectories,
    verifier_trajectory,
)
from reef.core.evaluation import (
    Caller,
    EvaluationCall,
    EvaluationCallTotals,
    RolloutScore,
    mean_benchmark_score,
    mean_score,
)
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    agent_calls_kept,
    item_position,
    rollout_item_id,
    rollout_of,
)
from reef.storage.coordination.work_queue import FINAL_STATES, JsonValue, WorkItem
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import (
    RolloutCallTotals,
    check_evaluation_trajectory,
    record_source,
    sum_evaluation_calls,
)
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import KeyedEvaluationStore, StoredEvaluation
from reef.storage.scenario.record_items import (
    evaluation_call_items,
    evaluation_call_summary,
    evaluation_trajectory_items,
    stored_evaluation_call,
)

#: The seconds after the end of a rollout item after which a reader takes its kept calls as complete, though the store
#: misses some (``EvaluationReads.rollout_calls_kept``): a worker keeps its calls within seconds, so a call that is
#: still missing then was lost.
CALLS_SETTLE_SECONDS = 1800.0


#: The most ended evaluations whose progress one ``EndedProgress`` keeps.
ENDED_PROGRESS_ENTRIES = 10_000


class EndedProgress:
    """The progress of ended evaluations, so that a list of evaluations does not read their rollouts again.

    Values: ``entries`` maps the key ``(scenario, evaluation_id, finished_at)`` of an ended evaluation to its
    ``evaluation_progress``, computed from rollouts that had all ended (``rollout_ended``), or to None when the queue
    held none of its rollouts. It holds at most
    ``ENDED_PROGRESS_ENTRIES`` keys, in the order of their last use. ``lock`` guards ``entries`` for the threads of
    concurrent routes.

    The rollouts of an ended evaluation stay ended until a retry or a resume reopens the evaluation, and its next end
    gives it a new ``finished_at``. So a key describes one run of the evaluation, and its progress does not change.
    An ended evaluation gets no new rollout, so one without rollouts keeps none.
    An entry outlives the queue's deletion of the rollouts after their retention: the list then shows the progress
    that they gave, not null.

    Operations: ``read(scenario, stored)`` is ``(True, entry)`` for the entry of ``stored``'s key, or
    ``(False, None)`` when ``stored`` runs or has no entry. ``add(scenario, stored, items, progress)`` keeps
    ``progress``, None for an evaluation without rollouts, under ``stored``'s key when ``stored`` ended
    and every one of ``items``, its rollouts, ended; else it keeps nothing. Above ``ENDED_PROGRESS_ENTRIES``, the
    least recently used key goes.

    Purpose: ``EvaluationReads.status_json`` reads an entry before it reads an evaluation's rollouts, and adds
    one after it computed the progress of an ended evaluation.
    """

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[str, str, float], dict[str, JsonValue] | None] = OrderedDict()
        self.lock = threading.Lock()

    def read(self, scenario: str, stored: StoredEvaluation) -> tuple[bool, dict[str, JsonValue] | None]:
        if stored.finished_at is None:
            return False, None
        key = (scenario, stored.evaluation_id, stored.finished_at)
        with self.lock:
            if key not in self.entries:
                return False, None
            self.entries.move_to_end(key)
            return True, self.entries[key]

    def add(
        self, scenario: str, stored: StoredEvaluation, items: Sequence[WorkItem], progress: dict[str, JsonValue] | None
    ) -> None:
        # A cancel stores the ended evaluation before it ends the rollouts: a reader in between keeps nothing.
        if stored.finished_at is None or not all(rollout_ended(item) for item in items):
            return
        with self.lock:
            self.entries[(scenario, stored.evaluation_id, stored.finished_at)] = progress
            if len(self.entries) > ENDED_PROGRESS_ENTRIES:
                self.entries.popitem(last=False)


#: The most rollouts whose calls a read of every rollout of an evaluation reads one rollout at a time, while the
#: data store does not know the call totals yet. Above it, the read takes all the calls of the evaluation in one pass.
SINGLE_ROLLOUT_READS = 256


def agent_counts(totals: RolloutCallTotals) -> dict[int, int]:
    """The number of agent calls of each attempt in ``totals``, by attempt, as ``agent_calls_kept`` reads them."""
    return {attempt: found.count for (attempt, caller), found in totals.items() if caller == "agent"}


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


class EvaluationReads:
    """Reads the artifact evaluations of a service's scenarios, their rollouts, and the calls of their rollouts.

    Values: ``dispatcher`` holds the scenarios. ``queue`` is the dispatcher's work queue, which holds the rollouts.
    ``results`` lists the rollouts of an evaluation (``EvaluationResults.rollouts``): in control's app, the
    ``results`` of its ``ArtifactEvaluations``. ``ended_progress`` keeps the
    progress of ended evaluations for ``status_json``, and ``ended_summaries`` keeps their summaries for
    ``summaries_json``, at most ``ENDED_PROGRESS_ENTRIES``, in the order of their last use; ``ended_summaries_lock``
    guards ``ended_summaries``.

    Purpose: the app makes one beside its ``ArtifactEvaluations`` (``reef.control.api.app``). The evaluation read routes
    call ``get``, ``newest``, ``newest_for_list``, ``status_json``, ``summaries_json``, ``rollout_page_json``,
    ``rollouts_json``, ``calls_json``, ``call_json``, ``trajectories_json``, ``exported_rollouts`` and
    ``rollout_trajectories``. No method changes an evaluation or a rollout. ``status_json`` keeps the progress of an
    ended evaluation that it computed, and ``rollout_views`` the call totals of an ended rollout.
    """

    def __init__(self, dispatcher: Dispatcher, results: EvaluationResults) -> None:
        self.dispatcher = dispatcher
        self.queue = dispatcher.queue
        self.results = results
        self.ended_progress = EndedProgress()
        self.ended_summaries: OrderedDict[tuple[str, str, float], dict[str, object]] = OrderedDict()
        self.ended_summaries_lock = threading.Lock()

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
            items = self.results.rollouts(evaluation_id, scenario, payload=False, states=filtered_states)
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
        attempt_count, started_at, ended_at, score, rewards, error, trial_exception, truncated_calls, calls,
        verifier_calls, latest_calls}``; None when ``scenario`` has no evaluation ``evaluation_id``.

        ``state`` is the rollout's queue state, or ``waiting`` for a rollout that ``max_concurrent_rollouts`` keeps
        out of the queue yet, also one that a retry or a resume runs again (``rollout_waits``). ``started_at`` and
        ``ended_at`` are its work item's times; a rollout that waits to run again has no ``ended_at``, ``score`` or
        ``error``.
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
        items = self.results.rollouts(evaluation_id, scenario, payload=False)
        return self.rollout_views(scenario, stored, items, calls=calls)

    def rollout_items_by_id(self, item_ids: Sequence[str]) -> tuple[WorkItem, ...]:
        """The rollout items ``item_ids`` that the queue holds, in that order, without their payload
        (``EvaluationResults.rollouts``)."""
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
            views[task_index, repeat] = {
                "task": stored.request.task_names[task_index],
                "task_index": task_index,
                "repeat": repeat,
                "state": "waiting" if waits else item.state,
                "attempt_count": item.attempt_count,
                "stopped_attempt_count": item.stopped_attempt_count,
                "deferred_attempt_count": item.deferred_attempt_count,
                "started_at": item.started_at,
                "ended_at": None if waits else item.ended_at,
                "score": None if result is None else result.score.to_json(),
                "rewards": None if result is None or result.rewards is None else dict(result.rewards),
                # A rollout that finished with a failed score keeps its reason in its result. A rollout that
                # waits for a retry shows no result of its last attempt.
                "error": None if waits else (item.error if result is None else result.error),
                # A cancel or a stop ended a rollout whose work did not fail, so it has no cause, as in the progress.
                "cause": (
                    rollout_failure_cause(item) if rollout_ended(item) and not rollout_cancelled(item) else None
                ),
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
                "started_at": None,
                "ended_at": None,
                "score": None,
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

    def call_store(self, scenario: str) -> tuple[DataStore, str] | None:
        """The data store that keeps the evaluation calls of ``scenario``, and the scenario's owner; None for a
        deployment without a data store, or for an unknown scenario."""
        owner = self.dispatcher.scenario_owner(scenario)
        data = self.dispatcher.data_store
        return None if data is None or owner is None else (data, owner)

    def rollout_calls_kept(self, scenario: str, evaluation_id: str, item: WorkItem, now: float) -> bool:
        """Whether a reader of the ended rollout item ``item`` of evaluation ``evaluation_id`` can take its kept calls
        as complete at the time ``now``: the store keeps each agent call that its attempts counted
        (``agent_calls_kept``), or ``CALLS_SETTLE_SECONDS`` passed since the item ended. A call that is missing then
        is lost, for example when its process was killed before the store kept it; the reader goes on without it.
        An item that has not ended is not complete."""
        if item.ended_at is None:
            return False
        if now - item.ended_at >= CALLS_SETTLE_SECONDS:
            return True
        task_index, repeat = item_position(item.id)[1:]
        kept = Counter(
            evaluation_call_summary(call).attempt
            for call in self.rollout_items(scenario, evaluation_id, task_index, repeat, "agent")
        )
        return agent_calls_kept(item, kept)

    def rollout_items(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller
    ) -> list[StoredItem]:
        """The items of the kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation, without
        their content, in attempt and then index order. It reads the calls of this rollout only."""
        place = self.call_store(scenario)
        kept = (
            ()
            if place is None
            else evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=(task_index, repeat))
        )
        found = [item for item in kept if evaluation_call_summary(item).caller == caller]
        summaries = {item.item_id: evaluation_call_summary(item) for item in found}
        return sorted(found, key=lambda item: (summaries[item.item_id].attempt, summaries[item.item_id].index))

    def rollout_calls(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        caller: Caller = "agent",
        *,
        attempt: int | None = None,
    ) -> Sequence[EvaluationCall]:
        """The kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation, of ``attempt`` only when
        it is given, in attempt and then index order. The content of a call is read when the sequence gives it
        (``StoredCalls``)."""
        place = self.call_store(scenario)
        items = self.rollout_items(scenario, evaluation_id, task_index, repeat, caller)
        if attempt is not None:
            items = [item for item in items if evaluation_call_summary(item).attempt == attempt]
        if place is None or not items:
            return ()
        data, owner = place
        return StoredCalls(data, owner, tuple(items))

    def calls_json(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller = "agent"
    ) -> list[dict[str, JsonValue]] | None:
        """The summaries of the kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation as JSON,
        in attempt and then index order; None when ``scenario`` has no evaluation ``evaluation_id``. It reads no
        content."""
        if self.get(scenario, evaluation_id) is None:
            return None
        items = self.rollout_items(scenario, evaluation_id, task_index, repeat, caller)
        return [evaluation_call_summary(item).to_json() for item in items]

    def call_json(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        attempt: int,
        index: int,
        caller: Caller = "agent",
    ) -> dict[str, JsonValue] | None:
        """The kept call with the key ``(task_index, repeat, attempt, caller, index)`` of one evaluation as JSON, with
        its bodies; None when ``scenario`` has no such evaluation or call. It reads the call's item by its ID."""
        place = self.call_store(scenario)
        if place is None or self.get(scenario, evaluation_id) is None:
            return None
        data, owner = place
        record_id = evaluation_call_id(evaluation_id, task_index, repeat, attempt, index, caller)
        item = data.read(owner, f"{scenario}/{record_id}")
        if item is None or item.kind != "record" or record_source(item.metadata) != "evaluation":
            return None
        return stored_evaluation_call(item).to_json()

    def trajectories_json(
        self, scenario: str, evaluation_id: str, task_index: int, repeat: int, caller: Caller = "agent"
    ) -> list[dict[str, Any]] | None:
        """The trajectories of ``caller`` of each attempt of rollout ``(task_index, repeat)`` of one evaluation, in
        attempt order; None when ``scenario`` has no evaluation ``evaluation_id``. A rollout that the queue does not
        hold has none. The agent's trajectories are stitched from its calls (``attempt_trajectories``). In each
        attempt, the verifier's trajectories are the files that it wrote (``verifier_trajectory``), in name order, and
        then the trajectories stitched from its calls."""
        if self.get(scenario, evaluation_id) is None:
            return None
        item = self.queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, task_index, repeat))
        if item is None:
            return []
        if caller == "agent":
            return self.rollout_trajectories(scenario, evaluation_id, item, every_attempt=True)
        rollout = rollout_of(item)
        place = self.call_store(scenario)
        written: list[StoredItem] = []
        if place is not None:
            data, owner = place
            # Filter on validated metadata first so we only fetch full content for this rollout's trajectories.
            matched: list[StoredItem] = []
            for found in evaluation_trajectory_items(data, owner, scenario, evaluation_id, content=False):
                try:
                    location = check_evaluation_trajectory(found.metadata.get("evaluation"), evaluation_id)
                except ValueError:
                    continue
                if (location["task_index"], location["repeat"]) == (task_index, repeat):
                    matched.append(found)
            matched.sort(
                key=lambda found: (found.metadata["evaluation"]["attempt"], found.metadata["evaluation"]["index"])
            )
            if matched:
                # Re-check metadata and sort on loaded items so a concurrent metadata update cannot slip through.
                eligible: list[StoredItem] = []
                for loaded in data.read_many(owner, [found.item_id for found in matched]):
                    if loaded.kind != "trajectory" or not loaded.item_id.startswith(f"{scenario}/"):
                        continue
                    try:
                        location = check_evaluation_trajectory(loaded.metadata.get("evaluation"), evaluation_id)
                    except ValueError:
                        continue
                    if (location["task_index"], location["repeat"]) == (task_index, repeat):
                        eligible.append(loaded)
                written = sorted(
                    eligible,
                    key=lambda found: (found.metadata["evaluation"]["attempt"], found.metadata["evaluation"]["index"]),
                )
        calls = self.rollout_calls(scenario, evaluation_id, task_index, repeat, "verifier")
        stitched = attempt_trajectories(scenario, evaluation_id, item, calls, "verifier")
        views = [verifier_trajectory(found, rollout) for found in written] + stitched
        # A stable sort keeps the files of an attempt before its stitched trajectories.
        return sorted(views, key=lambda view: view["extra"]["reef"]["evaluation"]["attempt"])

    def exported_rollouts(self, scenario: str, evaluation_id: str) -> tuple[WorkItem, ...] | None:
        """The rollout items of one evaluation, in task and repeat order, for an export of its trajectories; None when
        ``scenario`` has no evaluation ``evaluation_id``."""
        if self.get(scenario, evaluation_id) is None:
            return None
        return self.results.rollouts(evaluation_id, scenario)

    def rollout_trajectories(
        self,
        scenario: str,
        evaluation_id: str,
        item: WorkItem,
        *,
        every_attempt: bool,
        include_records: bool = True,
    ) -> list[dict[str, Any]]:
        """Return the trajectories from ``iter_rollout_trajectories`` as a list."""
        return list(
            self.iter_rollout_trajectories(
                scenario, evaluation_id, item, every_attempt=every_attempt, include_records=include_records
            )
        )

    def iter_rollout_trajectories(
        self,
        scenario: str,
        evaluation_id: str,
        item: WorkItem,
        *,
        every_attempt: bool,
        include_records: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield one conversation at a time, in the order defined by ``attempt_trajectories``.

        Set ``every_attempt=True`` to include earlier attempts. Otherwise, read only the last attempt.
        Set ``include_records=False`` to omit ``extra.reef.records``.
        """
        rollout = rollout_of(item)
        attempt = None if every_attempt else item.attempt_count
        calls = self.rollout_calls(scenario, evaluation_id, rollout.task_index, rollout.repeat, attempt=attempt)
        return iter_attempt_trajectories(scenario, evaluation_id, item, calls, include_records=include_records)

    def get(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """The evaluation ``evaluation_id`` of ``scenario``, or None."""
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.read(evaluation_id)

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
        now = time.time()
        views: list[dict[str, object]] = []
        # The evaluation's end keeps its progress in the store (``EvaluationResults.keep_progress``), so a new process
        # does not read its rollouts again. An evaluation that ended before Reef kept the progress has none: the
        # first list computes it and keeps it.
        unread = [
            stored.evaluation_id
            for stored in evaluations
            if stored.finished_at is not None and not self.ended_progress.read(scenario, stored)[0]
        ]
        stored_progress: dict[str, dict[str, JsonValue] | None] = {}
        if unread:
            with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
                store = current.store.evaluations
                stored_progress = store.ended_progress(unread)
        for stored in evaluations:
            kept, progress = self.ended_progress.read(scenario, stored)
            if not kept and stored.evaluation_id in stored_progress:
                progress = stored_progress[stored.evaluation_id]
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
                self.ended_progress.add(scenario, stored, (), progress)
            elif not kept:
                items = self.results.rollouts(stored.evaluation_id, scenario, payload=False)
                progress = self.results.progress(stored, items, now)
                self.ended_progress.add(scenario, stored, items, progress)
                if stored.finished_at is not None and self.ended_progress.read(scenario, stored)[0]:
                    store.keep_ended_progress(stored.evaluation_id, stored.finished_at, progress)
            if progress is not None and not score_levels:
                benchmarks = cast(list[dict[str, JsonValue]], progress["benchmarks"])
                progress = {key: value for key, value in progress.items() if key != "score_levels"}
                progress["benchmarks"] = [
                    {key: value for key, value in benchmark.items() if key != "score_levels"}
                    for benchmark in benchmarks
                ]
            views.append({**stored.to_json(include_task_digests=include_task_digests), "progress": progress})
        return views

    def summaries_json(self, scenario: str, *, limit: int = 50) -> list[dict[str, object]]:
        """At most ``limit`` evaluations of ``scenario``, newest first, each as its ``evaluation_summary`` with its
        ``progress`` and its ``start_id``: the ID of the start that made it, null for a start without an ID.

        The summary of an ended evaluation does not change until a retry or a resume gives it a new
        ``finished_at``. ``ended_summaries`` keeps it under ``(scenario, evaluation_id, finished_at)``, once
        ``ended_progress`` keeps its progress, for at most ``ENDED_PROGRESS_ENTRIES`` evaluations in the order of
        their last use. So a list reads and parses the request and the result of an ended evaluation once.
        """
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            store = current.store.evaluations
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
        for stored, view in zip(read, self.status_json(scenario, read), strict=True):
            summary = kept[stored.evaluation_id] = evaluation_summary(view)
            if stored.finished_at is not None and self.ended_progress.read(scenario, stored)[0]:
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
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.newest(limit=limit)

    def newest_for_list(self, scenario: str, *, limit: int = 50) -> tuple[StoredEvaluation, ...]:
        """At most ``limit`` evaluations of ``scenario`` for an HTTP list, newest first."""
        with self.dispatcher.locked_scenario(scenario, wait_for_newest_commit=False) as current:
            return current.store.evaluations.newest_for_list(limit=limit)


__all__ = [
    "CALLS_SETTLE_SECONDS",
    "EvaluationReads",
]

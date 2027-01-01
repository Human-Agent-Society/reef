"""Call and trajectory reads for ``EvaluationReads``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import replace
from typing import Any

from reef.control.evaluation_trajectories import (
    StoredCalls,
    attempt_trajectories,
    conversation_positions,
    iter_attempt_trajectories,
    verifier_trajectory,
)
from reef.core.evaluation.calls import Caller, EvaluationCall, EvaluationCallSummary
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    agent_calls_kept,
    item_position,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import check_evaluation_trajectory, record_source
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import EvaluationSource, StoredEvaluation
from reef.storage.scenario.record_items import (
    evaluation_call_items,
    evaluation_call_summary,
    evaluation_trajectory_items,
    stored_evaluation_call,
)

#: The seconds after the end of a rollout item after which a reader takes its kept calls as complete, though the store
#: misses some (``EvaluationCallReads.rollout_calls_kept``): a worker keeps its calls within seconds, so a call
#: that is still missing then was lost.
CALLS_SETTLE_SECONDS = 1800.0


def verifier_files(
    data: DataStore, owner: str, scenario: str, evaluation_id: str, task_index: int, repeat: int
) -> list[StoredItem]:
    """Load only this rollout's verifier files, in attempt and file index order."""

    def _matching(items: Iterable[StoredItem]) -> list[StoredItem]:
        matches: list[StoredItem] = []
        for item in items:
            if item.kind != "trajectory" or not item.item_id.startswith(f"{scenario}/"):
                continue
            try:
                location = check_evaluation_trajectory(item.metadata.get("evaluation"), evaluation_id)
            except ValueError:
                continue
            if (location["task_index"], location["repeat"]) == (task_index, repeat):
                matches.append(item)
        return sorted(
            matches, key=lambda item: (item.metadata["evaluation"]["attempt"], item.metadata["evaluation"]["index"])
        )

    metadata = evaluation_trajectory_items(data, owner, scenario, evaluation_id, content=False)
    matched = _matching(metadata)
    if not matched:
        return []
    # Metadata can change between the scan and the content read.
    return _matching(data.read_many(owner, [item.item_id for item in matched]))


def rollout_call_metadata(
    place: tuple[DataStore, str] | None,
    scenario: str,
    evaluation_id: str,
    task_index: int,
    repeat: int,
    caller: Caller,
) -> list[tuple[StoredItem, EvaluationCallSummary]]:
    """Pair the caller's items with their summaries in attempt and call order, without reading bodies."""
    if place is None:
        return []
    items = evaluation_call_items(*place, scenario, evaluation_id, content=False, rollout=(task_index, repeat))
    calls = []
    for item in items:
        summary = evaluation_call_summary(item)
        if summary.caller == caller:
            calls.append((item, summary))
    calls.sort(key=lambda call: (call[1].attempt, call[1].index))
    return calls


class EvaluationCallReads:
    """Read one evaluation and export the calls and trajectories of its rollouts.

    The source supplies evaluation records and their owners. The queue holds rollout work.
    The optional data store holds each owner's calls. All three belong to one deployment.
    The scored rollout processor uses these reads directly. ``EvaluationReads`` adds status and list operations for the HTTP routes.

    Lookup and export return None for a missing evaluation. An evaluation with no matching
    rollout or call has empty lists and no individual call. Summaries read metadata only.
    Call bodies load on access. Exports order rollouts by task and repeat, then conversations
    by attempt, with verifier files first. A reader considers an ended rollout complete once
    all counted calls arrive or the settlement interval expires.
    """

    def __init__(self, source: EvaluationSource, queue: WorkQueue, store: DataStore | None) -> None:
        self.source = source
        self.queue = queue
        self.store = store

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

    def get(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None:
        """The evaluation ``evaluation_id`` of ``scenario``, or None."""
        with self.source.evaluation_store(scenario) as store:
            return store.read(evaluation_id)

    def call_store(self, scenario: str) -> tuple[DataStore, str] | None:
        """The data store that keeps the evaluation calls of ``scenario``, and the scenario's owner; None for a
        deployment without a data store, or for an unknown scenario."""
        owner = self.source.scenario_owner(scenario)
        data = self.store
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
        calls = rollout_call_metadata(self.call_store(scenario), scenario, evaluation_id, task_index, repeat, "agent")
        return agent_calls_kept(item, Counter(summary.attempt for _, summary in calls))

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
        if place is None:
            return ()
        calls = rollout_call_metadata(place, scenario, evaluation_id, task_index, repeat, caller)
        items = tuple(item for item, summary in calls if attempt is None or summary.attempt == attempt)
        return StoredCalls(*place, items) if items else ()

    def calls_json(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        caller: Caller = "agent",
        *,
        conversations: bool = False,
    ) -> list[dict[str, JsonValue]] | None:
        """The summaries of the kept calls of ``caller`` of rollout ``(task_index, repeat)`` of one evaluation as JSON,
        in attempt and then index order; None when ``scenario`` has no evaluation ``evaluation_id``. It reads no
        content.

        With ``conversations``, each summary also has ``conversation``: the number of the call's conversation in its
        attempt, as in ``extra.reef.evaluation`` of the trajectories that Reef stitches from the calls, or null for a
        call in none, which failed or which a retry replaced. A store that keeps no links needs the content for it."""
        if self.get(scenario, evaluation_id) is None:
            return None
        place = self.call_store(scenario)
        calls = rollout_call_metadata(place, scenario, evaluation_id, task_index, repeat, caller)
        views = [summary.to_json() for _, summary in calls]
        if conversations and place is not None:
            stored = StoredCalls(*place, tuple(item for item, _ in calls))
            for view in views:
                view["conversation"] = None
            for groups in conversation_positions(scenario, evaluation_id, stored).values():
                for conversation, positions in enumerate(groups):
                    for position in positions:
                        views[position]["conversation"] = conversation
        return views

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
        item = data.read_reference(owner, f"{scenario}/{record_id}")
        if item is None or item.kind != "record" or record_source(item.metadata) != "evaluation":
            return None
        return stored_evaluation_call(item).to_json()

    def trajectories_json(
        self,
        scenario: str,
        evaluation_id: str,
        task_index: int,
        repeat: int,
        caller: Caller = "agent",
        *,
        chosen: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]] | None:
        """The trajectories of ``caller`` of each attempt of rollout ``(task_index, repeat)`` of one evaluation, in
        attempt order; None when ``scenario`` has no evaluation ``evaluation_id``. A rollout that the queue does not
        hold has none. The agent's trajectories are stitched from its calls (``attempt_trajectories``). In each
        attempt, the verifier's trajectories are the files that it wrote (``verifier_trajectory``), in name order, and
        then the trajectories stitched from its calls.

        ``chosen`` is ``(attempt, conversation)``: only the trajectory stitched from the calls of this conversation, or
        none when the attempt has no such conversation. It reads no other conversation."""
        if self.get(scenario, evaluation_id) is None:
            return None
        item = self.queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, task_index, repeat))
        if item is None:
            return []
        if chosen is not None:
            calls = self.rollout_calls(scenario, evaluation_id, task_index, repeat, caller, attempt=chosen[0])
            return list(iter_attempt_trajectories(scenario, evaluation_id, item, calls, caller, chosen=chosen))
        if caller == "agent":
            return self.rollout_trajectories(scenario, evaluation_id, item, every_attempt=True)
        rollout = rollout_of(item)
        place = self.call_store(scenario)
        written = [] if place is None else verifier_files(*place, scenario, evaluation_id, task_index, repeat)
        calls = self.rollout_calls(scenario, evaluation_id, task_index, repeat, "verifier")
        stitched = attempt_trajectories(scenario, evaluation_id, item, calls, "verifier")
        views = [verifier_trajectory(found, rollout) for found in written] + stitched
        # A stable sort keeps the files of an attempt before its stitched trajectories.
        return sorted(views, key=lambda view: view["extra"]["reef"]["evaluation"]["attempt"])

    def exported_rollouts(self, scenario: str, evaluation_id: str) -> tuple[WorkItem, ...] | None:
        """The rollout items of one evaluation, in task and repeat order, without their payloads, for an export of its
        trajectories; None when ``scenario`` has no evaluation ``evaluation_id``.

        Each rollout's payload is loaded one item at a time by ``iter_rollout_trajectories`` so an export does not hold
        every rollout's harness tree in memory at once.
        """
        if self.get(scenario, evaluation_id) is None:
            return None
        return self.rollouts(evaluation_id, scenario, payload=False)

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
        Set ``include_records=False`` to omit ``extra.reef.records``. When ``item`` has no payload (as returned by
        ``exported_rollouts``), load its payload from the evaluations queue while keeping the state, attempt count, and
        result of ``item``; yield nothing if the item is no longer stored.
        """
        if not item.payload:
            stored = self.queue.read(EVALUATIONS_QUEUE, item.id)
            if stored is None:
                return iter(())
            item = replace(item, payload=stored.payload)
        rollout = rollout_of(item)
        attempt = None if every_attempt else item.attempt_count
        calls = self.rollout_calls(scenario, evaluation_id, rollout.task_index, rollout.repeat, attempt=attempt)
        return iter_attempt_trajectories(scenario, evaluation_id, item, calls, include_records=include_records)


__all__ = [
    "CALLS_SETTLE_SECONDS",
    "EvaluationCallReads",
]

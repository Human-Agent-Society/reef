"""Call and trajectory reads for ``EvaluationReads``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.operations.evaluation_trajectories import (
    StoredCalls,
    attempt_trajectories,
    iter_attempt_trajectories,
    verifier_trajectory,
)
from reef.core.evaluation import Caller, EvaluationCall
from reef.core.work.evaluation import EVALUATIONS_QUEUE, agent_calls_kept, item_position, rollout_item_id, rollout_of
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.items import StoredItem
from reef.storage.data.metadata import check_evaluation_trajectory, record_source
from reef.storage.data.store import DataStore
from reef.storage.scenario.evaluations import StoredEvaluation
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


class EvaluationLookup(ABC):
    """Lookup contract that ``EvaluationCallReads`` uses to read one stored evaluation.

    Purpose: ``EvaluationReads`` implements this contract so ``EvaluationCallReads`` reads stored
    evaluations without mixin inheritance or import cycles.
    """

    @abstractmethod
    def get(self, scenario: str, evaluation_id: str) -> StoredEvaluation | None: ...


class EvaluationCallReads:
    """Reads the kept calls and trajectories of an evaluation's rollouts.

    Values: ``dispatcher`` supplies the data store and scenario owner. ``queue`` is
    ``dispatcher.queue`` and holds rollout items. ``results`` lists the rollouts of an
    evaluation. ``evaluations`` resolves stored evaluations through ``EvaluationLookup``.
    Purpose: ``EvaluationReads`` constructs one instance in ``__init__`` and delegates call
    and trajectory reads to it without mixin inheritance.
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        results: EvaluationResults,
        evaluations: EvaluationLookup,
    ) -> None:
        self.dispatcher = dispatcher
        self.queue = dispatcher.queue
        self.results = results
        self.evaluations = evaluations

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
        if self.evaluations.get(scenario, evaluation_id) is None:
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
        if place is None or self.evaluations.get(scenario, evaluation_id) is None:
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
        if self.evaluations.get(scenario, evaluation_id) is None:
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
        if self.evaluations.get(scenario, evaluation_id) is None:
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


__all__ = [
    "CALLS_SETTLE_SECONDS",
    "EvaluationCallReads",
    "EvaluationLookup",
]

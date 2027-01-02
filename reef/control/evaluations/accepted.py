"""How control stores an accepted evaluation and queues its first work (``AcceptedEvaluations``)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Literal

from reef.control.evaluation_progress import planned_rollout, rollout_work, template_work
from reef.control.evaluations import scheduling as evaluation_scheduling
from reef.control.evaluations.results import EvaluationResults
from reef.control.scenario.access import ScenarioAccess
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATIONS_QUEUE, EvaluationRollout, candidate_work
from reef.core.work.queue import NewWork
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStart,
    EvaluationStartConflictError,
    EvaluationStore,
    KeyedEvaluationStore,
    StoredEvaluation,
)

#: The owner that every evaluation of the work queue stores: any service instance reads its rollouts.
QUEUE_OWNER = "evaluations-queue"


@dataclass(frozen=True)
class EvaluationPlan:
    """Inputs to publication. The first rollout identifies the scenario and evaluation.

    No live scenario or storage session escapes the admission lock in this value.
    The task order and digests in the accepted request also drive subsequent scheduling.
    """

    request: ArtifactEvaluationRequest
    first: EvaluationRollout
    state: Literal["queued", "running"]
    recipe_call: EvaluationRecipeCall | None
    served_artifact_id: str | None
    labels: Mapping[str, str] | None

    def create(self, evaluations: EvaluationStore) -> StoredEvaluation:
        """Create an evaluation without a start key, before or after queue publication."""
        return evaluations.create(
            evaluation_id=self.first.evaluation_id,
            owner=QUEUE_OWNER,
            request=self.request,
            created_at=time.time(),
            state=self.state,
            recipe_call=self.recipe_call,
            served_artifact_id=self.served_artifact_id,
            labels=self.labels,
        )

    def initial_work(self) -> list[NewWork]:
        """Construct only the admitted prefix, without retaining a second list of rollouts."""
        templates = self.request.sandbox == "e2b"
        width = 1 if templates else self.request.rollouts_per_task
        limit = evaluation_scheduling.TEMPLATE_TASKS_AHEAD if templates else self.request.max_concurrent_rollouts
        total = len(self.request.task_names) * width
        build = template_work if templates else rollout_work
        return [
            build(self.first if k == 0 else planned_rollout(self.first, self.request, k // width, k % width))
            for k in range(total if limit is None else min(total, limit))
        ]


class AcceptedEvaluations:
    """Publish an admitted plan in the order required for crash recovery and worker visibility."""

    def __init__(self, access: ScenarioAccess, queue: WorkQueue, results: EvaluationResults) -> None:
        self.access = access
        self.queue = queue
        self.results = results

    def replay(
        self, evaluations: EvaluationStore, start: tuple[str, str], recipe_call: EvaluationRecipeCall | None
    ) -> StoredEvaluation | None:
        """Resolve a concurrent start under the current lock, including interrupted publication."""
        if not isinstance(evaluations, KeyedEvaluationStore):
            raise NotImplementedError("the scenario store does not support evaluation start IDs")
        previous = evaluations.read_started(*start)
        if previous is None:
            return None
        stored, work = previous
        if stored.recipe_call != recipe_call:
            raise EvaluationStartConflictError(f"the start ID {start[0]!r} names an evaluation of another caller")
        if work is not None and stored.state in ("queued", "running"):
            return self.results.publish_start(evaluations, stored, work)
        return stored

    def store_before_first_work(self, plan: EvaluationPlan, start: tuple[str, str] | None) -> StoredEvaluation:
        """A dedicated server must see the evaluation before its preparation.

        A keyed evaluation reserves its fingerprint and first work in one transaction. A failed
        append leaves that work for startup or replay. Without a key the evaluation must fail.
        """
        first = plan.first
        scenario, evaluation_id = first.scenario, first.evaluation_id
        if first.dedicated:
            first_work = candidate_work(first)
        else:
            first_work = template_work(first) if plan.request.sandbox == "e2b" else rollout_work(first)
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            if start is None:
                stored = plan.create(evaluations)
                try:
                    self.queue.append(first_work)
                except Exception as exc:
                    evaluations.fail(
                        evaluation_id, error=f"could not queue evaluation: {exc}", finished_at=time.time()
                    )
                    raise
            else:
                if not isinstance(evaluations, KeyedEvaluationStore):
                    raise NotImplementedError("the scenario store does not support evaluation start IDs")
                try:
                    stored = evaluations.create(
                        evaluation_id=evaluation_id,
                        owner=QUEUE_OWNER,
                        request=plan.request,
                        created_at=time.time(),
                        state=plan.state,
                        recipe_call=plan.recipe_call,
                        served_artifact_id=plan.served_artifact_id,
                        labels=plan.labels,
                        start=EvaluationStart(*start, json.dumps(asdict(first_work), ensure_ascii=True)),
                    )
                except EvaluationStartConflictError:
                    replay = self.replay(evaluations, start, plan.recipe_call)
                    if replay is None:
                        raise
                    return replay
                self.queue.append(first_work)
                evaluations.complete_start(evaluation_id)
            if first.dedicated:
                self.results.settle_after(scenario, evaluation_id, self.queue.current_time())
        return stored

    def store_after_initial_work(self, plan: EvaluationPlan) -> StoredEvaluation:
        """Queue ordinary work before exposing its evaluation. Cancel all attempted IDs on failure."""
        scenario, evaluation_id = plan.first.scenario, plan.first.evaluation_id
        initial_work = plan.initial_work()
        added = [work.id for work in initial_work]
        try:
            self.queue.append_many(initial_work)
            with self.access.locked(scenario) as current:
                stored = plan.create(current.store.evaluations)
        except BaseException as exc:
            error = f"the evaluation was not stored: {type(exc).__name__}: {exc}"
            for start_index in range(0, len(added), 1000):
                self.queue.cancel_items(EVALUATIONS_QUEUE, added[start_index : start_index + 1000], error)
            raise
        # The workers can finish before the store write. The reader then had nothing to settle.
        self.results.settle(scenario, evaluation_id)
        return stored

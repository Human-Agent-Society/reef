"""How control stores an accepted evaluation and queues its first work (``AcceptedEvaluations``)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict
from typing import Literal

from reef.control.evaluation_progress import rollout_work, template_work
from reef.control.evaluations import scheduling as evaluation_scheduling
from reef.control.evaluations.results import EvaluationResults
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATIONS_QUEUE, EvaluationRollout, candidate_work
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStart,
    KeyedEvaluationStore,
    StoredEvaluation,
)

#: The owner that every evaluation of the work queue stores: any service instance reads its rollouts.
QUEUE_OWNER = "evaluations-queue"


class AcceptedEvaluations:
    """Stores each evaluation that the admission accepted, and queues its first work.

    Values: ``results`` settles each stored evaluation; ``access`` and ``queue`` are its scenario access and its
    work queue, so the evaluation and its work go where ``results`` reads them.

    Purpose: ``EvaluationAdmission.accept`` calls one of the two methods, after its checks and its plan. An
    evaluation with a start key, or with a dedicated server, is stored before its first work
    (``store_before_first_work``). Any other one is stored after its initial work is in the queue
    (``store_after_initial_work``).
    """

    def __init__(self, results: EvaluationResults) -> None:
        self.access = results.access
        self.queue = results.reads.queue
        self.results = results

    def store_before_first_work(
        self,
        scenario: str,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        first: EvaluationRollout,
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None,
        served_artifact_id: str | None,
        labels: Mapping[str, str] | None,
        start: tuple[str, str] | None,
        dedicated: bool,
    ) -> StoredEvaluation:
        """Store the evaluation ``evaluation_id`` of ``request``, then queue the work of its first rollout ``first``,
        and return the stored evaluation.

        This order keeps a dedicated server (``dedicated``) hidden from inference until the evaluation exists: the
        first work holds the plan until control can safely admit the first task. With a dedicated server, the
        first work is a candidate item (``candidate_work``), and ``EvaluationResults.settle_after`` ends the
        evaluation later. Else it is the first task's template item on e2b, or the first rollout.

        With ``start`` (a key of ``EvaluationStart``), the store reserves the start key and saves the first work in
        the same transaction, then marks the start complete after the queue holds it. ``NotImplementedError``
        tells that the scenario store has no ``KeyedEvaluationStore``. Without ``start``, a failed queue write fails
        the stored evaluation and raises again.
        """
        if dedicated:
            first_work = candidate_work(first)
        else:
            first_work = template_work(first) if request.sandbox == "e2b" else rollout_work(first)
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            if start is None:
                stored = evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                    served_artifact_id=served_artifact_id,
                    labels=labels,
                )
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
                stored = evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                    served_artifact_id=served_artifact_id,
                    labels=labels,
                    start=EvaluationStart(*start, json.dumps(asdict(first_work), ensure_ascii=True)),
                )
                self.queue.append(first_work)
                evaluations.complete_start(evaluation_id)
            if dedicated:
                self.results.settle_after(scenario, evaluation_id, self.queue.current_time())
        return stored

    def store_after_initial_work(
        self,
        scenario: str,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        rollouts: list[EvaluationRollout],
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None,
        served_artifact_id: str | None,
        labels: Mapping[str, str] | None,
    ) -> StoredEvaluation:
        """Queue the initial work of the planned ``rollouts`` of ``request``, then store the evaluation
        ``evaluation_id`` and return it.

        The rollouts go to the queue before the evaluation exists, so that no reader sees an evaluation whose
        rollouts are missing. On e2b, the initial work is the template items of the first
        ``TEMPLATE_TASKS_AHEAD`` tasks: ``EvaluationResults.settle`` adds each task's rollouts once its template
        item is final. Else it is the first ``max_concurrent_rollouts`` rollouts.

        An evaluation runs on all of its tasks or on none: when a step fails, the added items are cancelled, no
        evaluation is stored, and the error propagates.
        """
        initial_work = (
            [template_work(rollout) for rollout in rollouts[: evaluation_scheduling.TEMPLATE_TASKS_AHEAD]]
            if request.sandbox == "e2b"
            else [rollout_work(rollout) for rollout in rollouts[: request.max_concurrent_rollouts]]
        )
        added = [work.id for work in initial_work]
        try:
            self.queue.append_many(initial_work)
            with self.access.locked(scenario) as current:
                stored = current.store.evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                    served_artifact_id=served_artifact_id,
                    labels=labels,
                )
        except BaseException as exc:
            error = f"the evaluation was not stored: {type(exc).__name__}: {exc}"
            for start_index in range(0, len(added), 1000):
                self.queue.cancel_items(EVALUATIONS_QUEUE, added[start_index : start_index + 1000], error)
            raise
        # The workers can end every rollout before the evaluation exists; the results thread then found nothing to
        # end, so end it here.
        self.results.settle(scenario, evaluation_id)
        return stored

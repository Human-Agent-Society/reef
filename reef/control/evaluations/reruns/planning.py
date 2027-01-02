"""Turn an accepted retry or resume of an evaluation into the ``RerunPlan`` that control journals and applies."""

from __future__ import annotations

import time

from reef.control.evaluations.progress import evaluation_stop_reason
from reef.control.evaluations.reruns.reruns import RerunPlan, RerunRequest
from reef.control.evaluations.reruns.retries import RolloutAdmission, plan_rerun
from reef.control.evaluations.work import EvaluationWork
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import EVALUATIONS_QUEUE, item_position, rollout_of
from reef.storage.scenario.automatic import AUTOMATIC_START_PREFIX
from reef.storage.scenario.evaluations import (
    EvaluationStateConflictError,
    EvaluationStore,
    KeyedEvaluationStore,
    StoredEvaluation,
)


def plan_accepted_rerun(
    work: EvaluationWork,
    evaluations: EvaluationStore,
    scenario: str,
    stored: StoredEvaluation,
    request: ArtifactEvaluationRequest,
    rerun: RerunRequest,
    *,
    work_expired: bool,
    journals_automatic: bool,
) -> RerunPlan | None:
    """The plan of ``rerun`` for the evaluation ``stored``, whose request becomes ``request``; None when the rerun
    repeats attempts that already ran again. It writes nothing. The caller holds the scenario lock.

    ``work_expired`` says that the queue could have removed the evaluation's first work item, and
    ``journals_automatic`` that the storage keeps the automatic evaluations that an operator released."""
    evaluation_id = stored.evaluation_id
    lost_error = f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
    # Each rollout's payload repeats the harness: the reads of all the items leave the payloads out, as
    # ``cancel`` and ``settle`` do. Only a rollout that runs again gives its payload, read by its ID.
    items = work.rollouts(evaluation_id, scenario, payload=False)
    # An evaluation on e2b can end before it added a rollout: its template items are then all it has.
    templates = work.templates(evaluation_id, scenario, payload=False) if request.sandbox == "e2b" else {}
    ended = stored.state in ("finished", "failed")
    preparation = work.preparation(evaluation_id)
    start_store = evaluations if isinstance(evaluations, KeyedEvaluationStore) else None
    # A resume of an evaluation that a cancel stopped before its first work item publishes that work item.
    first_work_json = (
        start_store.pending_start(evaluation_id)
        if start_store is not None
        and rerun.operation == "resume"
        and not items
        and not templates
        and (not ended or evaluation_stop_reason(stored) == "cancelled")
        and not work_expired
        else None
    )
    selection = plan_rerun(
        stored,
        request,
        items,
        templates,
        operation=rerun.operation,
        timed_out=rerun.timed_out,
        expected_attempts=rerun.expected_attempts,
        pending_start=first_work_json is not None,
        has_preparation=preparation is not None,
    )
    if selection is None:
        return None
    # Validate retained sources before journaling their IDs. Never persist a second copy of the harness.
    again = selection.rollouts
    first = work.queue.read(EVALUATIONS_QUEUE, again[0].id) if again else None
    if again and first is None:
        raise EvaluationStateConflictError(lost_error)
    admission = RolloutAdmission(
        selection,
        items,
        templates,
        requires_templates=first is not None and rollout_of(first).requires_prepared_templates,
        limit=request.max_concurrent_rollouts,
        waits_for_server=preparation is not None and (ended or not preparation.final),
    )
    new_templates: list[str] = []
    template_attempts: dict[str, int] = {}
    for item in admission.template_sources:
        template = templates.get(item_position(item.id)[1])
        if template is not None:
            template_attempts[template.id] = template.attempt_count
        else:
            if (first is None or item.id != first.id) and work.queue.read(EVALUATIONS_QUEUE, item.id) is None:
                raise EvaluationStateConflictError(lost_error)
            new_templates.append(item.id)
    start_id = start_store.start_ids([evaluation_id]).get(evaluation_id, "") if start_store else ""
    return RerunPlan(
        created_at=time.time(),
        receipt=rerun.receipt,
        fingerprint=rerun.fingerprint,
        limit=request.max_concurrent_rollouts,
        marks=selection.marks,
        bypass_decided_stop=selection.bypass_decided_stop,
        pending_start=first_work_json is not None,
        release_automatic=start_id.startswith(AUTOMATIC_START_PREFIX) and journals_automatic,
        preparation=preparation.attempt_count if ended and preparation is not None else None,
        new_templates=tuple(new_templates),
        templates=template_attempts,
        waiting={item.id: item.attempt_count for item in admission.waiting},
        runnable={item.id: item.attempt_count for item in admission.runnable},
    )

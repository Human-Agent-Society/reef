"""Schedule rollout retries, task templates and new rollouts within an evaluation's concurrency limit."""

from __future__ import annotations

from collections.abc import Sequence

from reef.control.evaluation_progress import (
    archived_attempt_metadata,
    planned_rollout,
    rollout_cancelled,
    rollout_parked,
    rollout_work,
    template_work,
)
from reef.control.evaluations.retries import RolloutAdmission
from reef.core.work.evaluation import (
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    EvaluationRollout,
    item_position,
    preparation_id,
    rollout_of,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND_CONTRACT, SERVING_QUEUE
from reef.core.work.queue import DEFERRED_ATTEMPTS, NewWork, WorkItem
from reef.protocol.base import MessageError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import StoredEvaluation

#: How many tasks of an evaluation on e2b have template items before the evaluation adds their rollouts: from the task
#: of the next rollout to add. The templates of these tasks build while the evaluation's rollouts run.
TEMPLATE_TASKS_AHEAD = 32


def queue_waiting_rollouts(
    queue: WorkQueue,
    stored: StoredEvaluation,
    seed: WorkItem | None,
    items: Sequence[WorkItem],
    templates: dict[int, WorkItem],
    missing: Sequence[int],
    retry_waiting: Sequence[WorkItem],
    *,
    now: float,
) -> None:
    """Queue the rollouts of the evaluation ``stored`` that wait, while fewer than
    ``max_concurrent_rollouts`` of its rollouts are not final.

    ``seed`` is the first rollout or template item with its payload, or None when ``items`` and ``templates``
    hold their payloads. ``items`` are the rollout items, and ``templates`` the template items by task index.
    The missing positions are the rollouts eligible for their first run. A stopped or cancelled
    evaluation supplies none until it resumes. The retry list holds rollouts waiting to run again.

    Queue ready retries first. A retry waits for required templates and for its capacity wait to end.
    The caller schedules the next check when capacity becomes available. On e2b, prepare templates for
    the next tasks in the window. Queue new rollouts in order, on e2b only for tasks with final templates.

    Raise ``MessageError`` when the evaluation has no item and the serving work holds no rollout seed.
    """
    evaluation_id = stored.evaluation_id
    request = stored.request
    per_task = request.rollouts_per_task
    if not items and not templates:
        # The first task has no queue row yet. Recover it from the accepted plan, including
        # its pinned task digest and the exact harness that the client selected.
        work = queue.read(SERVING_QUEUE, preparation_id(evaluation_id))
        if work is None:
            raise MessageError("missing the initial work of the evaluation")
        plan = SERVE_ARTIFACT_KIND_CONTRACT.payload_of(work).rollout_seed
        if plan is None:
            raise MessageError("missing the evaluation rollout seed")
        first = EvaluationRollout.from_json(plan)
    else:
        first = rollout_of(seed or (items[0] if items else next(iter(templates.values()))))
    # A rollout that requires prepared templates also waits for its task's template item, which a retry
    # or a resume queued again. A task whose item the queue no longer holds lets its rollouts go: the
    # worker then fails them, with that reason.
    building: set[int] = (
        {index for index, template in templates.items() if not template.final}
        if first.requires_prepared_templates
        else set()
    )
    ready = [
        item
        for item in retry_waiting
        if item_position(item.id)[1] not in building and (not rollout_parked(item) or item.available_at <= now)
    ]
    # A retry or a resume can remove the limit while rollouts wait: then each one goes to the queue.
    limit = request.max_concurrent_rollouts
    free = len(missing) + len(ready) if limit is None else limit - sum(not item.final for item in items)
    retried = ready[: max(free, 0)]
    for item in retried:
        # One change takes the mark off and queues the rollout, so no reader sees it final and unmarked,
        # and a worker that parks it again at once keeps its new mark. A parked rollout keeps its deferral
        # count; a retry or a resume took that count off the rollouts that it chose.
        queue.retry(
            EVALUATIONS_QUEUE,
            item.id,
            keep_deferrals=rollout_parked(item),
            metadata={RETRY_WAIT_METADATA: False, **archived_attempt_metadata(item)},
        )
    # A ready rollout that the limit holds back leaves no place, so the next settle queues it first. A
    # rollout whose template builds again keeps no place, so the ready tasks' rollouts can start.
    free -= len(retried)
    # Only a resume starts the rollouts that a cancel or a stop held back.
    if not missing:
        return
    if request.sandbox == "e2b":
        # A template that builds slowly holds one of these places only: the window moves on as the
        # rollouts of the other tasks go to the queue.
        tasks = list(dict.fromkeys(position // per_task for position in missing))
        new_templates: list[NewWork] = []
        new_indices: list[int] = []
        for index in tasks[:TEMPLATE_TASKS_AHEAD]:
            template = templates.get(index)
            if template is None:
                task = planned_rollout(first, request, index, 0)
                new_templates.append(template_work(task))
                new_indices.append(index)
            elif rollout_cancelled(template):
                templates[index] = queue.retry(EVALUATIONS_QUEUE, template.id) or template
        if new_templates:
            appended = (
                (queue.append(new_templates[0]),) if len(new_templates) == 1 else queue.append_many(new_templates)
            )
            templates.update(zip(new_indices, appended, strict=True))
    batch: list[NewWork] = []
    for position in missing:
        if len(batch) >= free:
            break
        index, repeat = divmod(position, per_task)
        if request.sandbox == "e2b" and not (index in templates and templates[index].final):
            continue
        batch.append(rollout_work(planned_rollout(first, request, index, repeat)))
    if len(batch) == 1:
        queue.append(batch[0])
    elif batch:
        queue.append_many(batch)


def apply_admission(
    queue: WorkQueue, admission: RolloutAdmission, template_work_items: Sequence[NewWork | WorkItem]
) -> None:
    """Publish prepared templates, mark blocked retries and then start ready retries under the scenario lock."""
    new_templates = [work for work in template_work_items if isinstance(work, NewWork)]
    if len(new_templates) == 1:
        queue.append(new_templates[0])
    elif new_templates:
        queue.append_many(new_templates)
    for work in template_work_items:
        if not isinstance(work, NewWork):
            queue.retry(EVALUATIONS_QUEUE, work.id)
    for item in admission.waiting:
        # A chosen rollout starts its capacity wait from zero, even after a previous deferral.
        if item.deferred_attempt_count:
            queue.write_metadata(EVALUATIONS_QUEUE, item.id, DEFERRED_ATTEMPTS, 0)
        queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, True)
    for item in admission.runnable:
        queue.retry(EVALUATIONS_QUEUE, item.id, metadata=archived_attempt_metadata(item) or None)

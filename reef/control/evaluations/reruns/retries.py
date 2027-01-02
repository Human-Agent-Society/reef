"""Choose evaluation retries, stop markers and rollout slots without reading or changing a queue."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from reef.control.evaluations.progress import (
    check_rollout_order,
    evaluation_stop_reason,
    item_stop_reason,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_outcome,
    rollout_timed_out,
)
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    STOP_RUN_BYPASS_METADATA,
    item_position,
    rollout_item_id,
)
from reef.core.work.queue import WorkItem
from reef.storage.scenario.evaluations import EvaluationStateConflictError, StoredEvaluation


class RetrySelectionConflictError(EvaluationStateConflictError, ValueError):
    """A retry selection that the queue no longer matches.

    Values: an error belongs to the type if and only if ``ArtifactEvaluations.run_again`` raised it for an
    ``expected_attempts`` mapping in which each ID is a rollout ID of the evaluation (``rollout_item_id`` with a
    task index and a repeat in the evaluation's range), that passes the other retry input checks, and in which
    at least one ID with a count of 1 or more names a rollout that the queue no longer holds, while it holds a later
    rollout of the same run (the rollout's task on e2b, else the evaluation). Settle adds the rollouts of a run in
    order, so that rollout was added and then lost: retention deleted it after the caller read it. A rollout with no
    later held rollout in its run was never added, and a retry refuses its selection with a plain ``ValueError``.
    The error adds no field to its base classes.
    A retry raises it before any change, so the evaluation and its queue items stay as they were. A caller
    reads it as a conflict with the current state: it reads the rollouts again and makes a new selection. It is also
    a ``ValueError``, so that a caller that catches the errors of a bad selection still catches it. A selected count
    below the stored count, or equal to the count of an unended attempt, is a replay, not a conflict: a retry
    accepts it and leaves that rollout unchanged.

    Its code is ``retry_selection_conflict``.
    """

    code = "retry_selection_conflict"


@dataclass(frozen=True)
class RerunSelection:
    """Changes that plan_rerun selects for ArtifactEvaluations.run_again.

    Rollouts are distinct ended items of one evaluation in task and repeat order. An empty
    selection can resume unstarted work. Each ordered metadata write names one item and key
    once. A bypass write is valid only when the pending first item should also bypass the stop.
    """

    rollouts: tuple[WorkItem, ...]
    marks: tuple[tuple[str, str, str | int | float | bool], ...]
    bypass_decided_stop: bool

    def __post_init__(self) -> None:
        check_rollout_order(self.rollouts)
        if any(not rollout_ended(item) for item in self.rollouts):
            raise ValueError("only ended rollouts can run again")
        seen = set()
        for item_id, key, value in self.marks:
            if not item_id or (item_id, key) in seen:
                raise ValueError("each metadata write needs a distinct item and key")
            seen.add((item_id, key))
            if key == DECIDED_STOP_BYPASS_METADATA:
                valid = self.bypass_decided_stop and value is True
            elif key == RETRY_STOP_METADATA:
                valid = value is False or (type(value) is int and value > 0)
            elif key == RETRY_STOP_REASON_METADATA:
                valid = value is False or value in ("decided_stop", "cancelled")
            elif key == STOP_RUN_BYPASS_METADATA:
                valid = type(value) is float and math.isfinite(value)
            else:
                valid = False
            if not valid:
                raise ValueError("invalid retry stop metadata")


def plan_rerun(
    stored: StoredEvaluation,
    request: ArtifactEvaluationRequest,
    items: Sequence[WorkItem],
    templates: Mapping[int, WorkItem],
    *,
    operation: Literal["retry", "resume"],
    timed_out: bool,
    expected_attempts: Mapping[str, int] | None,
    pending_start: bool,
    has_preparation: bool,
) -> RerunSelection | None:
    """Select cancelled or failed rollouts from ordered queue rows. None means a replay of selected attempts.

    A resume includes cancelled work and admits unstarted positions at settlement. A retry keeps
    completed scores except selected timeouts. Reject missing retained work before proposing any changes.
    """
    evaluation_id = stored.evaluation_id
    ended = stored.state in ("finished", "failed")
    total = len(request.task_names) * request.rollouts_per_task
    lost_error = f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
    if ended and (
        (not items and not templates and not pending_start and not has_preparation)
        or not queue_keeps_rollouts(evaluation_id, request, items, templates)
        or (stored.state == "finished" and len(items) < total)
    ):
        raise EvaluationStateConflictError(lost_error)

    # Choose the rollouts that run again.
    if operation == "resume":
        again = [item for item in items if rollout_cancelled(item)]
        # The rollouts that never started have no item yet: the settle below adds them.
        if not again and not (ended and len(items) < total) and not pending_start:
            raise EvaluationStateConflictError(
                f"evaluation {evaluation_id!r} has no rollout that a cancel or a stop ended, "
                "and no rollout that never started"
            )
    else:
        again = [
            item
            for item in items
            if rollout_ended(item)
            and not rollout_cancelled(item)
            and (rollout_failed(item) or (timed_out and rollout_timed_out(item)))
        ]
        if expected_attempts is not None:
            again = selected_retry_rollouts(evaluation_id, request, items, again, expected_attempts)
            if not again:
                # Each selected attempt is a replay: nothing changes.
                return None
        if not again:
            raise EvaluationStateConflictError(
                f"evaluation {evaluation_id!r} has no failed rollout"
                + (" and no timed-out rollout" if timed_out else "")
            )

    marks: list[tuple[str, str, str | int | float | bool]] = []
    # A provider refusal that this request leaves in place is accepted: without this mark, the next settle would stop
    # the evaluation for it again. A new refusal still stops it. The marks are on the same items as a decided stop's.
    chosen = {item.id for item in again}
    accepted = [
        float(item.ended_at)
        for item in items
        if item.id not in chosen
        and item.ended_at is not None
        and rollout_ended(item)
        and rollout_outcome(item).action == "stop_run"
    ]
    if accepted:
        marked = dict.fromkeys(item.id for item in (items[0], *again))
        marks.extend((item_id, STOP_RUN_BYPASS_METADATA, max(accepted)) for item_id in marked)
    stop_reason = evaluation_stop_reason(stored)
    bypass = False
    if operation == "resume":
        marks.extend(
            (item.id, key, False)
            for item in items
            for key in (RETRY_STOP_METADATA, RETRY_STOP_REASON_METADATA)
            if item.metadata.get(key)
        )
        bypass = (
            request.stop_when_decided
            or stop_reason == "decided_stop"
            or any(item_stop_reason(item) == "decided_stop" for item in items)
            or any(item.metadata.get(RETRY_STOP_REASON_METADATA) == "decided_stop" for item in items)
        )
        if bypass:
            targets = (*items[:1], *again) if items else tuple(templates.values())
            target_ids = dict.fromkeys(item.id for item in targets)
            marks.extend((item_id, DECIDED_STOP_BYPASS_METADATA, True) for item_id in target_ids)
    elif (
        stop_reason in ("failure_stop", "decided_stop", "cancelled")
        and len(items) < total
        and not any(rollout_cancelled(item) for item in items)
    ):
        # The prefix reader checks the first item. Keep the stop on each retry in case retention removes it.
        for item_id in dict.fromkeys(item.id for item in (items[0], *again)):
            marks.append((item_id, RETRY_STOP_METADATA, total - len(items)))
            if stop_reason in ("decided_stop", "cancelled"):
                marks.append((item_id, RETRY_STOP_REASON_METADATA, stop_reason))
    return RerunSelection(tuple(again), tuple(marks), bypass)


class RolloutAdmission:
    """Partition a RerunSelection for the durable rerun plan.

    Each selected rollout occurs once, in waiting or runnable. The first selected rollout
    of each task missing a finished required template is its template source. Those tasks
    wait first, followed by ready items beyond the available slots. The remaining ready
    items run. Each group keeps task and repeat order. A server wait leaves no slots.
    """

    def __init__(
        self,
        selection: RerunSelection,
        items: Sequence[WorkItem],
        templates: Mapping[int, WorkItem],
        *,
        requires_templates: bool,
        limit: int | None,
        waits_for_server: bool,
    ) -> None:
        """Reserve up to limit minus the active item count, or all ready items without a limit."""
        sources: dict[int, WorkItem] = {}
        blocked: list[WorkItem] = []
        ready: list[WorkItem] = []
        for item in selection.rollouts:
            index = item_position(item.id)[1]
            template = templates.get(index)
            if requires_templates and (template is None or template.state != "finished"):
                sources.setdefault(index, item)
                blocked.append(item)
            else:
                ready.append(item)
        free = len(ready) if limit is None else max(limit - sum(not item.final for item in items), 0)
        if waits_for_server:
            free = 0
        self.template_sources = tuple(sources.values())
        self.waiting = (*blocked, *ready[free:])
        self.runnable = tuple(ready[:free])


def queue_keeps_rollouts(
    evaluation_id: str,
    request: ArtifactEvaluationRequest,
    items: Sequence[WorkItem],
    templates: Mapping[int, WorkItem],
) -> bool:
    """Return whether the queue still holds every rollout and template item that the settles of the evaluation
    ``evaluation_id`` added. ``items`` are its rollout items in task and repeat order, and ``templates`` its template
    items by task index.

    Off e2b, the queue holds a prefix of the rollouts in task and repeat order (``settle``). On e2b it holds template
    items for a range of tasks with no gap, and rollouts only of those tasks and of the tasks before the range. Each
    task before the range has all its rollouts. The range starts at the first task, or at a later one: an evaluation
    that started before Reef had template items ran its first tasks without them, and the retention deletes a task's
    template item before its rollouts. Any other layout means that the retention deleted some rollouts.
    """
    per_task = request.rollouts_per_task
    first_template_task = min(templates, default=len(request.task_names))
    before = [item.id for item in items if item_position(item.id)[1] < first_template_task]
    if before != [rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(len(before))]:
        return False
    if not templates:
        return True
    tasks = {item_position(item.id)[1] for item in items}
    return (
        len(before) == first_template_task * per_task
        and sorted(templates) == list(range(first_template_task, first_template_task + len(templates)))
        and tasks <= set(range(first_template_task)) | set(templates)
    )


def selected_retry_rollouts(
    evaluation_id: str,
    request: ArtifactEvaluationRequest,
    items: Sequence[WorkItem],
    failed: Sequence[WorkItem],
    expected_attempts: Mapping[str, int],
) -> list[WorkItem]:
    """Return the rollouts of ``failed`` whose attempt count ``expected_attempts`` selects for a retry.

    ``items`` are all the rollout items of the evaluation ``evaluation_id``, and ``failed`` the ones that a retry
    without a selection runs again. A selected count below the stored count, or equal to the count of an attempt
    that did not end, is a replay: the rollout is not in the result.

    Raise ``ValueError`` for an ID that is not a rollout of the evaluation, a count above the stored count, a count
    of 0 for a rollout that the queue does not hold, a rollout that was never added to the queue, or an ended
    attempt that did not fail. Then raise ``RetrySelectionConflictError`` for a selected rollout that the queue
    added and lost.
    """
    per_task = request.rollouts_per_task
    total = len(request.task_names) * per_task
    by_id = {item.id: item for item in items}
    failed_ids = {item.id for item in failed}
    rollout_ids = {rollout_item_id(evaluation_id, *divmod(position, per_task)) for position in range(total)}
    # Settle adds the rollouts of a run (a task on e2b, else the evaluation) in order. A selected rollout that the
    # queue does not hold below the highest held one of its run was added and lost; one above it was never added.
    e2b = request.sandbox == "e2b"
    run_positions: dict[str, tuple[int, int]] = {}
    for item_id in by_id.keys() | (expected_attempts.keys() & rollout_ids):
        index, repeat = item_position(item_id)[1:]
        run_positions[item_id] = (index, repeat) if e2b else (0, index * per_task + repeat)
    highest: dict[int, int] = {}
    for item_id in by_id:
        run, position = run_positions[item_id]
        highest[run] = max(highest.get(run, -1), position)
    lost = {
        key
        for key in expected_attempts.keys() & rollout_ids - by_id.keys()
        if run_positions[key][1] < highest.get(run_positions[key][0], -1)
    }
    refused = "the expected attempts must belong to failed rollouts of this evaluation"
    for rollout_id, count in expected_attempts.items():
        if rollout_id not in rollout_ids:
            raise ValueError(refused)
        item = by_id.get(rollout_id)
        if item is None:
            # A count of 0 names no attempt; a rollout that was never added has no attempt to run again.
            if count == 0 or rollout_id not in lost:
                raise ValueError(refused)
            continue
        if item.attempt_count < count:
            raise ValueError(refused)
        if item.attempt_count == count and rollout_ended(item) and rollout_id not in failed_ids:
            raise ValueError(refused)
    # A lost rollout is checked after the input errors.
    if deleted := sorted(lost):
        raise RetrySelectionConflictError(
            f"evaluation {evaluation_id!r}: Reef no longer keeps the selected rollouts {deleted}"
        )
    return [item for item in failed if expected_attempts.get(item.id) == item.attempt_count]

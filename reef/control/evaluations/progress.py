"""Pure rollout state, stop reason, progress and work-item helpers for artifact evaluations.

``reef.control.evaluations.settlement.results`` holds ``EvaluationResults``, which advances and ends evaluations using
these functions. The other modules of the package import them directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.evaluation.scores import (
    OTHER_FAILURE_CAUSE,
    ROLLOUT_FAILURE_CAUSES,
    TRIAL_EXCEPTION_CAUSES,
    RolloutOutcome,
)
from reef.core.work.evaluation import (
    ATTEMPTS_METADATA,
    CAPACITY_WAIT_ERROR,
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_STOP_METADATA,
    RETRY_WAIT_METADATA,
    STOP_REASON_METADATA,
    TASK_TEMPLATE_KIND,
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
    RolloutAttempt,
    RolloutResult,
    compact_attempt_error,
    item_position,
    recorded_attempt_metadata,
    rollout_attempts,
    template_item_id,
)
from reef.core.work.queue import HELD_STATES, NewWork, WorkItem, WorkOutcome
from reef.protocol.base import JsonValue, MessageError
from reef.protocol.evaluation.scores import mean_benchmark_score, mean_score
from reef.storage.coordination.work_queue import LEASE_EXPIRED_ERROR
from reef.storage.scenario.evaluations import EVALUATION_STOP_REASONS, EvaluationStopReason, StoredEvaluation

#: The error of an evaluation whose rollouts are no longer in the queue, so they never end.
STOPPED_ERROR = "the service that held this evaluation stopped before it ended"
#: The error of an evaluation that a client cancelled.
CANCELLED_ERROR = "cancelled by request"
#: The error of each rollout that was not final when its evaluation stopped for failed rollouts.
FAILURES_ERROR = "stopped: too many rollouts failed"
#: The error of each rollout that was not final when its activation outcome was already decided.
DECIDED_ERROR = "stopped: activation outcome decided"
#: The error of an evaluation, and of each of its rollouts that was not final, when the queue lost a rollout that the
#: evaluation added: a settle must not add it again and run it a second time.
ROLLOUTS_LOST_ERROR = "Reef no longer keeps its rollouts"
#: The start of the error of an evaluation that the failure check stopped.
FAILURE_STOP_PREFIX = "too many rollouts failed:"
#: The start of the error of an evaluation that stopped because a rollout failed for a reason that each rollout would
#: meet, such as a provider key with no credit (the action ``stop_run`` of ``CAUSE_ACTIONS``).
STOP_RUN_PREFIX = "rollouts failed for a cause that stops the evaluation:"
#: The start of the error of an evaluation stopped because its activation outcome was mathematically decided.
DECIDED_STOP_PREFIX = "activation outcome decided:"
#: The ``trial_exception`` of a rollout whose agent ran out of the task's time (``RolloutResult``).
AGENT_TIMEOUT_EXCEPTION = "AgentTimeoutError"
#: The stop reason of each item error that an older Reef wrote without ``STOP_REASON_METADATA``.
ITEM_ERROR_STOP_REASONS: dict[str, EvaluationStopReason] = {
    CANCELLED_ERROR: "cancelled",
    FAILURES_ERROR: "failure_stop",
    DECIDED_ERROR: "decided_stop",
    ROLLOUTS_LOST_ERROR: "rollouts_lost",
}
#: The parts that ``rollout_part`` counts the rollouts of an evaluation in.
RolloutPart = Literal["queued", "held", "scored", "unscored", "marked"]
#: The metadata that makes a settle read the rollouts one by one (``rollout_part``).
SETTLEMENT_MARKS = (RETRY_WAIT_METADATA, RETRY_STOP_METADATA, DECIDED_STOP_BYPASS_METADATA)
#: The last seconds whose ended rollouts give the rate of an evaluation's time left.
ETA_WINDOW_SECONDS = 1200.0


def rollout_result(item: WorkItem | WorkOutcome) -> RolloutResult:
    """The result of ``item``, a finished rollout. Raise ``MessageError`` for an item without a valid result."""
    result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item)
    if result is None:
        raise MessageError(f"rollout {item.id} has no result")
    return result


def rollout_failed(item: WorkItem | WorkOutcome) -> bool:
    """Whether ``item``, a final rollout, failed: its work item failed, or it finished with no score."""
    if item.state != "finished":
        return True
    return rollout_result(item).score.is_failed


def result_failure_cause(result: RolloutResult) -> str | None:
    """Why the finished rollout of ``result`` has no score, as ``rollout_failure_cause`` says, or None for a scored
    one."""
    if not result.score.is_failed:
        return None
    return TRIAL_EXCEPTION_CAUSES.get(result.trial_exception or "", OTHER_FAILURE_CAUSE)


def rollout_failure_cause(item: WorkItem) -> str | None:
    """Why ``item``, a final rollout, has no score: a name of ``ROLLOUT_FAILURE_CAUSES``, or None for a scored one.

    A rollout that finished with a failed score has the cause of the error that ended its trial
    (``TRIAL_EXCEPTION_CAUSES``). A rollout whose item failed has the cause that the change that failed its last
    attempt recorded (``FAILURE_CAUSE_METADATA``). A rollout whose last attempt has no record and whose lease expired
    (``LEASE_EXPIRED_ERROR``) has ``worker_lost``: its worker stopped holding it. The queue writes no cause, so this
    reader is the one place that reads it from the error text. Each other one has ``OTHER_FAILURE_CAUSE``: a result
    of an older Reef, a last attempt that failed with no record, a name outside the list, and a rollout that Control
    ended because the queue lost a rollout of its evaluation (``ROLLOUTS_LOST_ERROR``). That end does not change the
    attempt, so a record of an attempt that its worker failed and the queue let run again still names it. A caller
    does not ask for a rollout that a cancel or a stop ended (``rollout_cancelled``): its work did not fail.
    """
    if item.state == "finished":
        return result_failure_cause(rollout_result(item))
    if item_stop_reason(item) == "rollouts_lost":
        return OTHER_FAILURE_CAUSE
    record = item.metadata.get(FAILURE_CAUSE_METADATA)
    if not isinstance(record, dict) or record.get("attempt") != item.attempt_count:
        return "worker_lost" if item.error == LEASE_EXPIRED_ERROR else OTHER_FAILURE_CAUSE
    cause = record.get("cause")
    return cause if cause in ROLLOUT_FAILURE_CAUSES else OTHER_FAILURE_CAUSE


def rollout_outcome(item: WorkItem) -> RolloutOutcome:
    """How ``item``, a final rollout that does not wait for a retry (``rollout_ended``), ended: ``cancelled`` when a
    cancel or a stop ended it (``rollout_cancelled``), ``scored`` when it has a score, and else ``unscored``, with
    its cause (``rollout_failure_cause``)."""
    if rollout_cancelled(item):
        return RolloutOutcome("cancelled")
    cause = rollout_failure_cause(item)
    if cause is None:
        return RolloutOutcome("scored")
    return RolloutOutcome("unscored", cause)


def rollout_timed_out(item: WorkItem) -> bool:
    """Whether ``item``, a final rollout, finished with a score after its agent ran out of the task's time."""
    return item.state == "finished" and rollout_result(item).trial_exception == AGENT_TIMEOUT_EXCEPTION


def evaluation_stop_reason(stored: StoredEvaluation) -> str | None:
    """Why Reef stopped ``stored``: a name of ``EVALUATION_STOP_REASONS``, or None for an evaluation that has not
    failed or that failed for another reason.

    The stored reason decides. An evaluation that an older Reef failed has none, so its reason comes from its error
    text. This is the one place that reads a reason from a text.
    """
    if stored.state != "failed" or stored.stop_reason is not None:
        return stored.stop_reason
    error = stored.error or ""
    if error == CANCELLED_ERROR:
        return "cancelled"
    if error.startswith(FAILURE_STOP_PREFIX):
        return "failure_stop"
    if error.startswith(DECIDED_STOP_PREFIX):
        return "decided_stop"
    if error == STOPPED_ERROR:
        return "service_stopped"
    if error == ROLLOUTS_LOST_ERROR:
        return "rollouts_lost"
    return None


def stop_metadata(reason: EvaluationStopReason, error: str) -> dict[str, JsonValue]:
    """The ``STOP_REASON_METADATA`` update of the change that gives an item ``error`` for the stop ``reason``."""
    return {STOP_REASON_METADATA: {"reason": reason, "error": error}}


def item_stop_reason(item: WorkItem | WorkOutcome) -> EvaluationStopReason | None:
    """Why control ended the failed ``item``: a name of ``EVALUATION_STOP_REASONS``, or None for an item that did not
    fail or that failed on its own.

    The record of the change that set the item's error decides (``STOP_REASON_METADATA``). An item that an older Reef
    ended has none, so its reason comes from its error text. This is the one place that reads an item's reason from a
    text."""
    if item.state != "failed" or item.error is None:
        return None
    record = item.metadata.get(STOP_REASON_METADATA)
    if isinstance(record, Mapping) and record.get("error") == item.error:
        # A reason of a newer Reef reads as none, and the item as one that failed.
        return next((reason for reason in EVALUATION_STOP_REASONS if reason == record.get("reason")), None)
    return ITEM_ERROR_STOP_REASONS.get(item.error)


def rollout_cancelled(item: WorkItem | WorkOutcome) -> bool:
    """Whether a cancel or a stop of its evaluation ended ``item``, and not the rollout's own work. A rollout that the
    cancel or the stop found parked for want of capacity gets its error too (``clear_wait_marks``)."""
    return rollout_ended(item) and item_stop_reason(item) in ("cancelled", "failure_stop", "decided_stop")


def check_rollout_order(items: Sequence[WorkItem]) -> None:
    """Require distinct rollouts of one evaluation in increasing task and repeat order."""
    previous = None
    for item in items:
        position = item_position(item.id)
        if item.kind != EVALUATION_ROLLOUT_KIND or (
            previous is not None and (position[0] != previous[0] or position <= previous)
        ):
            raise ValueError("expected distinct rollouts of one evaluation in task and repeat order")
        previous = position


def rollout_waits(item: WorkItem | WorkOutcome) -> bool:
    """Whether ``item`` is a final rollout that runs again once fewer than ``max_concurrent_rollouts`` rollouts of its
    evaluation are not final, and not before its ``available_at`` (``RETRY_WAIT_METADATA``): a retry or a resume chose
    it, or its worker parked it for want of capacity. Its evaluation runs, and the rollout counts as not ended."""
    return item.final and item.metadata.get(RETRY_WAIT_METADATA) is True


def rollout_parked(item: WorkItem) -> bool:
    """Whether ``item`` waits (``rollout_waits``) because its worker parked it for want of capacity
    (``EvaluationRolloutWorker.defer``): its error is ``CAPACITY_WAIT_ERROR`` and its deferral count is above 0. It
    waits also until its ``available_at``, and keeps its deferral count when it is queued again. A rollout that a
    retry or a resume chose after a cancel ended it parked has a deferral count of 0 again, so it is not parked."""
    return rollout_waits(item) and item.error == CAPACITY_WAIT_ERROR and item.deferred_attempt_count > 0


def settled_state(item: WorkItem) -> tuple[str, int, bool]:
    """The parts of the rollout item ``item`` that ``settle`` reads: its state, its attempt count and whether it waits
    for a retry (``rollout_waits``). A result or an error comes with a new state."""
    return item.state, item.attempt_count, rollout_waits(item)


def rollout_part(item: WorkItem) -> RolloutPart:
    """What ``item`` counts as while a settle only has to count. Any item whose record or error a settle must read,
    such as one that a stop ended, is ``marked``."""
    if item.kind != EVALUATION_ROLLOUT_KIND or any(item.metadata.get(mark) for mark in SETTLEMENT_MARKS):
        return "marked"
    if not item.final:
        return "held" if item.state in HELD_STATES else "queued"
    if item.state == "finished":
        return "unscored" if rollout_failed(item) else "scored"
    outcome = rollout_outcome(item)
    return "unscored" if outcome.state == "unscored" and outcome.action != "stop_run" else "marked"


def rollout_ended(item: WorkItem | WorkOutcome) -> bool:
    """Whether ``item`` is a final rollout that does not wait for a retry (``rollout_waits``)."""
    return item.final and not rollout_waits(item)


def current_rollout_attempt(item: WorkItem) -> RolloutAttempt | None:
    """The ended outcome of ``item.attempt_count`` derived from ``item``'s current state, or None when ``item`` has
    not started or is still held by a worker."""
    if item.attempt_count < 1 or item.state in ("assigned", "running"):
        return None
    started_at = item.attempt_started_at
    if item.state == "finished":
        result = rollout_result(item)
        if result.score.is_failed:
            return RolloutAttempt(
                "failed",
                error=compact_attempt_error(result.error),
                cause=result_failure_cause(result),
                score=result.score,
                trial_exception=compact_attempt_error(result.trial_exception),
                started_at=started_at,
                ended_at=item.ended_at,
            )
        return RolloutAttempt(
            "finished",
            score=result.score,
            trial_exception=compact_attempt_error(result.trial_exception),
            started_at=started_at,
            ended_at=item.ended_at,
        )
    if item_stop_reason(item) in ("cancelled", "failure_stop", "decided_stop"):
        return RolloutAttempt(
            "cancelled", error=compact_attempt_error(item.error), started_at=started_at, ended_at=item.ended_at
        )
    if rollout_parked(item):
        return RolloutAttempt(
            "deferred", error=compact_attempt_error(item.error), started_at=started_at, ended_at=item.ended_at
        )
    if item.error == LEASE_EXPIRED_ERROR:
        return RolloutAttempt(
            "lease_expired", error=LEASE_EXPIRED_ERROR, started_at=started_at, ended_at=item.ended_at
        )
    if item.state == "failed":
        return RolloutAttempt(
            "failed",
            error=compact_attempt_error(item.error),
            cause=rollout_failure_cause(item),
            started_at=started_at,
            ended_at=item.ended_at,
        )
    if item.error == "the worker stopped":
        return RolloutAttempt("stopped", error=item.error, started_at=started_at)
    if item.deferred_attempt_count > 0 and item.error is not None and item.error.startswith("waiting for "):
        return RolloutAttempt("deferred", error=compact_attempt_error(item.error), started_at=started_at)
    if item.error is not None:
        return RolloutAttempt("failed", error=compact_attempt_error(item.error), started_at=started_at)
    return None


def archived_attempt_metadata(item: WorkItem) -> dict[str, JsonValue]:
    """The ``ATTEMPTS_METADATA`` update that preserves ``item``'s current ended attempt before a retry clears its
    result and end time, or ``{}`` when that attempt is already recorded or has no ended outcome."""
    if item.attempt_count < 1 or item.attempt_count in rollout_attempts(item):
        return {}
    current = current_rollout_attempt(item)
    if current is None:
        return {}
    return {ATTEMPTS_METADATA: recorded_attempt_metadata(item, item.attempt_count, current)}


@dataclass(frozen=True)
class RolloutCounts:
    """Time-independent counts and the finish times that can contribute to a live ETA."""

    counts: dict[str, JsonValue]
    benchmarks: list[JsonValue]
    finish_times: tuple[float, ...]
    task_names: tuple[str, ...]
    width: int
    collection: EvaluationCollection | None

    def matches(self, request: ArtifactEvaluationRequest) -> bool:
        return (
            self.width == request.rollouts_per_task
            and self.task_names == request.task_names
            and self.collection == request.collection
        )

    def view(self, stored: StoredEvaluation, now: float) -> dict[str, JsonValue]:
        """An unchanged queue still has a moving ETA window."""
        window = min(ETA_WINDOW_SECONDS, now - stored.created_at)
        eta = None
        if stored.state in ("queued", "running") and window > 0:
            since = now - window
            recent = sum(end >= since for end in self.finish_times)
            if recent:
                remaining = cast(int, self.counts["total"]) - cast(int, self.counts["ended"])
                eta = remaining * window / recent
        return {**self.counts, "eta_seconds": eta, "benchmarks": self.benchmarks}


def evaluation_progress(stored: StoredEvaluation, items: Sequence[WorkItem], now: float) -> dict[str, JsonValue]:
    """The progress of ``stored`` from ``items``, its rollouts in the queue (RFC #1287): ``{total, ended, scored,
    failed, failed_by_cause, scored_share, ended_scored_share, cancelled, running, trial_end_known, timed_out,
    truncated, mean_score, eta_seconds, benchmarks}``.

    ``failed_by_cause`` counts the failed rollouts by their cause (``rollout_failure_cause``, RFC #1632): its counts
    add up to ``failed``. ``scored_share`` is ``scored / total``, the part of the evaluation that ``mean_score``
    covers, or None when ``total`` is 0. ``ended_scored_share`` is ``scored / ended``, the health of the work that ended,
    or None when ``ended`` is 0.

    ``trial_end_known`` counts the scored rollouts whose result says how the trial ended: all but those that an older
    Reef stored (``RolloutResult.truncated_calls`` is None). ``timed_out`` and ``truncated`` count among those, so they
    say how much of ``mean_score`` a limit cut short: ``timed_out`` the ones whose agent ran out of the task's time
    (``AgentTimeoutError``), and ``truncated`` the ones with one or more agent replies that a token limit cut short
    (``RolloutResult.truncated_calls`` above 0). So ``timed_out <= trial_end_known <= scored``.

    ``ended`` counts the final rollouts that no cancel or stop ended. ``mean_score`` follows the request's weighting
    and includes only scores from those rollouts. ``eta_seconds`` divides the rollouts left by the rate in the last
    ``ETA_WINDOW_SECONDS``; it is None when none ended in that time, or when the evaluation ended.
    ``benchmarks`` has one entry for each benchmark of the request's collection, in its order: ``benchmark`` and
    the same counts and ``mean_score`` for the rollouts of the benchmark's tasks. A task in two benchmarks counts
    in both. It is empty without a collection.
    """
    return count_rollouts(stored, items).view(stored, now)


def count_rollouts(stored: StoredEvaluation, items: Sequence[WorkItem]) -> RolloutCounts:
    """Decode results once per queue snapshot, including overlapping benchmark membership."""
    request = stored.request
    # Each item is judged once, and its result is read once: a benchmark counts the rollouts of its tasks again.
    ended_ids: set[str] = set()
    cancelled_ids: set[str] = set()
    result_by_id: dict[str, RolloutResult] = {}
    cause_by_id: dict[str, str | None] = {}
    for item in items:
        if not rollout_ended(item):
            continue
        if rollout_cancelled(item):
            cancelled_ids.add(item.id)
            continue
        ended_ids.add(item.id)
        if item.state == "finished":
            result_by_id[item.id] = rollout_result(item)
            cause_by_id[item.id] = result_failure_cause(result_by_id[item.id])
        else:
            cause_by_id[item.id] = rollout_failure_cause(item)

    def _counts(rollouts: Sequence[WorkItem], task_count: int) -> dict[str, JsonValue]:
        ended = [item for item in rollouts if item.id in ended_ids]
        results = [result_by_id[item.id] for item in ended if item.id in result_by_id]
        scores = [result.score for result in results]
        # The scored rollouts whose trial end is known: a result that an older Reef stored has no trial end.
        known = [result for result in results if not result.score.is_failed and result.truncated_calls is not None]
        numbers = [score.value for score in scores if score.value is not None]
        scored = len(numbers)
        full = sum(score >= 1 for score in numbers)
        part = sum(0 < score < 1 for score in numbers)
        cancelled = sum(item.id in cancelled_ids for item in rollouts)
        total = task_count * request.rollouts_per_task
        causes = [cause for cause in (cause_by_id[item.id] for item in ended) if cause is not None]
        return {
            "score_levels": {
                "full": full,
                "part": part,
                "zero": scored - full - part,
                "failed": len(ended) - scored,
                "pending": total - len(ended) - cancelled,
            },
            "total": total,
            "ended": len(ended),
            "scored": scored,
            "failed": len(ended) - scored,
            "failed_by_cause": {cause: causes.count(cause) for cause in sorted(set(causes))},
            "scored_share": scored / total if total else None,
            "ended_scored_share": scored / len(ended) if ended else None,
            "cancelled": cancelled,
            "running": sum(item.state in ("assigned", "running") for item in rollouts),
            "trial_end_known": len(known),
            "timed_out": sum(result.trial_exception == AGENT_TIMEOUT_EXCEPTION for result in known),
            "truncated": sum(result.truncated_calls is not None and result.truncated_calls > 0 for result in known),
            "mean_score": mean_score(scores),
        }

    finish_times = tuple(item.ended_at for item in items if item.id in ended_ids and item.ended_at is not None)
    # Older requests have no task list. Their result or retained rollout positions give the plan.
    task_count = len(request.task_names)
    if not task_count:
        if stored.result is not None:
            task_count = len(stored.result.scores.tasks)
        else:
            task_count = max((item_position(item.id)[1] + 1 for item in items), default=0)
    counts = _counts(items, task_count)
    benchmarks: list[JsonValue] = []
    if request.collection is not None:
        # The ID gives the rollout's task: the items can come without their payload (``EvaluationResults.rollouts``).
        by_task: dict[str, list[WorkItem]] = {}
        for item in items:
            by_task.setdefault(request.task_names[item_position(item.id)[1]], []).append(item)
        benchmark_means: list[float | None] = []
        for benchmark, task_names in request.collection.benchmarks:
            rollouts = [item for name in task_names for item in by_task.get(name, ())]
            benchmark_counts = _counts(rollouts, len(task_names))
            benchmarks.append({"benchmark": benchmark, **benchmark_counts})
            benchmark_means.append(cast(float | None, benchmark_counts["mean_score"]))
        if request.collection.average == "benchmark":
            counts["mean_score"] = mean_benchmark_score(benchmark_means)
    return RolloutCounts(
        counts, benchmarks, finish_times, request.task_names, request.rollouts_per_task, request.collection
    )


def planned_rollout(
    seed: EvaluationRollout, request: ArtifactEvaluationRequest, task_index: int, repeat: int
) -> EvaluationRollout:
    """The rollout at ``task_index`` and ``repeat`` with the accepted task and the seed's shared inputs."""
    return replace(
        seed,
        task_index=task_index,
        task_name=request.task_names[task_index],
        repeat=repeat,
        task_digest=request.task_digest(task_index),
    )


def rollout_work(rollout: EvaluationRollout) -> NewWork:
    """The work item of ``rollout`` in the evaluations queue."""
    return EVALUATION_ROLLOUT_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE, rollout.item_id(), rollout.scenario, EVALUATION_ROLLOUT_KIND, rollout
    )


def template_work(rollout: EvaluationRollout) -> NewWork:
    """The template item of the task of ``rollout`` in the evaluations queue. Its payload is the task's first
    rollout, so the item of a task is the same whichever rollout of the task makes it."""
    return TASK_TEMPLATE_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE,
        template_item_id(rollout.evaluation_id, rollout.task_index),
        rollout.scenario,
        TASK_TEMPLATE_KIND,
        replace(rollout, repeat=0),
    )


__all__ = [
    "AGENT_TIMEOUT_EXCEPTION",
    "CANCELLED_ERROR",
    "DECIDED_ERROR",
    "DECIDED_STOP_PREFIX",
    "ETA_WINDOW_SECONDS",
    "FAILURES_ERROR",
    "FAILURE_STOP_PREFIX",
    "ROLLOUTS_LOST_ERROR",
    "STOPPED_ERROR",
    "STOP_RUN_PREFIX",
    "archived_attempt_metadata",
    "current_rollout_attempt",
    "evaluation_progress",
    "evaluation_stop_reason",
    "item_stop_reason",
    "planned_rollout",
    "rollout_cancelled",
    "rollout_ended",
    "rollout_failed",
    "rollout_failure_cause",
    "rollout_outcome",
    "rollout_parked",
    "rollout_part",
    "rollout_result",
    "rollout_timed_out",
    "rollout_waits",
    "rollout_work",
    "settled_state",
    "stop_metadata",
    "template_work",
]

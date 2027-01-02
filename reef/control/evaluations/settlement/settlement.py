"""Decide evaluation progress from a queue snapshot, without opening stores or scheduling work."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    DECIDED_STOP_PREFIX,
    FAILURE_STOP_PREFIX,
    FAILURES_ERROR,
    ROLLOUTS_LOST_ERROR,
    STOP_RUN_PREFIX,
    check_rollout_order,
    item_stop_reason,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_outcome,
    rollout_result,
    rollout_waits,
)
from reef.control.evaluations.work import RunningRollouts
from reef.core.activation import ActivationRule
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    STOP_RUN_ACCEPTED_METADATA,
    item_position,
    rollout_item_id,
    rollout_of,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.harnesses import rollout_harness
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.scenario.evaluations import StoredEvaluation

#: The rollouts that must end before Reef checks ``max_failed_fraction``; a smaller evaluation checks at its end.
FAILURE_CHECK_ROLLOUTS = 10


@dataclass(frozen=True)
class PendingRollouts:
    """Work that plan_settlement gives EvaluationResults.settle before the next settle.

    Missing holds strictly increasing nonnegative first-run offsets in task and repeat order. Retries holds final items
    marked to run again in strict task and repeat order for one evaluation. Both tuples can be empty while other work is active.
    """

    missing: tuple[int, ...]
    retries: tuple[WorkItem, ...]

    def __post_init__(self) -> None:
        if any(index < 0 or (i and self.missing[i - 1] >= index) for i, index in enumerate(self.missing)):
            raise ValueError("missing rollout offsets must be nonnegative and strictly increasing")
        check_rollout_order(self.retries)
        if any(not rollout_waits(item) for item in self.retries):
            raise ValueError("pending retries must wait for admission")


@dataclass(frozen=True)
class EvaluationFailure:
    """A terminal error and its stored reason. With an item error, cancel outstanding work first.

    plan_settlement gives EvaluationResults.end a nonempty evaluation error and a stop reason.
    Cancellation has no item error. Lost work requires the lost-work error. A failure or
    decided stop uses its matching item error when work remains, and None after work ends.
    """

    error: str
    reason: Literal["cancelled", "failure_stop", "decided_stop", "rollouts_lost"]
    item_error: str | None = None

    def __post_init__(self) -> None:
        allowed = {
            "cancelled": (None,),
            "rollouts_lost": (ROLLOUTS_LOST_ERROR,),
            "failure_stop": (None, FAILURES_ERROR),
            "decided_stop": (None, DECIDED_ERROR),
        }
        if not self.error or self.item_error not in allowed.get(self.reason, ()):
            raise ValueError("evaluation error and item error must match the stop reason")


def plan_prefix(stored: StoredEvaluation, counts: Mapping[str, tuple[int, str, bool]]) -> tuple[bool, range] | None:
    """Return whether a worker started and which offsets to admit, or None to inspect individual rows."""
    request = stored.request
    per_task = request.rollouts_per_task
    if not counts or "failed" in counts or any(marked for _, _, marked in counts.values()):
        return None
    held = sum(count for count, _, _ in counts.values())
    finished = counts.get("finished", (0, "", False))[0]
    active = held - finished
    total = len(request.task_names) * per_task
    # A finished item can hold a failed score. Read its result once the failure check can stop the evaluation.
    if request.max_failed_fraction is not None and finished >= min(FAILURE_CHECK_ROLLOUTS, total):
        return None
    if request.stop_when_decided and finished > 0:
        return None
    started = bool(counts.keys() & {"assigned", "running"})
    largest = max(largest for _, largest, _ in counts.values())
    return admitted_prefix(stored, held, active, largest, started)


def plan_snapshot(stored: StoredEvaluation, snapshot: RunningRollouts) -> tuple[bool, range] | None:
    """As ``plan_prefix``, from the counted parts of a snapshot, which also say how many rollouts have no score."""
    request = stored.request
    parts = snapshot.parts
    held = len(snapshot.items)
    ended = parts["scored"] + parts["unscored"]
    if not held or parts["marked"]:
        return None
    limit = request.max_failed_fraction
    total = len(request.task_names) * request.rollouts_per_task
    if limit is not None and ended >= min(FAILURE_CHECK_ROLLOUTS, total) and parts["unscored"] > limit * ended:
        return None
    if request.stop_when_decided and ended:
        return None
    return admitted_prefix(stored, held, held - ended, next(reversed(snapshot.items)), parts["held"] > 0)


def admitted_prefix(
    stored: StoredEvaluation, held: int, active: int, largest: str, started: bool
) -> tuple[bool, range] | None:
    """The answer of ``plan_prefix`` when no ended rollout stops the evaluation. The queue holds ``held`` rollouts up
    to the one with the ID ``largest``, of which ``active`` have not ended, and ``started`` says that a worker holds
    one."""
    request = stored.request
    per_task = request.rollouts_per_task
    evaluation_id = stored.evaluation_id
    total = len(request.task_names) * per_task
    if held == total and active and (request.sandbox != "e2b" or started or stored.state == "running"):
        return started, range(0)
    if held == total or request.sandbox == "e2b":
        return None
    # A retained prefix has exactly one item per position through the largest ID.
    if held > total or largest != rollout_item_id(evaluation_id, *divmod(held - 1, per_task)):
        return None
    free = total - held if request.max_concurrent_rollouts is None else request.max_concurrent_rollouts - active
    positions = range(held, min(total, held + free))
    return started, positions


def plan_settlement(
    request: ArtifactEvaluationRequest,
    rule: ActivationRule,
    seed: WorkItem | None,
    items: Sequence[WorkItem],
    templates: Mapping[int, WorkItem],
) -> PendingRollouts | EvaluationFailure | PolicyEvaluation:
    """Choose work, failure or final scores from rows in rollout order and templates by task.

    The seed supplies shared inputs when the rows omit payloads. Check missing rows before
    the early stops (``early_stop``). A stopped run can admit retries but no new positions.
    """
    per_task = request.rollouts_per_task
    total = len(request.task_names) * per_task

    # Stop the evaluation when the queue lost rollouts.
    # Settle adds the rollouts of a task in repeat order and, off e2b, the tasks in order. A rollout that the
    # queue does not hold below the highest held one of its run (the task on e2b, else the evaluation) was
    # added and lost. Retention keeps the items of an evaluation that has not ended, so only a store that
    # lost items gets here. The evaluation fails rather than run the rollout again (issue #1888).
    run_length = per_task if request.sandbox == "e2b" else max(total, 1)
    held: Counter[int] = Counter()
    highest: dict[int, int] = {}
    for item in items:
        index, repeat = item_position(item.id)[1:]
        run, offset = (index, repeat) if request.sandbox == "e2b" else (0, index * per_task + repeat)
        held[run] += 1
        highest[run] = max(offset, highest.get(run, 0))
    if any(offset + 1 != held[run] for run, offset in highest.items()):
        return EvaluationFailure(ROLLOUTS_LOST_ERROR, "rollouts_lost", ROLLOUTS_LOST_ERROR)
    stop = early_stop(request, rule, items, templates)
    if stop is not None:
        return stop

    # A stop keeps unstarted positions out of the queue until a resume.
    cancelled = [item for item in items if rollout_cancelled(item)]
    unstarted_at_stop = next(
        (cast(int, item.metadata[RETRY_STOP_METADATA]) for item in items if item.metadata.get(RETRY_STOP_METADATA)),
        0,
    )
    # Each rollout has a fixed ID, so two settles at once add it once. The rollouts to add are those that the
    # queue does not hold, in task and repeat order: the end of each run, because no rollout below it is lost.
    missing = tuple(
        position
        for run, start in enumerate(range(0, total, run_length))
        for position in range(start + held[run], start + run_length)
    )
    waiting = () if cancelled or unstarted_at_stop else missing
    retry_waiting = tuple(item for item in items if rollout_waits(item))
    if waiting or retry_waiting or not all(item.final for item in items):
        return PendingRollouts(waiting, retry_waiting)

    unstarted_stop_reason = next(
        (
            cast(str, item.metadata[RETRY_STOP_REASON_METADATA])
            for item in items
            if item.metadata.get(RETRY_STOP_REASON_METADATA)
        ),
        "failure_stop",
    )
    return evaluation_end(request, seed, items, cancelled, len(missing), unstarted_at_stop, unstarted_stop_reason)


def early_stop(
    request: ArtifactEvaluationRequest,
    rule: ActivationRule,
    items: Sequence[WorkItem],
    templates: Mapping[int, WorkItem],
) -> EvaluationFailure | None:
    """Return why the evaluation stops before its remaining rollouts run, or None to go on.

    The checks run in this order, so that the error names the most specific reason: a failure that each rollout
    would meet (``stop_run_failure``), too many failed rollouts (``max_failed_fraction``), and, with
    ``stop_when_decided``, an activation outcome that the rollouts that are left cannot change.
    """
    total = len(request.task_names) * request.rollouts_per_task
    ended = [item for item in items if rollout_ended(item) and not rollout_cancelled(item)]
    refused = stop_run_failure(ended)
    if refused is not None:
        return refused
    failed = sum(rollout_failed(item) for item in ended)
    limit = request.max_failed_fraction
    if limit is not None and len(ended) >= min(FAILURE_CHECK_ROLLOUTS, total) and failed > limit * len(ended):
        error = (
            f"{FAILURE_STOP_PREFIX} {failed} of {len(ended)} ended ({failed / len(ended):.0%}), "
            f"over the limit of {limit:.0%}"
        )
        return EvaluationFailure(error, "failure_stop", FAILURES_ERROR)
    if not request.stop_when_decided or not 0 < len(ended) < total or type(rule) is not EvaluatedActivation:
        return None
    if any(item.metadata.get(DECIDED_STOP_BYPASS_METADATA) for item in (*items, *templates.values())):
        return None
    unscored = unscored_benchmark(request, ended)
    if unscored is not None:
        error = f"{DECIDED_STOP_PREFIX} every rollout of benchmark {unscored!r} ended with no score"
        return EvaluationFailure(error, "decided_stop", DECIDED_ERROR)
    scores = [None if rollout_failed(item) else rollout_result(item).score.value for item in ended]
    if rule.decided_outcome(total, scores, score_bounds=None) == "fail":
        error = f"{DECIDED_STOP_PREFIX} cannot reach activation threshold after {len(ended)} of {total} rollouts"
        return EvaluationFailure(error, "decided_stop", DECIDED_ERROR)
    return None


def stop_run_failure(ended: Sequence[WorkItem]) -> EvaluationFailure | None:
    """Return the stop for the rollouts of ``ended`` whose cause has the action ``stop_run`` (``CAUSE_ACTIONS``), or
    None without one.

    Such a failure is the deployment's, so each rollout that is left would meet it. An attempt that a later retry or
    resume accepted (``STOP_RUN_ACCEPTED_METADATA``) does not count.
    """
    causes = Counter(
        outcome.cause
        # A finished item has the cause of its trial, which is never one of these. Skip the read of its result.
        for item in ended
        if item.state == "failed"
        and (outcome := rollout_outcome(item)).action == "stop_run"
        and item.metadata.get(STOP_RUN_ACCEPTED_METADATA) != item.attempt_count
    )
    if not causes:
        return None
    counts = ", ".join(f"{count} with {cause}" for cause, count in sorted(causes.items()))
    error = f"{STOP_RUN_PREFIX} {counts}, of {len(ended)} ended"
    return EvaluationFailure(error, "failure_stop", FAILURES_ERROR)


def unscored_benchmark(request: ArtifactEvaluationRequest, ended: Sequence[WorkItem]) -> str | None:
    """Return the first benchmark whose rollouts all ended with no score, when the mean weights each benchmark
    equally, else None. That mean stays None, whatever the rollouts that are left score (``mean_benchmark_score``).
    """
    collection = request.collection
    if collection is None or collection.average != "benchmark":
        return None
    unscored = Counter(request.task_names[item_position(item.id)[1]] for item in ended if rollout_failed(item))
    for benchmark, task_names in collection.benchmarks:
        if all(unscored[name] == request.rollouts_per_task for name in task_names):
            return benchmark
    return None


def evaluation_end(
    request: ArtifactEvaluationRequest,
    seed: WorkItem | None,
    items: Sequence[WorkItem],
    cancelled: Sequence[WorkItem],
    missing_count: int,
    unstarted_at_stop: int,
    unstarted_stop_reason: str,
) -> PolicyEvaluation | EvaluationFailure:
    """Return the end of an evaluation whose rollout ``items`` in the queue all ended: its result or failure.

    ``seed`` is the first rollout item with its payload, or None when ``items`` hold their payloads. ``cancelled``
    are the rollouts that a cancel or a stop ended, and ``missing_count`` the count of rollouts that the queue does
    not hold. ``unstarted_at_stop`` is the count of unstarted rollouts that a retry of a stopped evaluation kept
    (``RETRY_STOP_METADATA``, or True from an older marker), or 0, and ``unstarted_stop_reason`` the reason of that
    stop.

    An evaluation with cancelled rollouts, or with unstarted rollouts that a stop kept, fails with an error that
    says again what ended it: a cancel, a decided stop, or the failure check. Any other evaluation finishes with
    the scores of its rollouts by task.
    """
    if cancelled:
        reasons = {item_stop_reason(item) for item in cancelled}
        if "cancelled" in reasons:
            return EvaluationFailure(CANCELLED_ERROR, "cancelled")
        if "decided_stop" in reasons:
            return EvaluationFailure(
                f"{DECIDED_STOP_PREFIX} {len(cancelled)} rollouts stopped and wait for a resume",
                "decided_stop",
            )
        return EvaluationFailure(
            f"{FAILURE_STOP_PREFIX} the stop ended {len(cancelled)} rollouts, which wait for a resume",
            "failure_stop",
        )
    if unstarted_at_stop:
        if unstarted_stop_reason == "cancelled":
            return EvaluationFailure(CANCELLED_ERROR, "cancelled")
        # An older marker was true and kept no count.
        count = missing_count if unstarted_at_stop is True else unstarted_at_stop
        if unstarted_stop_reason == "decided_stop":
            return EvaluationFailure(
                f"{DECIDED_STOP_PREFIX} {count} unstarted rollouts wait for a resume", "decided_stop"
            )
        return EvaluationFailure(f"{FAILURE_STOP_PREFIX} {count} unstarted rollouts wait for a resume", "failure_stop")
    first = rollout_of(seed or items[0])
    if request.task_names:
        names = list(dict.fromkeys(request.task_names[item_position(item.id)[1]] for item in items))
    else:
        # An evaluation without accepted task names gets them from the retained rollout payloads.
        names = list(dict.fromkeys(rollout_of(item).task_name for item in items))
    scores = [rollout_result(item).score if item.state == "finished" else RolloutScore(None) for item in items]
    return PolicyEvaluation(rollout_harness(first), first.model, RolloutScores.by_task(names, scores))

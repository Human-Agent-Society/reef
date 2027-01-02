"""Format rollout rows and evaluation summaries without reading the queue or the call store."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, cast

from reef.control.evaluation_progress import (
    current_rollout_attempt,
    rollout_ended,
    rollout_outcome,
    rollout_waits,
)
from reef.core.evaluation.calls import Caller, EvaluationCallTotals
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    item_position,
    rollout_attempts,
)
from reef.core.work.queue import WorkItem
from reef.protocol.base import JsonValue
from reef.storage.data.metadata import RolloutCallTotals
from reef.storage.scenario.evaluations import StoredEvaluation


def rollout_attempt_views(item: WorkItem) -> list[dict[str, JsonValue]]:
    """The per-attempt history of ``item``, ordered from attempt 1 to ``item.attempt_count``.

    Each entry has ``{attempt, outcome, error, cause, score, trial_exception, started_at, ended_at}``. Recorded entries
    come from ``ATTEMPTS_METADATA``; the latest attempt falls back to ``item``'s current state when running or not yet
    archived. Earlier unrecorded attempts on an older item read as ``deferred`` when ``deferred_attempt_count``
    accounts for all of them, and ``unknown`` otherwise.
    """
    if item.attempt_count < 1:
        return []
    recorded = rollout_attempts(item)
    current = None if item.attempt_count in recorded else current_rollout_attempt(item)
    if item.state in ("assigned", "running"):
        latest_outcome: str | None = "running"
    elif item.attempt_count in recorded:
        latest_outcome = recorded[item.attempt_count].outcome
    elif current is not None:
        latest_outcome = current.outcome
    else:
        latest_outcome = None
    all_earlier_deferred = item.deferred_attempt_count == item.attempt_count or (
        item.deferred_attempt_count == item.attempt_count - 1 and latest_outcome != "deferred"
    )
    entries: list[dict[str, JsonValue]] = []
    for number in range(1, item.attempt_count + 1):
        if number == item.attempt_count and item.state in ("assigned", "running"):
            entries.append(
                {
                    "attempt": number,
                    "outcome": "running",
                    "error": None,
                    "cause": None,
                    "score": None,
                    "trial_exception": None,
                    "started_at": item.attempt_started_at,
                    "ended_at": None,
                }
            )
            continue
        record = recorded.get(number)
        if record is None and number == item.attempt_count:
            record = current
        if record is not None:
            attempt_started = record.started_at
            if attempt_started is None and number == item.attempt_count:
                attempt_started = item.attempt_started_at
            entries.append(
                {
                    "attempt": number,
                    "outcome": record.outcome,
                    "error": record.error,
                    "cause": record.cause,
                    "score": None if record.score is None else record.score.to_json(),
                    "trial_exception": record.trial_exception,
                    "started_at": attempt_started,
                    "ended_at": record.ended_at,
                }
            )
        else:
            entries.append(
                {
                    "attempt": number,
                    "outcome": "deferred" if all_earlier_deferred else "unknown",
                    "error": None,
                    "cause": None,
                    "score": None,
                    "trial_exception": None,
                    "started_at": None,
                    "ended_at": None,
                }
            )
    return entries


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


def rollout_rows(
    stored: StoredEvaluation,
    items: Sequence[WorkItem],
    positions: Sequence[tuple[int, int]] | None,
) -> list[dict[str, Any]]:
    """Include waiting positions in request or page order even when their items do not exist."""
    views: dict[tuple[int, int], dict[str, Any]] = {}
    for item in items:
        # The items can come without their payload, so the ID gives the rollout's task and repeat.
        _, task_index, repeat = item_position(item.id)
        waits = rollout_waits(item)
        result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" and not waits else None
        outcome = rollout_outcome(item) if rollout_ended(item) else None
        views[task_index, repeat] = {
            "task": stored.request.task_names[task_index],
            "task_index": task_index,
            "repeat": repeat,
            "state": "waiting" if waits else item.state,
            "attempt_count": item.attempt_count,
            "stopped_attempt_count": item.stopped_attempt_count,
            "deferred_attempt_count": item.deferred_attempt_count,
            "attempts": rollout_attempt_views(item),
            "started_at": item.started_at,
            "attempt_started_at": item.attempt_started_at,
            "ended_at": None if waits else item.ended_at,
            "score": None if result is None else result.score.to_json(),
            "outcome": None if outcome is None else outcome.state,
            "rewards": None if result is None or result.rewards is None else dict(result.rewards),
            # A rollout that finished with a failed score keeps its reason in its result. A rollout that
            # waits for a retry shows no result of its last attempt.
            "error": None if waits else (item.error if result is None else result.error),
            # A cancel or a stop ended a rollout whose work did not fail, so it has no cause, as in the progress.
            "cause": None if outcome is None else outcome.cause,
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
            "attempts": [],
            "started_at": None,
            "attempt_started_at": None,
            "ended_at": None,
            "score": None,
            "outcome": None,
            "rewards": None,
            "error": None,
            "cause": None,
            "trial_exception": None,
            "truncated_calls": None,
        }
        for index, repeat in ordered
    ]
    return listed


def attach_call_totals(listed: list[dict[str, Any]], kept: Mapping[tuple[int, int], RolloutCallTotals]) -> None:
    """Add per-attempt and per-rollout totals to the response being built."""
    fields: tuple[tuple[Caller, str], ...] = (("agent", "calls"), ("verifier", "verifier_calls"))
    for view in listed:
        of_rollout = kept.get((view["task_index"], view["repeat"]), {})
        latest = of_rollout.get((view["attempt_count"], "agent"))
        view["latest_calls"] = None if latest is None else latest.to_json()
        for attempt_view in view["attempts"]:
            attempt_number = attempt_view["attempt"]
            attempt_calls = of_rollout.get((attempt_number, "agent"))
            attempt_verifier = of_rollout.get((attempt_number, "verifier"))
            attempt_view["calls"] = None if attempt_calls is None else attempt_calls.to_json()
            attempt_view["verifier_calls"] = None if attempt_verifier is None else attempt_verifier.to_json()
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

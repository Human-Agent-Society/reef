"""Classify completed trials and retain evaluation diagnostics independently of scoring."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from reef.core.evaluation.scores import (
    CAUSE_ACTIONS,
    OTHER_FAILURE_CAUSE,
    ROLLOUT_FAILURE_CAUSES,
    TRIAL_EXCEPTION_CAUSES,
)
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    ATTEMPTS_METADATA,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    EvaluationRollout,
    RolloutAttempt,
    RolloutAttemptOutcome,
    RolloutResult,
    recorded_attempt_metadata,
)
from reef.core.work.queue import WorkItem
from reef.evaluation.service.calls import RolloutCalls, verifier_output, verifier_rewards
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.workers import ItemAttemptFailedError, ItemDeferredError, ItemFailedError
from reef.harness.harbor.rollouts import TaskRolloutRunner, missing_reward_error, trial_exception_type
from reef.harness.harbor.runner import trial_directory
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.samples.generator import TaskRollout
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RolloutRecords:
    """Best-effort diagnostics for one worker.

    The queue stores counts per attempt. Candidate endpoints retain calls and trajectories.
    An optional observer reads a trial before removal. Diagnostic failures never change a score.
    """

    queue: WorkQueue
    endpoints: CandidateEndpoints
    trial_observer: TrialObserver | None

    def write_agent_calls(self, rollout: EvaluationRollout, attempt: int, count: int) -> None:
        """Write that attempt ``attempt`` of ``rollout`` captured ``count`` agent calls (``AGENT_CALLS_METADATA``),
        before the attempt ends. It writes with no lease: a worker that lost its lease still counts its own attempt.
        A failed write is logged; a reader then takes the kept calls of the attempt as complete."""
        try:
            found = self.queue.read_items(EVALUATIONS_QUEUE, [rollout.item_id()], payload=False)
            if not found:
                return
            item = found[0]
            stored = item.metadata.get(AGENT_CALLS_METADATA)
            counts = dict(stored) if isinstance(stored, Mapping) else {}
            counts[str(attempt)] = count
            self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, AGENT_CALLS_METADATA, counts)
        except Exception:
            logger.exception("could not count the agent calls of attempt %d of rollout %s", attempt, rollout.item_id())

    def capture_trial(self, rollout: EvaluationRollout, attempt: int, result: TaskRollout) -> str | None:
        """Retain verifier output and notify the observer before the trial directory goes away.

        Read the exception once, before the observer runs. The observer and scorer use that same value
        to decide whether the attempt was deferred.
        """
        directory = trial_directory(result.trial_uri)
        self.keep_verifier_output(rollout, attempt, directory)
        exception_type = trial_exception_type(result.trial_uri)
        if self.trial_observer is not None:
            trial = EvaluationTrial(
                rollout.scenario,
                rollout.evaluation_id,
                rollout.task_index,
                rollout.task_name,
                rollout.repeat,
                attempt,
                directory,
                result.error,
                deferred=exception_type in SANDBOX_CAPACITY_ERRORS,
            )
            try:
                self.trial_observer.observe(trial)
            except Exception:
                logger.exception("the trial observer failed on rollout %s", rollout.item_id())
        return exception_type

    def keep_verifier_output(self, rollout: EvaluationRollout, attempt: int, trial: Path | None) -> None:
        """Keep the calls and trajectories that the verifier of attempt ``attempt`` of ``rollout`` wrote to the trial
        directory ``trial`` (``verifier_output``). They are for people to read, so a file that Reef cannot read, or a
        call or trajectory that it cannot keep, is logged, and the rollout and its score do not change."""
        try:
            calls, trajectories, skipped = verifier_output(trial, rollout, attempt)
        except OSError:
            logger.exception("could not read the verifier output of rollout %s", rollout.item_id())
            return
        if skipped:
            logger.warning("skipped %d verifier lines or files of rollout %s", skipped, rollout.item_id())
        for call in calls:
            try:
                self.endpoints.add_call(rollout, call)
            except Exception:
                logger.exception(
                    "could not keep verifier call %d of rollout %s", call.summary.index, rollout.item_id()
                )
        for trajectory in trajectories:
            try:
                self.endpoints.add_trajectory(rollout, trajectory)
            except Exception:
                logger.exception(
                    "could not keep verifier trajectory %s of rollout %s", trajectory.name, rollout.item_id()
                )


def attempt_metadata(
    item: WorkItem,
    outcome: RolloutAttemptOutcome,
    detail: str,
    ended_at: float,
    metadata: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """Include the attempt history in the same queue update that failed or returned this claim.

    Only the current attempt's failure can supply its cause. Preserve the other fields of the queue update,
    including any sandbox handoff record.
    """
    updated = dict(metadata or {})
    cause = None
    if outcome == "failed":
        record = updated.get(FAILURE_CAUSE_METADATA)
        cause = OTHER_FAILURE_CAUSE
        if (
            isinstance(record, Mapping)
            and record.get("attempt") == item.attempt_count
            and isinstance(record.get("cause"), str)
            and record["cause"] in ROLLOUT_FAILURE_CAUSES
        ):
            cause = record["cause"]
    attempt = RolloutAttempt(outcome, error=detail, cause=cause, started_at=item.attempt_started_at, ended_at=ended_at)
    updated[ATTEMPTS_METADATA] = recorded_attempt_metadata(item, item.attempt_count, attempt)
    return updated


def failed_attempt(message: str, attempt: int, cause: str, *, retry: bool | None = None) -> ItemAttemptFailedError:
    """The error that fails attempt ``attempt`` of a rollout with ``message`` for ``cause``, a name of
    ``ROLLOUT_FAILURE_CAUSES``, with the record of the cause (``FAILURE_CAUSE_METADATA``). The change that fails the
    attempt sets the record, so an attempt that does not end the item records nothing.

    The action of the cause (``CAUSE_ACTIONS``) decides whether the rollout runs again unless ``retry`` overrides it.
    A retryable attempt fails with ``ReefError``, so the queue runs the rollout again while it has attempts left.
    Otherwise the attempt fails the rollout for good with ``ItemFailedError``."""
    should_retry = CAUSE_ACTIONS[cause] == "retry" if retry is None else retry
    error = ReefError(message) if should_retry else ItemFailedError(message)
    return ItemAttemptFailedError(error, {FAILURE_CAUSE_METADATA: {"attempt": attempt, "cause": cause}})


def format_reward_diagnostics(rewards: Mapping[str, object]) -> str:
    """Render reward names and values without letting an oversized integer break the failure message."""
    parts: list[str] = []
    for name, value in rewards.items():
        try:
            rendered = repr(value)
        except (ValueError, OverflowError):
            rendered = f"<{type(value).__name__} too large to format>"
        parts.append(f"{name!r}: {rendered}")
    return "{" + ", ".join(parts) + "}"


def trial_result(
    attempt: int, runner: TaskRolloutRunner, result: TaskRollout, calls: RolloutCalls, exception_type: str | None
) -> RolloutResult:
    """Score the trial, or fail its attempt with a cause, or defer it for want of sandbox capacity.

    A failed attempt has a name of ``ROLLOUT_FAILURE_CAUSES``, and the action of the cause decides whether the rollout
    runs again (``failed_attempt``). A trial that ended with no error and no reward, or with multiple verifier rewards
    and no primary ``reward`` entry, gets no score: its attempt fails with the cause ``verifier_failed``, and never
    scores 0 or retries as a harness error. A trial that called the model and failed with no reward has the cause of
    its error (``TRIAL_EXCEPTION_CAUSES``). When that cause is a ``retry`` cause, the attempt fails and the rollout
    runs again. Else the rollout finishes with a failed score, and the result keeps the error.
    """
    if exception_type in SANDBOX_CAPACITY_ERRORS:
        raise ItemDeferredError(f"waiting for sandbox capacity: {result.error}")
    if exception_type in SANDBOX_REQUEST_ERRORS:
        # An invalid sandbox request fails the same way again, so do not retry it.
        raise failed_attempt(
            f"the sandbox service refused the sandbox: {result.error}", attempt, "sandbox_start_failed", retry=False
        )
    # A required tool-less agent step (such as a native sub-agent with ``tools: []``) fails the trial
    # with ``result.error``, so a refusal of the last call counts then.
    refusal = calls.refusal_and_cause(trial_failed=bool(result.error))
    if refusal is not None:
        # The agent met a provider refusal, so a score, 0 above all, would judge the provider.
        refusal_error, refusal_cause = refusal
        raise failed_attempt(refusal_error, attempt, refusal_cause)
    service_failure = calls.service_failure()
    if service_failure is not None:
        # The agent stopped on a failed call or lost much of its time to them, so a score, 0 above all, would
        # judge the service.
        raise failed_attempt(service_failure, attempt, "provider_unavailable")
    trial_cause = TRIAL_EXCEPTION_CAUSES.get(exception_type or "", OTHER_FAILURE_CAUSE)
    missing_reward = missing_reward_error(result.rewards)
    missing_primary_reward = (
        result.reward is None
        and exception_type is None
        and missing_reward is not None
        and result.error == missing_reward
    )
    if runner.policy_model is None:
        # The agent calls no model, so no call can be missing. A trial that failed with no reward did not reach the
        # end of its verifier.
        if missing_primary_reward and missing_reward is not None:
            raise failed_attempt(missing_reward, attempt, "verifier_failed")
        if result.reward is None and result.error:
            raise failed_attempt(f"the trial gave no reward: {result.error}", attempt, trial_cause)
    elif not calls.answered:
        # A verifier can write a reward with no call, so that reward says nothing of the candidate's model. A
        # trial whose sandbox did not start makes no call either.
        error = result.error or "the agent made no model call"
        raise failed_attempt(f"the rollout reached no model: {error}", attempt, trial_cause)
    # A trial that ended with no error ran its verifier. The runner gives no reward when the verifier wrote none,
    # wrote multiple entries without a primary reward, or wrote a non-finite reward (``rollout_reward``). A score of
    # 0 would judge the candidate for a fault of the verifier.
    if missing_primary_reward and missing_reward is not None:
        raise failed_attempt(missing_reward, attempt, "verifier_failed")
    if result.reward is None and not result.error:
        raise failed_attempt(
            f"the verifier gave no finite reward: {format_reward_diagnostics(result.rewards)}",
            attempt,
            "verifier_failed",
        )
    score = runner.rollout_score(result)
    if score.is_failed:
        if CAUSE_ACTIONS[trial_cause] == "retry":
            raise failed_attempt(f"the trial gave no reward: {result.error}", attempt, trial_cause)
        # The rollout's item finishes with this score, so the item has no error; keep the reason in the result.
        return RolloutResult(score, None, result.error, exception_type, calls.truncated, result.extra_instructions)
    # A trial that ended with an error can still have a score: the verifier scores what an agent left when
    # it ran out of time. The class of the error stays with the score, so a reader can count such rollouts.
    return RolloutResult(
        score,
        verifier_rewards(result.rewards),
        None,
        exception_type,
        calls.truncated,
        result.extra_instructions,
    )

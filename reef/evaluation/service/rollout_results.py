"""Classify completed trials and retain evaluation diagnostics independently of scoring."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from reef.core.evaluation.scores import TRIAL_EXCEPTION_CAUSES
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    EvaluationRollout,
    RolloutResult,
)
from reef.evaluation.service.calls import RolloutCalls, verifier_output, verifier_rewards
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.workers import ItemAttemptFailedError, ItemDeferredError, ItemFailedError
from reef.harness.harbor.rollouts import TaskRolloutRunner
from reef.protocol.base import ReefError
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

    def observe_trial(self, rollout: EvaluationRollout, trial: EvaluationTrial) -> None:
        """Give ``trial`` of ``rollout`` to the trial observer, when there is one. Its failure is logged, and the
        rollout and its score do not change."""
        if self.trial_observer is None:
            return
        try:
            self.trial_observer.observe(trial)
        except Exception:
            logger.exception("the trial observer failed on rollout %s", rollout.item_id())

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


def failed_attempt(error: Exception, attempt: int, cause: str) -> ItemAttemptFailedError:
    """``error``, which fails attempt ``attempt`` of a rollout, with the record that the attempt has no score for
    ``cause``, a name of ``ROLLOUT_FAILURE_CAUSES`` (``FAILURE_CAUSE_METADATA``). The change that fails the attempt
    sets the record, so an attempt that does not end the item records nothing."""
    return ItemAttemptFailedError(error, {FAILURE_CAUSE_METADATA: {"attempt": attempt, "cause": cause}})


def trial_result(
    attempt: int, runner: TaskRolloutRunner, result: TaskRollout, calls: RolloutCalls, exception_type: str | None
) -> RolloutResult:
    """Score the trial or classify its failure for retry, deferral or permanent refusal.

    A trial that ended with no error and no reward gets no score: its verifier wrote no reward, or one that is not a
    finite number. The attempt fails with the cause ``verifier_failed``, and never scores 0.
    """
    if exception_type in SANDBOX_CAPACITY_ERRORS:
        raise ItemDeferredError(f"waiting for sandbox capacity: {result.error}")
    if exception_type in SANDBOX_REQUEST_ERRORS:
        raise failed_attempt(
            ItemFailedError(f"the sandbox service refused the sandbox: {result.error}"),
            attempt,
            "sandbox_start_failed",
        )
    # A required tool-less agent step (such as a native sub-agent with ``tools: []``) fails the trial
    # with ``result.error``, so a refusal of the last call counts then.
    refusal = calls.refusal_and_cause(trial_failed=bool(result.error))
    if refusal is not None:
        # The agent met a provider refusal, so a score, 0 above all, would judge the provider, and a new
        # sandbox at once would meet the same refusal.
        refusal_error, refusal_cause = refusal
        raise failed_attempt(ItemFailedError(refusal_error), attempt, refusal_cause)
    service_failure = calls.service_failure()
    if service_failure is not None:
        # The agent stopped on a failed call or lost much of its time to them, so a score, 0 above all, would
        # judge the service. Another attempt can find the service well again.
        raise failed_attempt(ReefError(service_failure), attempt, "provider_unavailable")
    unscored = None
    if runner.policy_model is None:
        # The agent calls no model, so no call can be missing. A trial that failed with no reward did not reach the
        # end of its verifier: the attempt fails with the reason, and the rollout is retried as any other failed
        # attempt.
        if result.reward is None and result.error:
            unscored = ReefError(f"the trial gave no reward: {result.error}")
    elif not calls.answered:
        # A verifier can write a reward with no call, so that reward says nothing of the candidate's model. A
        # trial whose sandbox did not start makes no call either, so the attempt fails with the reason, and
        # the rollout is retried as any other failed attempt.
        unscored = ReefError(f"the rollout reached no model: {result.error or 'the agent made no model call'}")
    if unscored is not None:
        if exception_type in TRIAL_EXCEPTION_CAUSES:
            raise failed_attempt(unscored, attempt, TRIAL_EXCEPTION_CAUSES[exception_type])
        raise unscored
    # A trial that ended with no error ran its verifier. The runner gives no reward when the verifier wrote none or
    # one that is not a finite number (``rollout_reward``). A score of 0 would then judge the candidate for a fault
    # of the verifier, so the attempt fails with the cause of a failed verifier.
    if result.reward is None and not result.error:
        raise failed_attempt(
            ReefError(f"the verifier gave no finite reward: {dict(result.rewards)}"), attempt, "verifier_failed"
        )
    score = runner.rollout_score(result)
    if score.is_failed:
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

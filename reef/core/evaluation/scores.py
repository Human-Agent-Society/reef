"""Worker failure causes, what Reef does with each, and how a rollout ended."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

#: The cause of a rollout that ended with no score, when Reef names none: any other failure.
OTHER_FAILURE_CAUSE = "harness_error"


#: The causes of a rollout that ended with no score (RFC #1632). A reader takes a name outside this list as
#: ``OTHER_FAILURE_CAUSE``, so that the list can grow.
ROLLOUT_FAILURE_CAUSES = (
    "provider_credit",
    "provider_access",
    "provider_throttled",
    "provider_unavailable",
    "invalid_answer",
    "sandbox_capacity",
    "sandbox_start_failed",
    "sandbox_lost",
    "verifier_failed",
    "storage_unavailable",
    "worker_lost",
    OTHER_FAILURE_CAUSE,
)


#: The failure cause of a trial that ended with no score, by the class name of the Harbor error that ended it. Each
#: other name has ``OTHER_FAILURE_CAUSE``. The evaluation worker and the reader of a rollout's result both use it.
TRIAL_EXCEPTION_CAUSES = {
    "VerifierTimeoutError": "verifier_failed",
    "RewardFileNotFoundError": "verifier_failed",
    "RewardFileEmptyError": "verifier_failed",
    "VerifierOutputParseError": "verifier_failed",
    "SandboxBuildFailedError": "sandbox_start_failed",
    "EnvironmentStartTimeoutError": "sandbox_start_failed",
}


#: What Reef does with a rollout attempt that failed for a cause (``CAUSE_ACTIONS``):
#:
#: - ``retry``: the failure is not the candidate's, and another attempt can pass. The queue runs the rollout again
#:   while it has attempts left (``WorkQueue.max_attempts``).
#: - ``count``: the failure counts against the rollout, and another attempt would fail the same way. The rollout ends
#:   with no score.
#: - ``stop_run``: the failure is the deployment's, such as a provider key with no credit, and every rollout would
#:   meet it. The rollout ends with no score, and does not run again, and its evaluation stops.
CauseAction = Literal["retry", "count", "stop_run"]


#: The action for each name of ``ROLLOUT_FAILURE_CAUSES`` (RFC #2675), as a Kubernetes Job's pod failure policy maps
#: a pod failure to an action. It has exactly one entry for each cause. The evaluation worker reads it to choose
#: whether a failed attempt runs again, and control to stop an evaluation.
CAUSE_ACTIONS: dict[str, CauseAction] = {
    "provider_credit": "stop_run",
    "provider_access": "stop_run",
    # The agent already sent the call again on its own, so another sandbox at once would meet the same limit.
    "provider_throttled": "count",
    "provider_unavailable": "retry",
    "invalid_answer": "count",
    # A rollout that waits for capacity has not failed: the queue parks it and runs it again.
    "sandbox_capacity": "retry",
    "sandbox_start_failed": "retry",
    "sandbox_lost": "retry",
    # A verifier fails the same way on the same work, as Harbor's default retry rule assumes.
    "verifier_failed": "count",
    "storage_unavailable": "retry",
    "worker_lost": "retry",
    OTHER_FAILURE_CAUSE: "retry",
}


#: The states of a final rollout (``RolloutOutcome``).
RolloutState = Literal["scored", "unscored", "cancelled"]


@dataclass(frozen=True)
class RolloutOutcome:
    """How one final rollout of an evaluation ended.

    Values: ``state`` is ``scored`` (the rollout has a score, 0 included), ``unscored`` (its work failed, so it has
    no score) or ``cancelled`` (a cancel or a stop of its evaluation ended it, and its work did not fail). ``cause``
    is a name of ``ROLLOUT_FAILURE_CAUSES`` exactly when ``state`` is ``unscored``, and None otherwise. The
    constructor raises ``ValueError`` for any other pair.

    Operations: ``action`` is ``CAUSE_ACTIONS[cause]`` for an unscored rollout, and None otherwise.

    Purpose: the reader of a final rollout item makes it (``reef.control.evaluations.progress.rollout_outcome``). The
    progress of an evaluation and its rollout views read it.
    """

    state: RolloutState
    cause: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ("scored", "unscored", "cancelled"):
            raise ValueError(f"a rollout state is scored, unscored or cancelled, not {self.state!r}")
        if self.state == "unscored" and self.cause not in ROLLOUT_FAILURE_CAUSES:
            raise ValueError(f"an unscored rollout has a cause of ROLLOUT_FAILURE_CAUSES, not {self.cause!r}")
        if self.state != "unscored" and self.cause is not None:
            raise ValueError(f"a {self.state} rollout has no failure cause")

    @property
    def action(self) -> CauseAction | None:
        return None if self.cause is None else CAUSE_ACTIONS[self.cause]


__all__ = [
    "CAUSE_ACTIONS",
    "OTHER_FAILURE_CAUSE",
    "ROLLOUT_FAILURE_CAUSES",
    "TRIAL_EXCEPTION_CAUSES",
    "CauseAction",
    "RolloutOutcome",
    "RolloutState",
]

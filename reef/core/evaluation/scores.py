"""Worker failure causes and the scores they produce."""

from reef.protocol.evaluation.scores import (
    FAILED,
    PairedMeans,
    RolloutScore,
    RolloutScores,
    mean_benchmark_score,
    mean_score,
    pair_rollouts,
)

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
    "SandboxBuildFailedError": "sandbox_start_failed",
    "EnvironmentStartTimeoutError": "sandbox_start_failed",
}


__all__ = [
    "FAILED",
    "OTHER_FAILURE_CAUSE",
    "ROLLOUT_FAILURE_CAUSES",
    "TRIAL_EXCEPTION_CAUSES",
    "PairedMeans",
    "RolloutScore",
    "RolloutScores",
    "mean_benchmark_score",
    "mean_score",
    "pair_rollouts",
]

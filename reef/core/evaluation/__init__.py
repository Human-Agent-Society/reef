"""Artifact-agnostic contracts for evaluating and selecting candidate updates.

An evaluation runs rollouts and gives their scores (``RolloutScores``). ``Evaluation`` is the base class of a
recipe's ``evaluation``: it reads the scores of a new version (``VersionScores``) and decides whether Reef accepts
the version. A publication policy of a harness recipe and an activation rule of a weight recipe are both
evaluations; training on tasks assembles the same rollouts into samples.

The scores, selection, collection, requests and calls modules re-export values from ``reef.protocol.evaluation``.

- ``scores`` groups and averages rollout scores.
- ``collection`` holds the collection that an evaluation runs on.
- ``policy`` uses the shared harness and model values to define rollout requests and runners.
- ``requests`` holds a client's request to evaluate one artifact, and the settings of such an evaluation.
- ``selection`` holds the base class of a recipe's ``evaluation``, and the contracts that select a candidate.
- ``calls`` holds the model calls of an evaluation rollout.

The package exports the names of these modules, so ``from reef.core.evaluation import Evaluation`` works.
"""

from reef.core.evaluation.policy import (
    ARTIFACT_KINDS,
    ArtifactKind,
    PolicyEvaluation,
    PolicyHarness,
    PolicyModel,
    RolloutRequest,
    RolloutRunner,
)
from reef.protocol.evaluation.calls import (
    CALLERS,
    MAX_CALL_LABEL_CHARACTERS,
    Caller,
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationCallTotals,
    EvaluationTrajectory,
)
from reef.protocol.evaluation.collection import COLLECTION_AVERAGES, CollectionAverage, EvaluationCollection
from reef.protocol.evaluation.requests import (
    LEGACY_SANDBOX_KEY,
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    harness_item,
    harness_item_config,
    harness_item_env,
    refuse_legacy_sandbox_key,
    request_settings,
)
from reef.protocol.evaluation.scores import (
    FAILED,
    OTHER_FAILURE_CAUSE,
    ROLLOUT_FAILURE_CAUSES,
    TRIAL_EXCEPTION_CAUSES,
    PairedMeans,
    RolloutScore,
    RolloutScores,
    mean_benchmark_score,
    mean_score,
    pair_rollouts,
)
from reef.protocol.evaluation.selection import (
    EVALUATION_SIDES,
    CandidateEvaluationPlugin,
    CandidateEvaluator,
    CandidateSelector,
    Evaluation,
    EvaluationResult,
    SelectionDecision,
    UpdateCandidate,
    VersionScores,
)

__all__ = [
    "ARTIFACT_KINDS",
    "CALLERS",
    "COLLECTION_AVERAGES",
    "EVALUATION_SIDES",
    "FAILED",
    "LEGACY_SANDBOX_KEY",
    "MAX_CALL_LABEL_CHARACTERS",
    "OTHER_FAILURE_CAUSE",
    "ROLLOUT_FAILURE_CAUSES",
    "TRIAL_EXCEPTION_CAUSES",
    "ArtifactEvaluationRequest",
    "ArtifactEvaluationSettings",
    "ArtifactKind",
    "Caller",
    "CandidateEvaluationPlugin",
    "CandidateEvaluator",
    "CandidateSelector",
    "CollectionAverage",
    "Evaluation",
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "EvaluationResult",
    "EvaluationTrajectory",
    "PairedMeans",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "RolloutRequest",
    "RolloutRunner",
    "RolloutScore",
    "RolloutScores",
    "SelectionDecision",
    "UpdateCandidate",
    "VersionScores",
    "harness_item",
    "harness_item_config",
    "harness_item_env",
    "mean_benchmark_score",
    "mean_score",
    "pair_rollouts",
    "refuse_legacy_sandbox_key",
    "request_settings",
]

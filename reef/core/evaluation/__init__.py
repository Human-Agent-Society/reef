"""Artifact-agnostic contracts for evaluating and selecting candidate updates.

An evaluation runs rollouts and gives their scores (``RolloutScores``). ``Evaluation`` is the base class of a
recipe's ``evaluation``: it reads the scores of a new version (``VersionScores``) and decides whether Reef accepts
the version. A publication policy of a harness recipe and an activation rule of a weight recipe are both
evaluations; training on tasks assembles the same rollouts into samples.

Recipe scores and acceptance rules come from ``reef.protocol.evaluation``. This package owns execution and API types.

- ``scores`` defines rollout failure causes.
- ``collection`` holds the collection that an evaluation runs on.
- ``policy`` uses the shared harness and model values to define rollout requests and runners.
- ``requests`` holds a client's request to evaluate one artifact, and the settings of such an evaluation.
- ``selection`` defines backend candidate evaluation and publication decisions.
- ``calls`` holds the model calls of an evaluation rollout.
"""

from reef.core.evaluation.calls import (
    CALLERS,
    MAX_CALL_LABEL_CHARACTERS,
    Caller,
    EvaluationCall,
    EvaluationCallSummary,
    EvaluationCallTotals,
    EvaluationTrajectory,
)
from reef.core.evaluation.collection import COLLECTION_AVERAGES, CollectionAverage, EvaluationCollection
from reef.core.evaluation.policy import (
    ARTIFACT_KINDS,
    ArtifactKind,
    PolicyEvaluation,
    PolicyHarness,
    PolicyModel,
    RolloutRequest,
    RolloutRunner,
)
from reef.core.evaluation.requests import (
    LEGACY_SANDBOX_KEY,
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    harness_item,
    harness_item_config,
    harness_item_env,
    refuse_legacy_sandbox_key,
    request_settings,
)
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, ROLLOUT_FAILURE_CAUSES, TRIAL_EXCEPTION_CAUSES
from reef.core.evaluation.selection import (
    CandidateEvaluationPlugin,
    CandidateEvaluator,
    CandidateSelector,
    EvaluationResult,
    SelectionDecision,
    UpdateCandidate,
)

__all__ = [
    "ARTIFACT_KINDS",
    "CALLERS",
    "COLLECTION_AVERAGES",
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
    "EvaluationCall",
    "EvaluationCallSummary",
    "EvaluationCallTotals",
    "EvaluationCollection",
    "EvaluationResult",
    "EvaluationTrajectory",
    "PolicyEvaluation",
    "PolicyHarness",
    "PolicyModel",
    "RolloutRequest",
    "RolloutRunner",
    "SelectionDecision",
    "UpdateCandidate",
    "harness_item",
    "harness_item_config",
    "harness_item_env",
    "refuse_legacy_sandbox_key",
    "request_settings",
]

"""Candidate evaluation and the activation rules: contracts, built-ins, and plugin loading.

``Evaluation`` is the base class of a recipe's ``evaluation``: ``accepts(scores)`` decides whether Reef accepts a
version that training made, from the scores of the version (``VersionScores``). The activation rules and the
publication policies below are the subclasses that Reef has.

The harness training component (``reef.train.harness_backend.component.HarnessTrainingComponent``) builds a
publication policy from ``evolution.evaluation``, a :class:`CandidateEvaluationPlugin`. It runs the policy in each
job, between prepare and settle, to decide which candidate tree the search keeps. The activation rule decides whether an
artifact that training makes serves; ``activation`` holds the built-in rules
(``always``, ``never`` and ``evaluated``). The shared contracts live in
``reef.core.evaluation`` and ``reef.core.activation``. This package owns the
built-in evaluators, selectors and rules.

``harness`` measures harness candidates by running evaluation rollouts. It
holds ``HarnessCandidate``, its evaluator ``HarnessTaskEvaluator``, the
``TaskScorer`` contract that a deployment names, the history that is the
score cache, and the ``compare``, ``floor`` and ``none`` publication policies.
``service`` is the evaluation service: it runs the rollouts of an artifact
evaluation from the ``evaluations`` queue.
"""

from reef.core.activation import ActivationRule, MadeArtifact
from reef.core.evaluation import (
    CandidateEvaluationPlugin,
    CandidateEvaluator,
    CandidateSelector,
    Evaluation,
    EvaluationResult,
    SelectionDecision,
    UpdateCandidate,
    VersionScores,
)
from reef.evaluation.activation import AlwaysActivate, EvaluatedActivation, NeverActivate

__all__ = [
    "ActivationRule",
    "AlwaysActivate",
    "CandidateEvaluationPlugin",
    "CandidateEvaluator",
    "CandidateSelector",
    "EvaluatedActivation",
    "Evaluation",
    "EvaluationResult",
    "MadeArtifact",
    "NeverActivate",
    "SelectionDecision",
    "UpdateCandidate",
    "VersionScores",
]

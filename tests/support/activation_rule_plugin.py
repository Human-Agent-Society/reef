"""External-style activation rules and lookalikes used by the plugin seam tests."""

from __future__ import annotations

from reef.core.evaluation.selection import CandidateEvaluator, EvaluationResult, UpdateCandidate
from reef.plugins.activation import ActivationRule, MadeArtifact, PolicyEvaluation
from reef.protocol.evaluation.selection import VersionScores


class ComponentRule(ActivationRule):
    """Activates the artifacts of the configured component only."""

    def __init__(self, component: str) -> None:
        self.component = component

    @classmethod
    def from_config(cls, config):
        return cls(str(config["component"]))

    def activates(self, made: MadeArtifact) -> bool:
        return made.component == self.component


class AcceptsOnlyRule(ActivationRule):
    """Reads scores and decides in ``accepts``, which control does not ask: its evaluations activate nothing."""

    sides = ("candidate",)

    def activates(self, made: MadeArtifact) -> bool:
        return False

    def accepts(self, scores: VersionScores) -> bool:
        return scores.mean_score is not None and scores.mean_score >= 0.5


class ScoredRule(AcceptsOnlyRule):
    """``AcceptsOnlyRule`` that gives its answer where control asks."""

    def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
        return self.accepts(VersionScores(candidate=evaluation.scores))


class EvaluatorOnly(CandidateEvaluator):
    def evaluate(self, candidate: UpdateCandidate) -> EvaluationResult:
        return EvaluationResult(evaluator="incomplete", evaluator_version="1", metrics={})


class DuckPlugin:
    def evaluate(self, candidate):
        raise AssertionError("a structural lookalike must be rejected before evaluation")

    def decide(self, candidate, evaluation):
        raise AssertionError("a structural lookalike must be rejected before selection")

    def activates(self, made):
        raise AssertionError("a structural lookalike must be rejected before activation")


class IncompleteRule(ActivationRule):
    pass


def plain_function(config):
    raise AssertionError("a function must not be invoked as a plugin")

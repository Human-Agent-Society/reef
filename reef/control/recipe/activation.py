"""The activation part of a scenario's recipe: whether an artifact serves, decided through events (RFC #1861).

Control gives ``ArtifactMade`` when training makes an artifact, and ``ArtifactEvaluated`` when an evaluation of an
artifact ends. ``ScenarioActivation`` answers each with ``Activate`` or ``KeepInactive``, as the scenario's
``ActivationRule`` decides, and control acts on the answer. So control calls no rule itself, and a recipe in another
process answers the same events.
"""

from __future__ import annotations

from reef.control.recipe.interface.decisions import Activate, KeepInactive
from reef.control.recipe.interface.events import ArtifactEvaluated, ArtifactMade
from reef.core.activation import ActivationRule
from reef.evaluation.activation import EvaluatedActivation


class ScenarioActivation:
    """Decides, for one scenario, whether an artifact serves.

    Values: ``rule`` is the scenario's activation rule. Operations: ``handle(event)`` is ``Activate`` of the event's
    artifact when the rule activates it, else ``KeepInactive``: for ``ArtifactMade``, ``rule.activates(made)``; for
    ``ArtifactEvaluated``, ``rule.activates_evaluated``, except that the evaluated activation compares the
    evaluation's mean score by its request's weighting (``event.mean_score``) with its threshold, and also requires
    its scored share. ``reads_scores()``
    is ``rule.reads_scores()``. Purpose: the scenario's committer and its evaluation results ask it, and the scenario
    replaces it when its activation setting changes.
    """

    def __init__(self, rule: ActivationRule) -> None:
        self.rule = rule

    def handle(self, event: ArtifactMade | ArtifactEvaluated) -> Activate | KeepInactive:
        rule = self.rule
        if isinstance(event, ArtifactMade):
            activates = rule.activates(event.made)
        elif type(rule) is EvaluatedActivation:
            # Plugin subclasses keep the plain evaluation; the built-in rule reads the weighted mean.
            activates = rule.meets_threshold(event.mean_score) and rule.has_scored_share(event.evaluation.scores)
        else:
            activates = rule.activates_evaluated(event.artifact_id, event.evaluation)
        return Activate(event.artifact_id) if activates else KeepInactive(event.artifact_id)

    def reads_scores(self) -> bool:
        """Whether the rule activates an artifact only after an evaluation of it."""
        return self.rule.reads_scores()


__all__ = ["ScenarioActivation"]

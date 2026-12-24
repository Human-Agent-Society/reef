"""The activation part of a scenario's recipe: whether an artifact serves, decided through events (RFC #1861).

Control gives ``ArtifactMade`` when training makes an artifact, and ``ArtifactEvaluated`` when an evaluation of an
artifact ends. ``ScenarioActivation`` answers each with ``Activate`` or ``KeepInactive``, as the scenario's
``ActivationRule`` decides, and control acts on the answer. So control calls no rule itself, and a recipe in another
process answers the same events.

The rule has no say in an artifact that a recipe round trained or imported. Such an artifact serves only when the round
is decided for it (``reef.control.recipe.rounds.loop``), or when a person activates it (RFC #2370).
"""

from __future__ import annotations

from reef.control.recipe.interface.decisions import Activate, KeepInactive
from reef.control.recipe.interface.events import ArtifactEvaluated, ArtifactMade
from reef.core.activation import ActivationRule
from reef.core.http.records import ROUND_REQUEST_PREFIX, ROUND_SOURCE_PREFIX
from reef.evaluation.activation import EvaluatedActivation


class ScenarioActivation:
    """Decides, for one scenario, whether an artifact serves.

    Values: ``rule`` is the scenario's activation rule. Operations: ``handle(event)`` is ``Activate`` of the event's
    artifact when the rule activates it, else ``KeepInactive``. An event whose ``request_id`` names a training request
    of a recipe round (``round_request_id``), or whose ``source_uri`` names an import of one, is always
    ``KeepInactive``, also after the round's run ended. Otherwise, for ``ArtifactMade``, ``rule.activates(made)``; for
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
        source_uri = event.source_uri if isinstance(event, ArtifactEvaluated) else None
        if (event.request_id or "").startswith(ROUND_REQUEST_PREFIX) or (source_uri or "").startswith(
            ROUND_SOURCE_PREFIX
        ):
            activates = False
        elif isinstance(event, ArtifactMade):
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

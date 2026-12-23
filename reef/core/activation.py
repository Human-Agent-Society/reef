"""The activation rule: whether Reef activates an artifact that training made (RFC #965).

Training makes artifacts and never activates one. A scenario's ``ActivationRule`` decides for each new
artifact: activate it at once, after its evaluation, or never. The committer asks the rule when a training step
publishes an artifact, and the training record keeps the result (``CommitRecord.activated``). The artifact
evaluation service asks the rule when an evaluation of an artifact finishes. The rule is not asked about an artifact
that a recipe round trained: the round decides (``reef.control.recipe.activation``). A deployment names the rule in its
``activation`` section, and a scenario can select a built-in rule for itself (``ScenarioSettings.activation``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.plugins import ConfiguredPlugin
from reef.protocol.evaluation.selection import Evaluation, VersionScores


@dataclass(frozen=True)
class MadeArtifact:
    """An artifact that a training step makes, as the activation rule sees it.

    Values: ``component`` is the non-empty name of the component whose trainer makes it, or None for the one
    trainer of a scenario that serves no component. ``changed_kinds`` holds the harness node kinds that
    the artifact changes from the tree it was trained from, and is empty for weights. Purpose: the committer
    makes it when a training step publishes an artifact, and the scenario's ``ActivationRule`` reads it.
    """

    component: str | None
    changed_kinds: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("a made artifact's component is None or a non-empty name")
        if not isinstance(self.changed_kinds, frozenset) or any(
            not isinstance(kind, str) or not kind for kind in self.changed_kinds
        ):
            raise ValueError("a made artifact's changed_kinds is a frozenset of non-empty kind names")

    def to_json(self) -> dict[str, Any]:
        """This value as a JSON object, which ``from_json`` reads back. ``changed_kinds`` is sorted."""
        return {"component": self.component, "changed_kinds": sorted(self.changed_kinds)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> MadeArtifact:
        """The value that ``to_json`` wrote. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed value."""
        return cls(value["component"], frozenset(value["changed_kinds"]))


class ActivationRule(ConfiguredPlugin, Evaluation, ABC):
    """Decides whether Reef activates an artifact that training made. It is the ``Evaluation`` that Reef asks for a
    weight recipe, and the rule that a deployment names in its ``activation`` section.

    Operations: ``activates(made)`` is true when Reef activates ``made`` as soon as a training step publishes it.
    ``activates_evaluated(artifact_id, evaluation)`` is true when Reef activates the artifact ``artifact_id``
    once ``evaluation``, an evaluation of it, finished; the default is false. Both decide from their arguments
    alone. Purpose: the scenario's committer and the artifact evaluation service ask the rule of the scenario's
    recipe, and activate the artifact when it says so. Reef builds the rule from the config of the ``activation``
    section with the class method ``from_config(config)``; the inherited one takes no config.
    ``reads_scores()`` is true for a rule that activates an artifact only after its evaluation. Such a rule overrides
    ``activates_evaluated``: with the default it could never activate an artifact, and Reef refuses to mount it.
    ``accepts(scores)``, the method of ``Evaluation``, answers as ``activates`` does for a version without scores,
    and false for a version with scores; a rule that reads scores overrides it.
    """

    sides: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def activates(self, made: MadeArtifact) -> bool:
        """Whether Reef activates ``made`` as soon as a training step publishes it."""

    def activates_evaluated(self, artifact_id: str, evaluation: PolicyEvaluation) -> bool:
        """Whether Reef activates ``artifact_id`` once ``evaluation`` of it finished."""
        return False

    def reads_scores(self) -> bool:
        """Whether the rule activates an artifact only after an evaluation of it: it names a side in ``sides``."""
        return bool(self.sides)

    def accepts(self, scores: VersionScores) -> bool:
        return scores.candidate is None and self.activates(MadeArtifact(None))


__all__ = ["ActivationRule", "MadeArtifact"]

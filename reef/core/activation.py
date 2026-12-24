"""The activation rule: whether Reef activates an artifact that training made (RFC #965).

Training makes artifacts and never activates one. A scenario's ``ActivationRule`` decides for each new
artifact: activate it at once, after its evaluation, or never. The committer asks the rule when a training step
publishes an artifact, and the training record keeps the result (``CommitRecord.activated``). The artifact
evaluation service asks the rule when an evaluation of an artifact finishes. The rule is not asked about an artifact
that a recipe round trained: the round decides (``reef.control.recipe.activation``). A deployment names the rule in its
``activation`` section, and a scenario can select a built-in rule for itself (``ScenarioSettings.activation``).

Control states what happened to an artifact as ``ArtifactMade`` or ``ArtifactEvaluated``, and
``reef.control.recipe.activation.ScenarioActivation`` answers with ``Activate`` or ``KeepInactive``.
"""

from __future__ import annotations

import math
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


@dataclass(frozen=True)
class ArtifactMade:
    """Training made an artifact: ``artifact_id`` is the non-empty ID by which control names it while it decides, and
    ``made`` what changed (``MadeArtifact``). Control decides before it publishes the artifact, so for a training
    step's artifact the ID names the commit (``<scenario>:commit:<number>``). ``request_id`` is the non-empty ID of
    the training request whose job made the artifact, or None for an automatic job. ``to_json`` is the event as a JSON
    object with its ``kind``. Purpose: the scenario's committer gives it to ``ScenarioActivation.handle``."""

    kind: ClassVar[str] = "artifact_made"
    artifact_id: str
    made: MadeArtifact
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")
        if self.request_id is not None and (not isinstance(self.request_id, str) or not self.request_id):
            raise ValueError("request_id is a non-empty string or None")

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "artifact_id": self.artifact_id,
            "made": self.made.to_json(),
            "request_id": self.request_id,
        }


@dataclass(frozen=True)
class ArtifactEvaluated:
    """An evaluation of an artifact finished: ``artifact_id`` is its non-empty ID, ``evaluation`` its scores, and
    ``mean_score`` the evaluation's mean score by its request's weighting (a collection weights its benchmarks), a
    finite number, or None when no rollout has a score. ``request_id`` is the non-empty ID of the training request whose
    job made the artifact, or None for an artifact of an automatic job or of no job. ``source_uri`` is the non-empty
    URI from which the artifact was imported, or None for an artifact of no import. ``to_json`` is the event as a JSON
    object with its ``kind``. Purpose: the evaluation results give it to ``ScenarioActivation.handle``."""

    kind: ClassVar[str] = "artifact_evaluated"
    artifact_id: str
    evaluation: PolicyEvaluation
    mean_score: float | None = None
    request_id: str | None = None
    source_uri: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")
        for name, value in (("request_id", self.request_id), ("source_uri", self.source_uri)):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} is a non-empty string or None")
        score = self.mean_score
        if score is not None and (
            isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        ):
            raise ValueError("mean_score is a finite number or None")

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "artifact_id": self.artifact_id,
            "evaluation": self.evaluation.to_json(),
            "mean_score": self.mean_score,
            "request_id": self.request_id,
            "source_uri": self.source_uri,
        }


@dataclass(frozen=True)
class Activate:
    """The artifact ``artifact_id``, a non-empty ID, serves. ``to_json`` is the decision as a JSON object with its
    ``kind``. Purpose: ``ScenarioActivation.handle`` answers with it, and control then activates the artifact."""

    kind: ClassVar[str] = "activate"
    artifact_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "artifact_id": self.artifact_id}


@dataclass(frozen=True)
class KeepInactive:
    """The artifact ``artifact_id``, a non-empty ID, does not serve. ``to_json`` is the decision as a JSON object with
    its ``kind``. Purpose: ``ScenarioActivation.handle`` answers with it, and the active artifact stays."""

    kind: ClassVar[str] = "keep_inactive"
    artifact_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not self.artifact_id:
            raise ValueError("artifact_id is a non-empty string")

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "artifact_id": self.artifact_id}


class ActivationRule(ConfiguredPlugin, Evaluation, ABC):
    """Decides whether Reef activates an artifact that training made.

    Operations: ``activates(made)`` is true when Reef activates ``made`` as soon as a training step publishes it.
    ``activates_evaluated(artifact_id, evaluation)`` is true when Reef activates the artifact ``artifact_id``
    once ``evaluation``, an evaluation of it, finished; the default is false. Both decide from their arguments
    alone. Purpose: the scenario's committer and the artifact evaluation service ask the rule of the scenario's
    recipe, and activate the artifact when it says so. Reef builds the rule from the config of the ``activation``
    section with the class method ``from_config(config)``; the inherited one takes no config.
    ``reads_scores()`` is true for a rule that activates an artifact only after its evaluation. Such a rule overrides
    ``activates_evaluated``: the default uses no score, and Reef refuses to mount a rule that keeps it.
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


__all__ = ["Activate", "ActivationRule", "ArtifactEvaluated", "ArtifactMade", "KeepInactive", "MadeArtifact"]

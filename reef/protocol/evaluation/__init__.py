"""Policy values, per-rollout scores and legacy fields shared by Control and Evaluation.

The requests, collection, calls and scores modules define client inputs and results.
The queue contracts live in ``reef.protocol.evaluation.queues``. Prepared
image descriptors and harness trees can be read without a sandbox or agent.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, get_args

#: The kind of an artifact. A ``harness`` is a whole agent harness that Reef runs as it is, such as a Harbor agent
#: or an adapter's binary. A ``harness_plugin`` installs into a base harness, such as an evolved tree, a skill
#: tree, or request defaults. A ``model`` is a whole model, such as a provider's model or full weights. A ``model_adapter`` is a LoRA
#: adapter on a base model.
ArtifactKind = Literal["harness", "harness_plugin", "model", "model_adapter"]


ARTIFACT_KINDS: tuple[ArtifactKind, ...] = get_args(ArtifactKind)


@dataclass(frozen=True)
class PolicyHarness:
    """The harness side of a policy: a base harness, with the plugin that installs into it.

    Values: ``base`` is the non-empty name of the base harness: an adapter name, such as ``pi`` or ``native``, or a
    Harbor agent name, such as ``terminus-2``. ``plugin`` maps each relative path of the plugin's files to the
    file's text. An empty ``plugin`` runs the base harness as it is.
    Purpose: a ``RolloutRequest`` names the harness of its rollout, and a ``RolloutRunner`` runs it.
    ``kind`` is ``harness_plugin`` when ``plugin`` has files, else ``harness``.
    """

    base: str
    plugin: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.base, str) or not self.base:
            raise ValueError("a policy harness names its base harness")
        if not isinstance(self.plugin, Mapping) or any(
            not isinstance(path, str) or not path or not isinstance(text, str) for path, text in self.plugin.items()
        ):
            raise ValueError("a policy harness plugin maps non-empty file paths to text")
        object.__setattr__(self, "plugin", MappingProxyType(dict(self.plugin)))

    @property
    def kind(self) -> ArtifactKind:
        return "harness_plugin" if self.plugin else "harness"

    def to_json(self) -> dict[str, Any]:
        return {"base": self.base, "plugin": dict(self.plugin)}

    @classmethod
    def from_json(cls, value: object) -> PolicyHarness:
        """The harness that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if not isinstance(value, Mapping) or set(value) != {"base", "plugin"}:
            raise ValueError("a policy harness is an object of base and plugin")
        return cls(value["base"], value["plugin"])


@dataclass(frozen=True)
class PolicyModel:
    """The model side of a policy: a model, with at most one LoRA adapter on it.

    Values: ``name`` is the non-empty name that an endpoint serves the model under: a provider's model name, or the
    name that a deployment serves its weights under. ``adapter`` is None, or the non-empty location of a LoRA
    adapter on that model, such as a Tinker sampler path.
    Purpose: a ``RolloutRequest`` names the model of its rollout, and a ``RolloutRunner`` serves it.
    ``kind`` is ``model_adapter`` when ``adapter`` is set, else ``model``.
    """

    name: str
    adapter: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a policy model names the model")
        if self.adapter is not None and (not isinstance(self.adapter, str) or not self.adapter):
            raise ValueError("a policy model adapter is None or a non-empty location")

    @property
    def kind(self) -> ArtifactKind:
        return "model" if self.adapter is None else "model_adapter"

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "adapter": self.adapter}

    @classmethod
    def from_json(cls, value: object) -> PolicyModel:
        """The model that ``to_json`` gave; raise ``ValueError`` for any other value."""
        if not isinstance(value, Mapping) or set(value) != {"name", "adapter"}:
            raise ValueError("a policy model is an object of name and adapter")
        return cls(value["name"], value["adapter"])


#: The JSON value of a failed rollout's score (``RolloutScore.to_json``).
FAILED = "failed"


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


@dataclass(frozen=True)
class RolloutScore:
    """The score of one rollout: one run of a task under one policy in one environment.

    Values: ``value`` is a finite number when the rollout ran: the scorer's value, or 0 when the policy gave no
    answer. ``value`` is None when the rollout failed: the environment could not run it, so the policy did not
    cause the result. Purpose: a rollout runner makes it; publication policies and sample assembly read it
    through ``RolloutScores``.
    """

    value: float | None

    def __post_init__(self) -> None:
        value = self.value
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("a rollout score is a finite number, or None for a failed rollout")
        object.__setattr__(self, "value", float(value))

    @classmethod
    def scored(cls, value: float) -> RolloutScore:
        """The score of a rollout that ran; ``ValueError`` unless ``value`` is a finite number."""
        if value is None:
            raise ValueError("a scored rollout has a finite value")
        return cls(value)

    @classmethod
    def failed(cls) -> RolloutScore:
        return cls(None)

    @property
    def is_failed(self) -> bool:
        return self.value is None

    def to_json(self) -> float | str:
        """The value, or ``FAILED`` for a failed rollout."""
        return FAILED if self.value is None else self.value

    @classmethod
    def from_json(cls, value: object) -> RolloutScore:
        """Read ``to_json``'s value; ``ValueError`` for another value."""
        if value == FAILED:
            return cls.failed()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"a rollout score is a number or {FAILED!r}, not {value!r}")
        return cls.scored(value)


#: The name that an evaluation's ``sandbox`` had before the deployment's ``sandbox`` section. A stored request or
#: stored settings, and a queued rollout, can still hold it: each reads it as ``sandbox``. A client's request that names
#: it is refused (``refuse_legacy_sandbox_key``).
LEGACY_SANDBOX_KEY = "environment"

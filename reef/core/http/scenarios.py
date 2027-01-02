"""Scenario, traffic and artifact requests shared by Control and inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from reef.core.snapshot import RootSource
from reef.core.values import check_no_nul
from reef.core.work.data import check_owner
from reef.protocol.base import ReefError

#: The number of buckets for conversations. A weight is a number of buckets.
BUCKET_COUNT = 100
#: The keys of an update that change a scenario's stored settings. The update stores them in one write, and the ETag
#: of the settings covers them.
UPDATED_SETTINGS = ("artifact_evaluation", "activation", "serving_config")


@dataclass(frozen=True)
class TrafficWeights:
    """The number of buckets that each artifact of one scenario's traffic split gets.

    Values: ``by_artifact`` maps an artifact ID, a non-empty string, to an integer from 0 to ``BUCKET_COUNT``. It is
    empty, which means no split, or its values sum to ``BUCKET_COUNT``. Construction checks these conditions.

    Purpose: ``from_json`` makes it from a client's value, and the replica makes it from a stored value. ``is_split`` is
    true exactly when ``by_artifact`` is not empty. For a split, ``artifact_for`` gives the artifact of a bucket from 0
    to ``BUCKET_COUNT`` - 1. Artifact IDs in sorted order get consecutive buckets. So a changed weight moves only the
    buckets that go to another artifact.
    """

    by_artifact: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for artifact_id, weight in self.by_artifact.items():
            if not isinstance(artifact_id, str) or not artifact_id:
                raise ValueError("a traffic weight must name an artifact ID")
            if type(weight) is not int or not 0 <= weight <= BUCKET_COUNT:
                raise ValueError(f"the traffic weight of {artifact_id!r} must be an integer from 0 to {BUCKET_COUNT}")
        if self.by_artifact and sum(self.by_artifact.values()) != BUCKET_COUNT:
            raise ValueError(f"the traffic weights must sum to {BUCKET_COUNT}")

    @classmethod
    def from_json(cls, value: object) -> TrafficWeights:
        """The weights of ``value``: a mapping, or None for no split. Raise ``ValueError`` for any other value."""
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("the traffic weights must map each artifact ID to its weight")
        return cls(dict(value))

    @property
    def is_split(self) -> bool:
        return bool(self.by_artifact)

    def artifact_for(self, bucket: int) -> str:
        buckets = [
            artifact_id for artifact_id in sorted(self.by_artifact) for _ in range(self.by_artifact[artifact_id])
        ]
        return buckets[bucket]


class ScenarioRequestError(ReefError, ValueError):
    """Malformed creation fields that Control reports directly as a bad request."""


def creation_fields(payload: Mapping[str, object]) -> tuple[str, str | None, str | None, str | None, bool, str | None]:
    """Validate the creation body and return name, owner, artifact, component, serving flag and model.

    The service separately checks authorization, the ``activation`` rule and the ``recipe_run`` to start.
    """
    unknown = sorted(
        set(payload) - {"name", "owner", "artifact_id", "component", "serves", "activation", "recipe_run", "model"}
    )
    if unknown:
        raise ScenarioRequestError(
            f"unknown keys {unknown}: a scenario is created from name, owner, artifact_id, component, "
            "serves, activation, recipe_run and model; artifact_id names the artifact item of the owner that a new "
            "scenario starts from, and model the model that it serves"
        )
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ScenarioRequestError("name must be a non-empty string")
    name = name.strip()
    check_no_nul(name, "name")
    owner = payload.get("owner")
    if owner is not None:
        owner = check_owner(owner)
    artifact_id, component = payload.get("artifact_id"), payload.get("component")
    for key, value in (("artifact_id", artifact_id), ("component", component)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ScenarioRequestError(f"{key} must be a non-empty string")
    serves = payload.get("serves", True)
    if not isinstance(serves, bool):
        raise ScenarioRequestError("serves must be a boolean: false creates a scenario that serves nothing")
    if component is not None and artifact_id is None:
        raise ScenarioRequestError("component names where artifact_id lands: give artifact_id too")
    model = payload.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ScenarioRequestError("model must be a non-empty string")
    if model is not None and artifact_id is not None:
        raise ScenarioRequestError("a scenario starts from artifact_id or from model, not both")
    return name, owner, cast(str | None, artifact_id), cast(str | None, component), serves, model


def scenario_response(
    name: str, owner: str | None, components: dict[str, str], start: RootSource
) -> dict[str, object]:
    """The answer of a creation. ``start`` is what the scenario was created from, so a client whose first answer was
    lost can check it. The legacy artifact ID is there only for a single component."""
    answer: dict[str, object] = {
        "scenario": name,
        "owner": owner,
        "components": components,
        "start": start.to_dict(),
    }
    if len(components) == 1:
        answer["artifact_id"] = next(iter(components.values()))
    return answer


def check_update(payload: Mapping[str, object]) -> None:
    """Reject an empty body and unknown keys."""
    if not payload or set(payload) - {*UPDATED_SETTINGS, "served", "component"}:
        raise ValueError("expected artifact_evaluation, activation, serving_config or served settings")


def update_component(payload: Mapping[str, object]) -> str | None:
    """Read an optional component name after the service has admitted the update."""
    component = payload.get("component")
    if "component" in payload and ("served" not in payload or not isinstance(component, str) or not component):
        raise ValueError("component is the non-empty name of the component whose served artifacts change")
    return cast(str | None, component)


def artifact_selection(payload: Mapping[str, object]) -> tuple[str, str | None]:
    """Read the artifact and optional target component for training."""
    artifact_id = payload.get("artifact_id")
    component = payload.get("component")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        raise ValueError("artifact_id must be a non-empty string")
    if component is not None and (not isinstance(component, str) or not component.strip()):
        raise ValueError("component must be a non-empty string")
    return artifact_id.strip(), None if component is None else component.strip()


def restore_commit(payload: Mapping[str, object]) -> int:
    """Read the single nonnegative commit number for a restore."""
    if set(payload) != {"commit_number"}:
        raise ValueError("restore takes one commit_number naming the scenario selection to restore")
    commit_number = payload["commit_number"]
    if not isinstance(commit_number, int) or isinstance(commit_number, bool) or commit_number < 0:
        raise ValueError("restore commit_number must be a non-negative integer")
    return commit_number


def artifact_import(payload: Mapping[str, object]) -> tuple[str, str]:
    """Read one source URI or item ID. Only a URI has surrounding spaces removed."""
    refused = ValueError('an import is the object {"source": "<uri>"} or {"item": "<artifact item ID>"}')
    if set(payload) == {"source"}:
        key = "source"
    elif set(payload) == {"item"}:
        key = "item"
    else:
        raise refused
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise refused
    return key, value.strip() if key == "source" else value

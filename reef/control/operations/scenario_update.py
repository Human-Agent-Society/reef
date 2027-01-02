"""The update of a scenario's settings and served artifacts: every check first, then the writes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.artifact_evaluations import ArtifactEvaluations
from reef.core.errors import RequestStatusError
from reef.core.http.scenarios import UPDATED_SETTINGS, TrafficWeights
from reef.protocol.base import canonical_json

#: The fields of the settings document that an update can change.
UPDATED_FIELDS = (*UPDATED_SETTINGS, "serves", "served")


class ScenarioChangedError(RequestStatusError):
    """A scenario's settings no longer have the ETag that the caller read (HTTP 412).

    Its code is ``precondition_failed``, and it is not retryable: the caller reads the settings again before it sends
    another update.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, code="precondition_failed", status=412, retryable=False)


def settings_digest(settings: Mapping[str, Any]) -> str:
    """The SHA-256, as 64 hex digits, of what an update can change in ``settings``, the document of
    ``DispatcherSettings.scenario_settings``. The same values always have the same digest, also after a restart."""
    return hashlib.sha256(canonical_json({key: settings[key] for key in UPDATED_FIELDS}).encode()).hexdigest()


def update_scenario(
    dispatcher: Dispatcher,
    evaluations: ArtifactEvaluations,
    scenario: str,
    changes: Mapping[str, object],
    component: str | None = None,
    *,
    expected_digest: str | None = None,
) -> dict[str, object]:
    """Change the settings of ``scenario`` and what it serves, and return each changed value.

    ``changes`` holds one or more of ``UPDATED_SETTINGS`` and ``served``, the traffic weights of ``component``. With
    ``expected_digest``, raise ``ScenarioChangedError`` unless it is the present ``settings_digest``. A refused update
    changes nothing: every check precedes the first write.

    The settings are in the scenario store and the traffic split is in the coordination store, so there are two
    writes: the settings, then what the scenario serves. When the process stops in between, or a training result
    starts to wait for its commit there (``CommitPendingError``), the settings stay changed, and the same update again
    completes it.
    """
    settings = {key: changes[key] for key in UPDATED_SETTINGS if key in changes}
    served: Mapping[str, int] | None = None
    if "served" in changes:
        if not isinstance(changes["served"], dict):
            raise ValueError("served must map artifact IDs to weights that sum to 100, or be empty")
        served = TrafficWeights.from_json(changes["served"]).by_artifact
    with dispatcher.lifecycle.access.locked(scenario) as current:
        # Every training commit, activation and settings change holds the scenario's lock too, so nothing changes between
        # the checks and the writes. Selecting an artifact also waits for the operation lock, which the preparation of a
        # training step can hold for long: take it before the checks, so that this wait is not between the two writes.
        selects = bool(served) or (served is not None and bool(current.artifact_catalog.served_beside()))
        with current.commits.lock if selects else nullcontext():
            if expected_digest is not None:
                digest = settings_digest(dispatcher.settings.scenario_settings(scenario))
                if digest != expected_digest:
                    raise ScenarioChangedError(
                        f"scenario {scenario!r} changed since its settings were read: read them again"
                    )
            if served is not None:
                dispatcher.serving.check_served(
                    current, served, component, sets_serving_config="serving_config" in settings
                )
            result: dict[str, object] = {"scenario": scenario}
            if settings:
                result.update(evaluations.configure(scenario, settings))
            if served is not None:
                result.update(dispatcher.serving.set_served(scenario, served, component))
            return result


__all__ = ["ScenarioChangedError", "settings_digest", "update_scenario"]

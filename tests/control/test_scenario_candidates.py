"""``ScenarioCandidates`` reads a scenario under its lock, and makes its artifacts local without the lock."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from reef.control.candidates import ScenarioCandidates


@pytest.mark.unit
def test_a_candidate_is_made_local_after_the_scenario_lock_is_released() -> None:
    lock_held = False

    def materialize() -> str:
        assert not lock_held, "a download holds up every other use of the scenario"
        return "materialized"

    def resolve_artifact(artifact_id: str, component: str | None) -> tuple[SimpleNamespace, str]:
        assert lock_held
        return SimpleNamespace(component=component), artifact_id

    @contextmanager
    def locked(scenario: str) -> Iterator[SimpleNamespace]:
        nonlocal lock_held
        lock_held = True
        artifacts = {("w1", "weights"): SimpleNamespace(materialize=materialize)}
        components = SimpleNamespace(component_artifact=lambda snapshot, name: artifacts[snapshot, name])
        try:
            yield SimpleNamespace(runtime="runtime", components=components, resolve_artifact=resolve_artifact)
        finally:
            lock_held = False

    candidates = ScenarioCandidates(SimpleNamespace(locked=locked), None, None)
    assert candidates.candidate("agent", "w1", "weights") == ("runtime", "materialized")

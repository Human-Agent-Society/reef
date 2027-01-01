"""On restart each loaded harness gets a wake for the work that was already filed."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.core.errors import ScenarioCapacityFullError


# Fixes: 4a7fc7a6d
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["loaded", "gone", "error"]), st.booleans()), max_size=10))
@example([("gone", True), ("loaded", False), ("error", True), ("loaded", True)])
def test_preload_retries_only_deferred_names_and_never_recreates_deleted_scenarios(
    outcomes: list[tuple[str, bool]],
) -> None:
    lifecycle = DispatcherLifecycle(
        Mock(),
        queue=Mock(),
        served_models=Mock(),
        data_store=None,
        admission=None,
        allow_implicit_creation=True,
        work_retention_seconds=3600,
        runs_control=True,
    )
    lifecycle.registry = registry = Mock()
    lifecycle.local_workers = workers = Mock()
    workers.closed.is_set.return_value = workers.closed.wait.return_value = False
    rows = [(f"agents-{i}", state, deferred) for i, (state, deferred) in enumerate([*outcomes, ("loaded", False)])]
    delayed = [row for row in rows if row[2]]
    completed = sorted(rows, key=lambda row: row[2])

    def load(name: str, *, allow_implicit_creation: bool | None):
        state, deferred = rows[int(name.split("-")[1])][1:]
        if deferred and allow_implicit_creation is None:
            raise ScenarioCapacityFullError("full")
        if state == "error":
            raise ValueError("unavailable")
        return SimpleNamespace(name=name) if state == "loaded" else None

    registry.get_or_create.side_effect = load
    lifecycle.preload_scenarios(tuple(name for name, _, _ in rows))
    assert registry.get_or_create.call_args_list == [
        call(name, allow_implicit_creation=None) for name, _, _ in rows
    ] + [call(name, allow_implicit_creation=False) for name, _, _ in delayed]
    assert workers.wake.call_args_list == [
        call(SimpleNamespace(name=name)) for name, state, _ in completed if state == "loaded"
    ]
    assert registry.record_preload_error.call_args_list == [
        call(name, "ValueError: unavailable") for name, state, _ in completed if state == "error"
    ]
    assert workers.closed.wait.call_count == bool(delayed)
    assert lifecycle.next_preload_scenario() is None

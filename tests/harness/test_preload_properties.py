"""On restart each loaded harness gets a wake for the work that was already filed."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.core.errors import ScenarioCapacityFullError


def new_lifecycle() -> DispatcherLifecycle:
    return DispatcherLifecycle(
        Mock(),
        queue=Mock(),
        served_models=Mock(),
        data_store=None,
        admission=None,
        allow_implicit_creation=True,
        work_retention_seconds=3600,
        runs_control=True,
    )


# Fixes: 4a7fc7a6d
@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["loaded", "gone"]), st.booleans()), max_size=10))
@example([("gone", True), ("loaded", False), ("loaded", True)])
def test_preload_retries_only_deferred_names_and_never_recreates_deleted_scenarios(
    outcomes: list[tuple[str, bool]],
) -> None:
    lifecycle = new_lifecycle()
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
        return SimpleNamespace(name=name) if state == "loaded" else None

    registry.get_or_create.side_effect = load
    lifecycle.preload_scenarios(tuple(name for name, _, _ in rows))
    assert registry.get_or_create.call_args_list == [
        call(name, allow_implicit_creation=None) for name, _, _ in rows
    ] + [call(name, allow_implicit_creation=False) for name, _, _ in delayed]
    assert workers.wake.call_args_list == [
        call(SimpleNamespace(name=name)) for name, state, _ in completed if state == "loaded"
    ]
    registry.record_preload_error.assert_not_called()
    assert workers.closed.wait.call_count == bool(delayed)
    assert lifecycle.next_preload_scenario() is None


@pytest.mark.property
@settings(deadline=None)
@given(
    st.lists(
        st.tuples(
            st.lists(st.sampled_from(["full", "lost", "broken"]), max_size=4), st.sampled_from(["loaded", "gone"])
        ),
        max_size=6,
    )
)
@example([(["lost"], "loaded")])
@example([(["full", "broken", "lost"], "gone"), ([], "loaded")])
def test_preload_tries_each_scenario_until_it_loads_or_is_gone(outcomes: list[tuple[list[str], str]]) -> None:
    lifecycle = new_lifecycle()
    registry = lifecycle.registry
    workers = lifecycle.local_workers = Mock()
    workers.closed.is_set.return_value = False
    failures = {f"agents-{i}": list(failed) for i, (failed, _) in enumerate(outcomes)}
    last_error: dict[str, str] = {}
    calls: list[str] = []

    def load(name: str, *, allow_implicit_creation: bool | None):
        calls.append(name)
        if failures[name]:
            failure = failures[name].pop(0)
            if failure == "full":
                raise ScenarioCapacityFullError("full")
            last_error[name] = f"{'OSError' if failure == 'lost' else 'ValueError'}: {failure}"
            raise (OSError if failure == "lost" else ValueError)(failure)
        last_error.pop(name, None)
        return SimpleNamespace(name=name) if outcomes[int(name.split("-")[1])][1] == "loaded" else None

    def wait(seconds: float) -> bool:
        # Between two tries, the status names the last error of exactly the scenarios that still fail.
        assert registry.preload_errors == last_error
        return False

    workers.closed.wait.side_effect = wait
    with patch.object(registry, "get_or_create", side_effect=load):
        lifecycle.preload_scenarios(tuple(failures))
    assert sorted(calls) == sorted(name for i, name in enumerate(failures) for _ in range(len(outcomes[i][0]) + 1))
    assert not registry.preload_errors and not any(failures.values())
    assert {made.args[0].name for made in workers.wake.call_args_list} == {
        f"agents-{i}" for i, (_, state) in enumerate(outcomes) if state == "loaded"
    }

"""On restart each loaded harness gets a wake for the work that was already filed."""

from collections import deque
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.control.dispatcher_lifecycle import DispatcherLifecycle


# Fixes: 4a7fc7a6d
@pytest.mark.unit
@given(st.lists(st.sampled_from(["loaded", "gone", "error"]), max_size=10))
def test_preload_wakes_all_recovered_scenarios_without_new_input(outcomes: list[str]) -> None:
    names = tuple(f"agents-{i}" for i in range(len(outcomes) + 1))
    states = [*outcomes, "loaded"]
    loaded = {name: SimpleNamespace(name=name) for name, state in zip(names, states, strict=True) if state == "loaded"}
    lifecycle = object.__new__(DispatcherLifecycle)
    lifecycle.registry = Mock()
    lifecycle.local_workers = Mock()
    lifecycle.local_workers.closed.is_set.return_value = False
    lifecycle.preload_lock = Lock()
    lifecycle.preload_pending = deque()
    lifecycle.preload_pending_set = set()
    lifecycle.preload_deferred_set = set()
    lifecycle.preload_priority = deque()
    lifecycle.preload_priority_set = set()
    lifecycle.preload_in_flight = None
    lifecycle.registry.get_or_create.side_effect = [
        ValueError("unavailable") if state == "error" else loaded.get(name)
        for name, state in zip(names, states, strict=True)
    ]
    lifecycle.preload_scenarios(names)
    assert lifecycle.local_workers.wake.call_args_list == [call(current) for current in loaded.values()]
    assert lifecycle.registry.record_preload_error.call_args_list == [
        call(name, "ValueError: unavailable") for name, state in zip(names, states, strict=True) if state == "error"
    ]

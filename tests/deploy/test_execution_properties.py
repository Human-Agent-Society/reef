"""Process launch validation against independent command and dependency models."""

import math
import os
import shlex
import sys
from graphlib import CycleError, TopologicalSorter
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.loading import interpolate_environment
from reef.core.errors import DeployConfigError
from reef.deploy.execution import validate_processes
from reef.deploy.process import _command_argv


def worker(name, **changes):
    return {"name": name, "command": ["python", "-m", "service"], "executor": "uni", **changes}


# Fixes: bc085e5be
@pytest.mark.property
@settings(max_examples=55, deadline=None)
@given(names=st.lists(st.sampled_from(["a", "B", "beta_1", "beta-1", "1", "A"]), min_size=1, max_size=9))
@example(names=["B", "a", "a", "B"])
def test_duplicate_names_are_reported_once_and_otherwise_preserve_order(names):
    """Name collisions are reported together, sorted, regardless of their positions."""
    duplicate = sorted({name for name in names if names.count(name) > 1})
    config = {"processes": [worker(name) for name in names]}
    # Repair the stack by retaining the first declaration of each name.
    repaired = {"processes": [worker(name) for name in dict.fromkeys(names)]}
    assert [p["name"] for p in validate_processes(repaired, "test.yaml")] == list(dict.fromkeys(names))
    if duplicate:
        with pytest.raises(DeployConfigError) as caught:
            validate_processes(config, "test.yaml")
        assert str(caught.value).endswith("duplicated: " + ", ".join(duplicate))


# Fixes: bc085e5be, dfd679207
@pytest.mark.property
@given(
    index=st.integers(0, 5),
    command=st.one_of(
        st.none(),
        st.integers(),
        st.text(" \t\n"),
        st.lists(st.integers()),
        st.just(["", "x"]),
        st.integers().map(lambda i: ["python", i]),
    ),
)
def test_one_malformed_command_is_enough_to_reject_a_stack(index, command):
    """Report the offending service even when later commands are well formed."""
    processes = [worker(str(i)) for i in range(6)]
    assert validate_processes({"processes": processes}, "test.yaml") == processes
    processes[index]["command"] = command
    with pytest.raises(DeployConfigError) as caught:
        validate_processes({"processes": processes}, "test.yaml")
    assert f"processes[{index}]" in str(caught.value)
    assert "command" in str(caught.value)


# Fixes: bc085e5be
@pytest.mark.property
@settings(max_examples=70, deadline=None)
@given(
    st.integers(1, 7).flatmap(lambda n: st.lists(st.lists(st.integers(0, n - 1), max_size=3), min_size=n, max_size=n))
)
@example([[1], [0]])
def test_validation_agrees_with_graphlib_and_orders_all_dependencies(edges):
    """Every prerequisite appears before its consumers and each process starts once."""
    graph = {str(i): list(map(str, targets)) for i, targets in enumerate(edges)}
    names = list(graph)
    config = {"processes": [worker(name, depends_on=dependencies) for name, dependencies in graph.items()]}
    try:
        list(TopologicalSorter(graph).static_order())
    except CycleError:
        with pytest.raises(DeployConfigError, match="cycle"):
            validate_processes(config, "test.yaml")
        return
    result = validate_processes(config, "test.yaml")
    order = [p["name"] for p in result]
    assert sorted(order) == names
    for name, dependencies in graph.items():
        assert all(order.index(dep) < order.index(name) for dep in dependencies)
    assert validate_processes({"processes": result}, "test.yaml") == result


# Fixes: fec76a623, 42859f141
@pytest.mark.property
@settings(max_examples=65, deadline=None)
@given(value=st.floats(), as_string=st.booleans(), inherited=st.booleans())
@example(value=float("inf"), as_string=False, inherited=False)
@example(value=float("-inf"), as_string=True, inherited=True)
@example(value=float("nan"), as_string=True, inherited=False)
@example(value=float("inf"), as_string=True, inherited=False)
@example(value=float("-inf"), as_string=False, inherited=False)
@example(value=float("nan"), as_string=False, inherited=False)
@example(value=0.0, as_string=False, inherited=True)
def test_ready_timeout_must_be_positive_and_finite(value, as_string, inherited):
    """The same bound applies to an inherited timeout and a per-service one."""
    process = worker("worker")
    config = {"processes": [process]}
    target = config if inherited else process
    target["ready_timeout"] = str(value) if as_string else value
    if math.isfinite(value) and value > 0:
        assert validate_processes(config, "test.yaml") == [process]
    else:
        with pytest.raises(DeployConfigError, match="positive" if math.isfinite(value) else "finite"):
            validate_processes(config, "test.yaml")
    # A per-service setting takes precedence even when the default is invalid.
    process["ready_timeout"] = 1
    assert validate_processes(config, "test.yaml") == [process]


# Fixes: dfd679207
@pytest.mark.property
@given(port=st.integers(1, 65535), args=st.lists(st.text("a b'\\\t\"", max_size=15), max_size=6), custom=st.booleans())
@example(port=1, args=["", "two words", "'"], custom=True)
def test_bound_interpreter_and_literal_arguments_survive_both_expansion_passes(port, args, custom):
    """An argv list keeps argument boundaries even with spaces, quotes and an empty argument."""
    python = "/opt/reef env/bin/python" if custom else sys.executable
    env = {"REEF_PYTHON": python} if custom else {}
    with patch.dict(os.environ, env, clear=True):
        resolved = interpolate_environment(
            {"reef": {"port": port}, "command": ["${REEF_PYTHON}", "--port=${reef.port}", *args]}, "stack.yaml"
        )
    assert _command_argv(resolved, resolved["command"]) == [python, f"--port={port}", *args]
    assert _command_argv(resolved, "python -m worker") == ["python", "-m", "worker"]
    argv = [python, f"--port={port}", *args]
    assert _command_argv(resolved, shlex.join(argv)) == argv


@pytest.mark.property
@settings(deadline=None)
@example(10**309, False)
@given(st.one_of(st.integers(10**309, 10**400), st.integers(-(10**400), -(10**309)), st.booleans()), st.booleans())
def test_unrepresentable_process_timeout_never_escapes_config_validation(seconds, inherited):
    process = worker("worker")
    config = {"processes": [process]}
    target = config if inherited else process
    target["ready_timeout"] = seconds
    with pytest.raises(DeployConfigError, match="ready_timeout"):
        validate_processes(config, "test.yaml")
    with pytest.raises(DeployConfigError, match="ready_timeout"):
        validate_processes({"processes": [worker("other"), worker("worker", ready_timeout=seconds)]}, "test.yaml")

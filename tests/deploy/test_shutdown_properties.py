"""Deliver simulated signals at deployment lifecycle boundaries without spawning workers."""

import os
import signal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.deploy import orchestrator
from reef.deploy.process import ProcessWorker
from reef.deploy.stack import _Stack


# Fixes: a3a96b25e, 5ffac29ac
@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(
    events=st.lists(st.sampled_from([signal.SIGHUP, signal.SIGTERM, signal.SIGINT]), min_size=1, max_size=6),
    nohup=st.booleans(),
)
@example(events=[signal.SIGHUP, signal.SIGHUP], nohup=False)
@example(events=[signal.SIGHUP, signal.SIGINT, signal.SIGTERM], nohup=True)
@example(events=[signal.SIGTERM, signal.SIGHUP], nohup=False)
def test_signal_stream_escalates_only_on_an_explicit_repeat(events, nohup):
    """Hangups coalesce, nohup persists, and signal handlers leave the event lock to the main loop."""
    initial = {
        signal.SIGHUP: signal.SIG_IGN if nohup else signal.SIG_DFL,
        signal.SIGTERM: signal.SIG_DFL,
        signal.SIGINT: signal.default_int_handler,
    }
    installed = initial.copy()
    observed = []

    def install(signum, handler):
        previous = installed[signum]
        installed[signum] = handler
        return previous

    def deliver(stack):
        requested = forced = False
        for signum in events:
            handler = installed[signum]
            if handler != signal.SIG_IGN:
                handler(signum, None)
            if signum == signal.SIGHUP:
                requested = requested or not nohup
            else:
                forced = requested
                requested = True
            assert not stack._stopping.is_set()
            assert stack.stop_requested == requested
            assert stack.force_stop_requested == forced
            observed.append(signum)

    with TemporaryDirectory() as folder, patch.dict(os.environ), pytest.MonkeyPatch.context() as changes:
        path = Path(folder) / "serve.yaml"
        path.write_text(
            yaml.safe_dump({"reef": {"run-dir": folder}, "inference": {"upstream-url": "http://localhost:8000"}})
        )
        changes.setattr(signal, "getsignal", installed.__getitem__)
        changes.setattr(signal, "signal", install)
        changes.setattr(os, "isatty", lambda fd: False)
        changes.setattr(_Stack, "start", lambda self: None)
        changes.setattr(_Stack, "run_until_stopped", deliver)
        assert orchestrator._run_orchestrator(str(path)) == 0
        assert installed == initial and observed == events
        # A fresh startup must not inherit a stop request.
        assert orchestrator._run_orchestrator(str(path)) == 0
    assert installed == initial and observed == events * 2


# Fixes: c45c207d0
@pytest.mark.property
@given(status=st.integers(-255, 255), stopping=st.booleans(), failure=st.booleans())
def test_watchdog_preserves_the_cause_of_shutdown(status, stopping, failure):
    """A worker lost during intentional shutdown cannot reclassify it as a crash."""
    stack = _Stack({}, [], Path("."), 30, "test.yaml")

    def check(worker, operation, **options):
        if stopping:
            stack._stopping.set()
        if failure:
            raise RuntimeError("backend lost")
        return {"worker": status}

    executor = Mock()
    executor.rpc.side_effect = check
    stack._executors["worker"] = executor
    stack.routing_controller = Mock()
    with patch.object(stack, "_drain_log"):
        stack._watchdog()
    assert stack._stopping.is_set()
    assert stack.exit_code == int(not stopping)
    assert stack.routing_controller.request_stop.call_count == int(not stopping)


# Fixes: 78001440e
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(
    states=st.lists(st.sampled_from(["alive", "orphaned", "reused", "gone"]), min_size=1, max_size=5),
    force=st.booleans(),
)
@example(states=["orphaned", "alive", "reused", "gone"], force=False)
def test_shutdown_reaches_orphaned_groups_and_skips_reused_leaders(states, force):
    """Signal surviving process groups in reverse launch order, skipping unrelated replacements."""
    processes = [{"name": str(index)} for index in range(len(states))]
    worker = ProcessWorker({}, processes, Path("."), 60, "stack.yaml")
    for index, state in enumerate(states):
        proc = Mock(pid=index + 100)
        proc.returncode = None if state == "alive" else 0
        proc.poll.return_value = proc.returncode
        worker._procs[str(index)] = proc
        worker._process_groups[str(index)] = proc.pid
    delivered = []

    def current_group(pid):
        if states[pid - 100] in ("orphaned", "gone"):
            raise ProcessLookupError
        return pid

    def signal_group(pid, signum):
        if states[pid - 100] == "gone":
            raise ProcessLookupError
        if signum:
            delivered.append((pid, signum))

    with (
        patch.object(os, "getpgrp", return_value=99),
        patch.object(os, "getpgid", side_effect=current_group),
        patch.object(os, "killpg", side_effect=signal_group),
    ):
        assert worker.tree_alive() == any(state in ("alive", "orphaned") for state in states)
        worker.request_stop(force=force)
    expected_signal = signal.SIGKILL if force else signal.SIGTERM
    assert delivered == [
        (i + 100, expected_signal) for i in reversed(range(len(states))) if states[i] in ("alive", "orphaned")
    ]

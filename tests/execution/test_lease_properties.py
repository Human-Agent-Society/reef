"""Exercise lease cleanup and Ray admission without starting a cluster."""

import json
import os
import selectors
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.executor import process_guard, ray_runtime
from reef.execution.executor.base import ExecutorLaunch, WorkerSpec
from reef.execution.executor.ray import actor_options

pytestmark = pytest.mark.unit


# Fixes: 89240e8da
@given(st.lists(st.sampled_from([signal.SIGTERM, signal.SIGINT]), max_size=10))
@example([signal.SIGTERM, signal.SIGINT, signal.SIGTERM])
@example([])
def test_stop_notifications_survive_until_the_guard_begins_waiting(signals):
    """Deliver a burst before the first select, or close the lease with no signal at all."""
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    reader, writer = os.pipe()
    waiter = process_guard._StopWaiter(reader)
    try:
        waiter.install()
        assert not os.get_blocking(waiter._wake_write)
        if signals:
            for sig in signals:
                signal.getsignal(sig)(sig, None)
        else:
            os.close(writer)
        # Check readiness without blocking if a regression lost the wakeup.
        with selectors.DefaultSelector() as selector:
            selector.register(waiter._wake_read, selectors.EVENT_READ)
            selector.register(reader, selectors.EVENT_READ)
            assert [key.fd for key, _ in selector.select(0)] == [waiter._wake_read if signals else reader]
        waiter.wait()
    finally:
        waiter.close()
        if signals:
            os.close(writer)
    assert {sig: signal.getsignal(sig) for sig in before} == before


# Fixes: 76e384037, a26bcf960
@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.integers(1, 5)), min_size=2, max_size=6), st.integers(0, 6))
@example([(True, 2), (False, 3), (True, 1)], 3)
@example([(False, 2), (True, 5), (False, 4)], 2)
def test_groups_share_one_deadline_and_missing_guards_wait_for_worker_exit(groups, deadline):
    """A living guard gets one signal at time zero. Only orphaned groups are killed by the owner."""
    psutil = pytest.importorskip("psutil")
    tick = 0
    signals, kills = [], []
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        directory = Path(root)
        for group in range(len(groups)):
            (directory / f"{group}.json").write_text(json.dumps({"guard_pid": group, "guard_started": 42}))

        def guard(group):
            if not groups[group][0]:
                raise psutil.NoSuchProcess(group)
            return SimpleNamespace(
                create_time=lambda: 42,
                status=lambda: psutil.STATUS_RUNNING,
                send_signal=lambda sig: signals.append((group, tick, sig)),
            )

        def advance(delay):
            nonlocal tick
            tick += 1
            for group, (guarded, exit_at) in enumerate(groups):
                if guarded and tick == exit_at:
                    (directory / f"{group}.done").touch()

        patch.setattr(psutil, "Process", guard)
        patch.setattr(process_guard, "_directory", lambda token: directory)
        patch.setattr(process_guard, "time", SimpleNamespace(monotonic=lambda: tick, sleep=advance))
        patch.setattr(process_guard, "_worker_alive", lambda group: tick < groups[group][1])
        patch.setattr(process_guard, "_group_alive", lambda group: False)
        patch.setattr(process_guard, "_kill_group", lambda group, started: kills.append((group, tick, started)))
        last = max(exit_at for _, exit_at in groups)
        if last > deadline:
            with pytest.raises(TimeoutError, match="cleanup deadline"):
                process_guard.retire("lease", timeout_s=deadline)
        else:
            assert process_guard.retire("lease", timeout_s=deadline) == {
                "groups": len(groups),
                "seconds": last,
                "missing_guards": sum(not guarded for guarded, _ in groups),
            }
        assert tick == min(last, deadline)
        assert sorted(signals) == [(i, 0, signal.SIGTERM) for i, (guarded, _) in enumerate(groups) if guarded]
        assert sorted(kills) == [
            (i, end, None) for i, (guarded, end) in enumerate(groups) if not guarded and end <= deadline
        ]
        assert {int(file.stem) for file in directory.glob("*.done")} == {
            i for i, (_, end) in enumerate(groups) if end <= deadline
        }


# Fixes: 831eb95db
@pytest.mark.skipif(sys.platform == "win32", reason="Ray uses Unix sockets on POSIX")
@given(st.integers(0, 55), st.integers(0, 12), st.sampled_from([None, "local", "auto", "host:1234"]))
def test_ray_checks_the_encoded_socket_length_only_for_local_startup(width, non_ascii, address):
    root = "/tmp/" + "x" * width + "é" * non_ascii
    socket = f"{root}/ray/session_2026-06-30_12-00-00_000000_{os.getpid()}/sockets/plasma_store"
    limit = 103 if sys.platform == "darwin" else 107
    ray = Mock()
    ray.is_initialized.return_value = False
    manager = ray_runtime._RayRuntime()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ray_runtime, "_require_ray", lambda: ray)
        patch.setenv("RAY_TMPDIR", root)
        patch.setenv("RAY_ADDRESS", address or "")
        if address in (None, "local") and len(os.fsencode(socket)) > limit:
            with pytest.raises(RuntimeError, match="RAY_TMPDIR is too long"):
                manager.acquire()
            ray.init.assert_not_called()
            patch.setenv("RAY_TMPDIR", "/tmp")
        manager.acquire().close()
        ray.init.assert_called_once_with(address=address or "local")


# Fixes: 11f4fcd83
@settings(deadline=None)
@given(st.binary(min_size=28, max_size=28), st.integers(1, 20))
def test_ray_workers_cannot_override_an_explicit_node(node, cpus):
    pytest.importorskip("ray")
    launch = ExecutorLaunch(backend="ray", node_id=node.hex())
    opts = actor_options(launch, WorkerSpec(object, options={"num_cpus": cpus}))
    strategy = opts["scheduling_strategy"]
    assert strategy.node_id == node.hex() and strategy.soft is False
    assert opts["num_cpus"] == cpus
    with pytest.raises(ValueError, match="scheduling_strategy"):
        actor_options(launch, WorkerSpec(object, options={"scheduling_strategy": "SPREAD"}))

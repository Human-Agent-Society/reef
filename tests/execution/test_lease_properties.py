"""Exercise lease cleanup and Ray admission without starting a cluster."""

import errno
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


# Fixes: 89240e8da
@pytest.mark.property
@given(st.lists(st.sampled_from([signal.SIGTERM, signal.SIGINT]), max_size=10))
@example([signal.SIGTERM, signal.SIGINT, signal.SIGTERM])
@example([])
def test_guard_consumes_pending_signals_or_owner_eof_and_restores_every_handler_and_descriptor(signals):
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
    waiter.close()
    for descriptor in (reader, waiter._wake_write, waiter._wake_read):
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF


# Fixes: 76e384037, a26bcf960
@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.lists(st.tuples(st.booleans(), st.integers(1, 5)), min_size=2, max_size=6), st.integers(0, 6))
@example([(True, 2), (False, 3), (True, 1)], 3)
@example([(False, 2), (True, 5), (False, 4)], 2)
def test_retirement_retries_only_the_unfinished_groups_after_a_shared_deadline(groups, deadline):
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
        assert (directory / "closing").exists()
        remaining = [i for i, (_, end) in enumerate(groups) if end > deadline]
        result = process_guard.retire("lease", timeout_s=last)
        assert result == {
            "groups": len(remaining),
            "missing_guards": sum(not groups[i][0] for i in remaining),
            "seconds": max(0, last - deadline),
        }
        assert sorted(kills) == [(i, end, None) for i, (guarded, end) in enumerate(groups) if not guarded]
        assert sorted(signals) == sorted(
            [(i, 0, signal.SIGTERM) for i, (guarded, _) in enumerate(groups) if guarded]
            + [(i, deadline, signal.SIGTERM) for i in remaining if groups[i][0]]
        )
        assert process_guard.retire("lease", timeout_s=0) == {"groups": 0, "seconds": 0, "missing_guards": 0}


# Fixes: 831eb95db
@pytest.mark.property
@pytest.mark.skipif(sys.platform == "win32", reason="Ray uses Unix sockets on POSIX")
@given(st.integers(0, 55), st.integers(0, 12), st.sampled_from([None, "local", "auto", "host:1234"]))
def test_runtime_shares_one_connection_after_path_validation_and_only_the_last_release_disconnects(
    width, non_ascii, address
):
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
            ray.shutdown.assert_called_once_with()
            ray.shutdown.reset_mock()
        first = manager.acquire()
        ray.is_initialized.return_value = True
        peer = manager.acquire()
        assert first.address == peer.address
        first.close()
        first.close()
        ray.shutdown.assert_not_called()
        peer.close()
        ray.shutdown.assert_called_once_with()
        ray.init.assert_called_once_with(address=address or "local")


# Fixes: 11f4fcd83
@pytest.mark.property
@settings(deadline=None)
@given(st.binary(min_size=28, max_size=28).filter(lambda node: node != b"\xff" * 28), st.integers(1, 20))
def test_actor_options_keep_node_and_cpu_isolation_after_a_rejected_worker_override(node, cpus):
    pytest.importorskip("ray")
    launch = ExecutorLaunch(backend="ray", node_id=node.hex())
    opts = actor_options(launch, WorkerSpec(object, options={"num_cpus": cpus}))
    strategy = opts["scheduling_strategy"]
    assert strategy.node_id == node.hex() and strategy.soft is False
    assert opts["num_cpus"] == cpus
    with pytest.raises(ValueError, match="scheduling_strategy"):
        actor_options(launch, WorkerSpec(object, options={"scheduling_strategy": "SPREAD"}))
    other = (bytes([int(node[0] == 0)]) + node[1:]).hex()
    next_opts = actor_options(
        ExecutorLaunch(backend="ray", node_id=other), WorkerSpec(object, options={"num_cpus": cpus + 1})
    )
    assert next_opts["scheduling_strategy"].node_id == other and next_opts["num_cpus"] == cpus + 1
    assert opts["scheduling_strategy"].node_id == node.hex() and opts["num_cpus"] == cpus

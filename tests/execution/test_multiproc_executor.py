from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from reef.execution.executor.base import Executor, ExecutorLaunch, LaunchCancellation, WorkerSpec, resolve
from reef.execution.executor.failure import ExecutorFailedError
from tests.support.polling import wait_until, written_pid


class Counter:
    def __init__(self, rank=0, fail=False, marker=None):
        if fail:
            raise ValueError("constructor failed")
        self.rank = rank
        self.count = 0
        self.marker = marker

    def identity(self):
        return self.rank, os.getpid(), "ray" in sys.modules

    def increment(self, amount: int = 1, *, multiplier: int = 1) -> int:
        self.count += amount * multiplier
        return self.count

    def increment_after_release(self, directory: str) -> int:
        root = Path(directory)
        (root / "started").touch()
        wait_until((root / "release").exists, timeout_seconds=30)
        return self.increment()

    def fail(self):
        self.count += 1
        raise ValueError("not retried")

    def count_calls(self):
        return self.count

    def crash(self):
        os._exit(7)

    def sigint_handler_state(self):
        handler = signal.getsignal(signal.SIGINT)
        return callable(handler), handler == signal.SIG_IGN

    def shutdown(self):
        if self.marker:
            Path(self.marker).write_text("stopped")


def request_launch_cancellation(marker: str) -> None:
    # Start the timer in the child so it includes polling latency but excludes interpreter startup.
    pending = Path(marker).with_suffix(".pending")
    pending.write_text(str(time.monotonic()))
    pending.replace(marker)


class SlowInitWorker:
    def __init__(self, marker: str):
        request_launch_cancellation(marker)
        time.sleep(60)


class ExitingInitWorker:
    def __init__(self, marker: str):
        request_launch_cancellation(marker)
        os._exit(1)


class IgnoreSigtermInitWorker:
    def __init__(self, marker: str):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path(marker).write_text("ignoring-sigterm")
        time.sleep(60)


class MarkerCancellation(LaunchCancellation):
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def is_cancelled(self) -> bool:
        return self.marker.exists()


class Rendezvous:
    def __init__(self, directory, rank):
        self.directory = Path(directory)
        self.rank = rank

    def meet(self):
        (self.directory / str(self.rank)).touch()
        deadline = time.monotonic() + 10
        while len(list(self.directory.iterdir())) < 2:
            if time.monotonic() > deadline:
                raise TimeoutError("collective was not dispatched concurrently")
            time.sleep(0.01)
        return self.rank


class RunSleeper:
    def run(self, directory):
        from reef.execution.sandbox.process import RUN_OWNER_LEASE, LocalExecutor

        root = Path(directory)
        token = RUN_OWNER_LEASE.set(True)
        try:
            return LocalExecutor().launch(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os,time; from pathlib import Path; "
                        "Path('child.pid.tmp').write_text(str(os.getpid())); "
                        "os.replace('child.pid.tmp', 'child.pid'); time.sleep(120)"
                    ),
                ],
                root=root,
                workspace=root,
                env={},
                timeout=120,
            )
        finally:
            RUN_OWNER_LEASE.reset(token)


def test_auto_spawns_distinct_cpu_ranks_with_ordered_rpc_and_cleanup(tmp_path):
    executor = Executor.create(
        ExecutorLaunch(
            workers=tuple(
                WorkerSpec(Counter, args=(rank,), kwargs={"marker": str(tmp_path / str(rank))}) for rank in range(2)
            ),
        )
    )
    try:
        identities = executor.collective_rpc("identity")
        pids = [row[1] for row in identities]
        assert len(set(pids)) == 2 and os.getpid() not in pids
        assert [row[0] for row in identities] == [0, 1]
        assert not any(row[2] for row in identities)
        assert executor.collective_rpc("increment", args=(2,), kwargs={"multiplier": 3}) == [6, 6]
        waiting = executor.rpc(0, "increment_after_release", args=(str(tmp_path),), non_block=True)
        wait_until((tmp_path / "started").exists)
        with pytest.raises(TimeoutError, match="worker work may still be running"):
            waiting.result(timeout=0)
        futures = [executor.rpc(0, "increment", non_block=True) for _ in range(3)]
        (tmp_path / "release").touch()
        assert resolve([waiting, *futures], timeout=5) == [7, 8, 9, 10]
        with pytest.raises(ValueError, match="not retried"):
            executor.rpc(0, "fail")
        assert executor.rpc(0, "count_calls") == 11
        assert executor.rpc(1, "count_calls") == 6
        with pytest.raises(IndexError):
            executor.rpc(-1, "identity")
        executor.check_health()
    finally:
        (tmp_path / "release").touch()
        executor.shutdown()
    executor.shutdown()
    assert all((tmp_path / str(rank)).read_text() == "stopped" for rank in range(2))
    assert not any(child.pid in pids for child in multiprocessing.active_children())


def test_mp_collective_dispatches_all_ranks_before_waiting(tmp_path):
    executor = Executor.create(
        ExecutorLaunch(
            backend="mp", workers=tuple(WorkerSpec(Rendezvous, args=(str(tmp_path), rank)) for rank in range(2))
        )
    )
    try:
        assert executor.collective_rpc("meet", timeout=15) == [0, 1]
    finally:
        executor.shutdown()


def test_mp_constructor_failure_rolls_back_started_ranks(tmp_path):
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="constructor failed"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=(
                    WorkerSpec(Counter, kwargs={"marker": str(tmp_path / "stopped")}),
                    WorkerSpec(Counter, kwargs={"fail": True}),
                ),
            )
        )
    assert (tmp_path / "stopped").read_text() == "stopped"
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_mp_worker_death_fails_rpc_and_health_without_hanging():
    executor = Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(Counter),)))
    try:
        with pytest.raises(ExecutorFailedError, match=r"exited|disconnected"):
            executor.rpc(0, "crash", timeout=5)
        with pytest.raises(RuntimeError, match="exited"):
            executor.check_health()
    finally:
        executor.shutdown()


def test_idle_rank_death_proactively_fails_other_rank_and_notifies_once(tmp_path):
    class Listener:
        def __init__(self):
            self.events = []
            self.received = threading.Event()

        def on_executor_failure(self, failure):
            self.events.append(failure)
            self.received.set()

    executor = Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(Counter),) * 2))
    listener = Listener()
    executor.register_failure_listener(listener)
    pids = [row[1] for row in executor.collective_rpc("identity")]
    try:
        pending = executor.rpc(0, "increment_after_release", args=(str(tmp_path),), non_block=True)
        wait_until((tmp_path / "started").exists)
        queued = executor.rpc(0, "increment", non_block=True)
        executor._ranks[1].process.kill()  # No RPC on this idle rank to discover its death.
        assert listener.received.wait(5)
        assert listener.events[0].rank == 1
        for future in (pending, queued):
            with pytest.raises(ExecutorFailedError):
                future.result(timeout=2)
        with pytest.raises(ExecutorFailedError):
            executor.rpc(0, "identity")
        executor.register_failure_listener(listener)
        late = Listener()
        executor.register_failure_listener(late)
        assert late.events == listener.events
        assert len(listener.events) == 1
    finally:
        (tmp_path / "release").touch()
        executor.shutdown()
    assert not any(child.pid in pids for child in multiprocessing.active_children())


def test_mp_rejects_unpickleable_worker_before_starting_any_rank():
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(TypeError, match="spawn-pickleable"):
        Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(Counter, kwargs={"marker": lambda: None}),)))
    assert {child.pid for child in multiprocessing.active_children()} == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group leases")
def test_killed_worker_does_not_leave_running_harness(tmp_path):
    executor = Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(RunSleeper),)))
    try:
        pending = executor.rpc(0, "run", args=(str(tmp_path),), non_block=True)
        pid = written_pid(tmp_path / "child.pid")
        executor._ranks[0].process.kill()
        with pytest.raises(RuntimeError):
            pending.result(timeout=5)

        def stopped() -> bool:
            # A killed orphan can briefly remain a zombie on CI; it must not run.
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
            return state.strip().startswith("Z") or not state.strip()

        wait_until(stopped, message="the harness of the killed worker did not stop")
    finally:
        executor.shutdown()


def test_mp_rejects_node_placement():
    with pytest.raises(ValueError, match="cluster node"):
        Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(Counter),), node_id="node-1"))


class SlowCleanupWorker:
    def run_until_terminated(self, directory: str, delay_seconds: float) -> None:
        root = Path(directory)
        (root / "started").touch()
        try:
            time.sleep(30)
        except SystemExit:
            time.sleep(delay_seconds)
            (root / "cleaned").write_text("cleaned")
            raise


def test_mp_shutdown_waits_for_terminate_grace_after_sigterm(tmp_path, monkeypatch):
    from reef.execution.executor import multiproc

    assert multiproc.TERMINATE_GRACE_S >= 40.0
    monkeypatch.setattr(multiproc, "STOP_GRACE_S", 0.05)
    monkeypatch.setattr(multiproc, "TERMINATE_GRACE_S", 2.0)
    executor = Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(SlowCleanupWorker),)))
    pids = [rank.process.pid for rank in executor._ranks]
    try:
        executor.rpc(0, "run_until_terminated", args=(str(tmp_path), 0.25), non_block=True)
        wait_until((tmp_path / "started").exists)
    finally:
        executor.shutdown()
    assert (tmp_path / "cleaned").read_text() == "cleaned"
    assert not any(child.pid in pids for child in multiprocessing.active_children())


@pytest.mark.parametrize("worker", [SlowInitWorker, ExitingInitWorker], ids=["initializing", "disconnected"])
def test_mp_launch_cancellation_interrupts_and_cleans_up_workers(tmp_path, worker):
    marker = tmp_path / "cancel"
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=(WorkerSpec(worker, args=(str(marker),)),),
                launch_timeout_s=60,
                cancellation=MarkerCancellation(marker),
            )
        )
    assert marker.exists()
    assert 0 <= time.monotonic() - float(marker.read_text()) < 10
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_mp_launch_preserves_constructor_error_when_cancellation_arrives(tmp_path, monkeypatch):
    from reef.execution.executor import multiproc as multiproc_module

    marker = tmp_path / "cancel"
    original_receive = multiproc_module._Rank.receive

    def receive_then_cancel(self):
        try:
            return original_receive(self)
        except Exception:
            marker.write_text("cancelled")
            raise

    monkeypatch.setattr(multiproc_module._Rank, "receive", receive_then_cancel)
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="constructor failed"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=(WorkerSpec(Counter, kwargs={"fail": True}),),
                launch_timeout_s=60,
                cancellation=MarkerCancellation(marker),
            )
        )
    assert marker.exists()
    assert {child.pid for child in multiprocessing.active_children()} == before


@pytest.mark.parametrize("disconnected_peer", [False, True], ids=["alone", "after-disconnect"])
def test_mp_launch_reads_buffered_constructor_error_before_cancellation(tmp_path, monkeypatch, disconnected_peer):
    from reef.execution.executor import multiproc as multiproc_module

    exited = tmp_path / "exited"
    cancel = tmp_path / "cancel"
    workers = [WorkerSpec(Counter, kwargs={"fail": True})]
    if disconnected_peer:
        workers.insert(0, WorkerSpec(ExitingInitWorker, args=(str(exited),)))
    original_init = multiproc_module._Rank.__init__

    def init_then_wait_and_cancel(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        assert self.connection.poll(30)
        if self.index == len(workers) - 1:
            cancel.write_text("cancelled")

    monkeypatch.setattr(multiproc_module._Rank, "__init__", init_then_wait_and_cancel)
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="constructor failed"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=tuple(workers),
                launch_timeout_s=60,
                cancellation=MarkerCancellation(cancel),
            )
        )
    assert exited.exists() == disconnected_peer
    assert cancel.exists()
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_mp_launch_rescans_ready_replies_when_cancelled_after_initial_scan(monkeypatch):
    from reef.execution.executor import multiproc as multiproc_module

    class DelayedPollProxy:
        def __init__(self, connection):
            self.connection = connection
            self.polls = 0

        def poll(self, timeout=None):
            self.polls += 1
            if self.polls == 1:
                return False
            return self.connection.poll(timeout)

        def __getattr__(self, name):
            return getattr(self.connection, name)

    class CancelOnPendingCheck(LaunchCancellation):
        def __init__(self) -> None:
            self.checks = 0
            self.real_connection = None

        def is_cancelled(self) -> bool:
            self.checks += 1
            if self.checks == 1:
                return False
            assert self.real_connection is not None and self.real_connection.poll(30)
            return True

    cancellation = CancelOnPendingCheck()
    original_init = multiproc_module._Rank.__init__

    def init_with_proxy(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        cancellation.real_connection = self.connection
        self.connection = DelayedPollProxy(self.connection)

    monkeypatch.setattr(multiproc_module._Rank, "__init__", init_with_proxy)
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(ValueError, match="constructor failed"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=(WorkerSpec(Counter, kwargs={"fail": True}),),
                launch_timeout_s=60,
                cancellation=cancellation,
            )
        )
    assert cancellation.checks >= 2
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_mp_launch_cancellation_skips_grace_waits_when_forced(tmp_path):
    marker = tmp_path / "cancel"

    class ForceableCancellation(MarkerCancellation):
        # Measure rollback from cancellation, excluding interpreter and worker startup.
        requested_at = None

        def is_cancelled(self) -> bool:
            if self.requested_at is None and super().is_cancelled():
                self.requested_at = time.monotonic()
            return self.requested_at is not None

        def is_forced(self) -> bool:
            return self.requested_at is not None and time.monotonic() - self.requested_at >= 0.25

    cancellation = ForceableCancellation(marker)
    before = {child.pid for child in multiprocessing.active_children()}
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        Executor.create(
            ExecutorLaunch(
                backend="mp",
                workers=(WorkerSpec(IgnoreSigtermInitWorker, args=(str(marker),)),),
                launch_timeout_s=60,
                cancellation=cancellation,
            )
        )
    assert cancellation.requested_at is not None
    elapsed = time.monotonic() - cancellation.requested_at
    assert cancellation.is_forced()
    assert elapsed < 3.0, f"expected forced rollback to skip grace waits, took {elapsed:.2f}s"
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_mp_worker_uses_python_sigint_handler_not_sig_ign():
    executor = Executor.create(ExecutorLaunch(backend="mp", workers=(WorkerSpec(Counter),)))
    try:
        is_callable, is_ignored = executor.rpc(0, "sigint_handler_state", timeout=5)
        assert is_callable is True
        assert is_ignored is False
        os.kill(executor._ranks[0].process.pid, signal.SIGINT)
        assert executor.rpc(0, "increment", timeout=5) == 1
    finally:
        executor.shutdown()

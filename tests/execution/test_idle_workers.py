"""Each call of a batch goes to the first idle worker of its executor."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.execution.executor.failure import ExecutorFailedError, ExecutorFailure, FailureState
from reef.execution.executor.idle import run_on_idle_workers
from reef.execution.executor.uniproc import ConcurrentExecutorFuture


class ThreadWorkers:
    """The ``rpc`` of an executor whose ``count`` workers are threads that call ``run``. ``starts`` keeps each call's
    rank and argument, and ``busy`` the ranks that run one now. ``refused`` is an argument that it refuses to send."""

    def __init__(self, count, run, refused=None) -> None:
        self.run, self.refused = run, refused
        self.failures = FailureState()
        self.pools = [ThreadPoolExecutor(1) for _ in range(count)]
        self.starts: list[tuple[int, object]] = []
        self.busy: set[int] = set()

    def call(self, rank, value):
        assert rank not in self.busy, "a worker runs one call at a time"
        self.busy.add(rank)
        self.starts.append((rank, value))
        try:
            return self.run(value)
        finally:
            self.busy.remove(rank)

    def rpc(self, rank, method, *, args, non_block):
        self.failures.check()
        if args[0] == self.refused:
            raise TypeError("cannot send the call")
        return ConcurrentExecutorFuture(
            [self.failures.track(self.pools[rank].submit(self.call, rank, *args))], single=True
        )

    def shutdown(self) -> None:
        for pool in self.pools:
            pool.shutdown()


def test_no_call_waits_behind_a_slow_one_while_another_worker_is_idle() -> None:
    others_ended = threading.Barrier(2, timeout=10)
    left = [4]

    def run(value):
        if value == 0:
            # Call 0 ends only after every other call ended, calls 2 and 4 among them.
            others_ended.wait()
        else:
            left[0] -= 1
            if not left[0]:
                others_ended.wait()
        return value

    executor = ThreadWorkers(2, run)
    try:
        outcomes = run_on_idle_workers(executor, 2, "run", [(value,) for value in range(5)])
    finally:
        executor.shutdown()
    assert outcomes.results == {value: value for value in range(5)} and not outcomes.errors
    assert [value for rank, value in executor.starts if rank == 1] == [1, 2, 3, 4]


@settings(max_examples=60, deadline=None)
@given(
    workers=st.integers(1, 4),
    calls=st.lists(st.tuples(st.booleans(), st.sampled_from([0, 0, 0.001, 0.003])), max_size=12),
)
def test_every_call_runs_once_and_keeps_its_position(workers, calls) -> None:
    def run(value):
        fails, seconds = calls[value]
        time.sleep(seconds)
        if fails:
            raise ValueError(value)
        return value

    executor = ThreadWorkers(workers, run)
    try:
        outcomes = run_on_idle_workers(executor, workers, "run", [(value,) for value in range(len(calls))])
    finally:
        executor.shutdown()
    assert sorted(value for _, value in executor.starts) == list(range(len(calls)))
    assert outcomes.results == {value: value for value, (fails, _) in enumerate(calls) if not fails}
    assert {position: error.args for position, error in outcomes.errors.items()} == {
        value: (value,) for value, (fails, _) in enumerate(calls) if fails
    }


def test_a_failed_executor_starts_no_further_call_and_keeps_the_finished_ones() -> None:
    def run(value):
        if value == 1:
            executor.failures.fail(ExecutorFailure("threads", "lost a worker", 0))
        return value

    executor = ThreadWorkers(1, run)
    try:
        outcomes = run_on_idle_workers(executor, 1, "run", [(value,) for value in range(4)])
    finally:
        executor.shutdown()
    assert outcomes.results == {0: 0}
    assert outcomes.errors and all(isinstance(error, ExecutorFailedError) for error in outcomes.errors.values())
    assert [value for _, value in executor.starts] == [0, 1]


def test_a_call_that_cannot_be_sent_raises_at_once_and_stops_the_rest() -> None:
    release = threading.Event()
    executor = ThreadWorkers(2, lambda value: release.wait(10), refused=1)
    try:
        with pytest.raises(TypeError, match="cannot send"):
            run_on_idle_workers(executor, 2, "run", [(value,) for value in range(4)])
        release.set()
    finally:
        release.set()
        executor.shutdown()
    assert [value for _, value in executor.starts] == [0]

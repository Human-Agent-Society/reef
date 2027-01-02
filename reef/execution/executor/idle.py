"""Give each call to the first idle worker of an executor."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any

from reef.execution.executor.base import Executor
from reef.execution.executor.failure import ExecutorFailedError


@dataclass(frozen=True)
class CallOutcomes:
    """The ended calls of ``run_on_idle_workers``, by position: ``results`` of those that returned, and ``errors`` of
    those that raised. A position in neither never started, because the executor failed first."""

    results: Mapping[int, Any]
    errors: Mapping[int, Exception]


def run_on_idle_workers(
    executor: Executor, workers: int, method: str, calls: Sequence[tuple[Any, ...]]
) -> CallOutcomes:
    """Call ``method`` once with each arguments tuple of ``calls``, and return when every call has ended.

    Each of the ``workers`` workers, at least one, runs one call at a time. Calls start in order: worker ``n`` starts
    with call ``n``, and a worker that ends a call takes the next one. So no call waits behind a slow one while another
    worker is idle. A call that raises does not stop the others.

    After a failure of the executor, no further call starts, and ``errors`` is not empty. An executor that refuses a
    call for another reason, such as arguments that cannot be sent, raises its error at once. Calls can then still run,
    and so can they after an interrupt of this function: the caller shuts the executor down.
    """
    waiting = deque(enumerate(calls))
    idle = deque(range(workers))
    running: dict[Future[Any], tuple[int, int]] = {}
    results: dict[int, Any] = {}
    errors: dict[int, Exception] = {}
    # Every executor can wait for one result; no executor can wait for the first of several.
    threads = ThreadPoolExecutor(workers, thread_name_prefix="reef-idle-worker")
    try:
        while waiting or running:
            while waiting and idle:
                position, arguments = waiting.popleft()
                rank = idle.popleft()
                try:
                    pending = executor.rpc(rank, method, args=arguments, non_block=True)
                except ExecutorFailedError as failure:
                    errors[position] = failure
                    waiting.clear()
                    break
                running[threads.submit(copy_context().run, pending.result)] = rank, position
            for ended in wait(running, return_when=FIRST_COMPLETED).done:
                rank, position = running.pop(ended)
                error = ended.exception()
                if error is None:
                    results[position] = ended.result()
                elif isinstance(error, Exception):
                    errors[position] = error
                else:
                    raise error
                idle.append(rank)
    finally:
        threads.shutdown(wait=False, cancel_futures=True)
    return CallOutcomes(results, errors)


__all__ = ["CallOutcomes", "run_on_idle_workers"]

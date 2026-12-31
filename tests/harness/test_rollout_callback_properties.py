"""Concurrent rollouts use independent logging queues."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.harbor import event_loops


# Fixes: b33b0d143, c8258d554
@pytest.mark.unit
@settings(deadline=None, max_examples=20)
@given(st.lists(st.lists(st.booleans(), min_size=1, max_size=8), min_size=2, max_size=5))
def test_each_thread_keeps_its_callbacks_and_their_discard_handlers(flags):
    """Hold all callers at a barrier so that the pool cannot reuse a thread for another caller."""
    barrier = threading.Barrier(len(flags))

    class Queue:
        def __init__(self):
            self.entries = []

        def ensure_initialized_and_enqueue(self, coroutine, on_discard=None):
            self.entries.append((coroutine, on_discard))

    async def callback():
        pass

    def enqueue(options):
        barrier.wait(timeout=10)
        assert worker.thread_worker() is None
        expected = []
        for flag in options:
            task = callback()
            discard = task.close if flag else None
            expected.append((task, discard))
            try:
                worker.ensure_initialized_and_enqueue(task, on_discard=discard)
            finally:
                task.close()
        queue = worker.thread_worker()
        assert queue.entries == expected
        return queue

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(event_loops, "LoggingWorker", Queue)
        worker = event_loops.ThreadLoggingWorker()
        with ThreadPoolExecutor(max_workers=len(flags)) as pool:
            assert len(set(pool.map(enqueue, flags))) == len(flags)
        assert worker.thread_worker() is None

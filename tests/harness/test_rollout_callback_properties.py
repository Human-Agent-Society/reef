"""Concurrent rollouts use independent logging queues."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.harbor import event_loops


# Fixes: b33b0d143, c8258d554
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.lists(st.lists(st.booleans(), min_size=1, max_size=8), min_size=2, max_size=5))
def test_concurrent_rollout_loops_flush_only_their_own_callbacks_and_discard_handlers(flags):
    barrier = threading.Barrier(len(flags))

    class Queue:
        def __init__(self):
            self.entries = []

        def ensure_initialized_and_enqueue(self, coroutine, on_discard=None):
            self.entries.append((coroutine, on_discard))

        async def flush(self):
            while self.entries:
                callback, discard = self.entries.pop(0)
                if discard is None:
                    await callback
                else:
                    discard()
                    callback.close()

    def enqueue(options):
        barrier.wait(timeout=10)
        owner = threading.get_ident()
        assert worker.thread_worker() is None
        delivered = []

        async def enqueue_batch(batch):
            def record(index, discard):
                delivered.append((threading.get_ident(), index, discard))

            async def callback(index):
                record(index, False)

            expected = []
            for index, discard in enumerate(batch):
                entry = (callback(index), (lambda i=index: record(i, True)) if discard else None)
                expected.append(entry)
                worker.ensure_initialized_and_enqueue(entry[0], on_discard=entry[1])
            assert worker.thread_worker().entries == expected
            barrier.wait(timeout=10)
            await event_loops.flush_logging_callbacks()
            assert delivered == [(owner, index, discard) for index, discard in enumerate(batch)]
            delivered.clear()

        asyncio.run(enqueue_batch(options))
        queue = worker.thread_worker()
        asyncio.run(enqueue_batch(list(reversed(options))))
        assert worker.thread_worker() is queue and not queue.entries
        return queue

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(event_loops, "LoggingWorker", Queue)
        worker = event_loops.ThreadLoggingWorker()
        patch.setattr(event_loops.logging_worker, "GLOBAL_LOGGING_WORKER", worker)
        with ThreadPoolExecutor(max_workers=len(flags)) as pool:
            assert len(set(pool.map(enqueue, flags))) == len(flags)
        assert worker.thread_worker() is None

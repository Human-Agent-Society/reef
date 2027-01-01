"""Waiting for work through the cancels of its caller."""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.cancellation import wait_ended


@pytest.mark.property
@settings(deadline=None, max_examples=24)
@given(st.lists(st.integers(0, 5), min_size=1, max_size=5), st.sampled_from(["done", "failed", "cancelled"]))
@example([2], "done")
@example([2], "failed")
@example([0], "cancelled")
def test_independent_waiter_cancellations_preserve_the_outcome_for_early_and_late_readers(cancels, outcome):
    async def run():
        work = asyncio.get_running_loop().create_future()
        readers = [asyncio.create_task(wait_ended(work)) for _ in cancels]
        await asyncio.sleep(0)
        try:
            for index in range(max(cancels)):
                for reader, count in zip(readers, cancels, strict=True):
                    if count > index:
                        reader.cancel()
                await asyncio.sleep(0)
                assert not work.done() and not any(reader.done() for reader in readers)
        except AssertionError:
            # A broken waiter may return early. Release its siblings before the event loop shuts down.
            work.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise
        error = OSError("the disk is gone")
        if outcome == "failed":
            work.set_exception(error)
        elif outcome == "cancelled":
            work.cancel()
        else:
            work.set_result("done")
        assert await asyncio.wait_for(asyncio.gather(*readers), 2) == [None] * len(readers)
        assert await wait_ended(work) is None
        if outcome == "cancelled":
            assert work.cancelled()
        elif outcome == "failed":
            assert work.exception() is error
        else:
            assert work.exception() is None and work.result() == "done"

        # Task cancellation becomes effective only when the loop next runs.
        task = asyncio.create_task(asyncio.sleep(60))
        task.cancel()
        await wait_ended(task)
        assert task.cancelled()
        await wait_ended(task)

    asyncio.run(run())

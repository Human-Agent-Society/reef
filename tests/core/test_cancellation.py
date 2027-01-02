"""Waiting for work through the cancels of its caller."""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.cancellation import await_shared, cancel_and_wait, run_to_end, wait_ended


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


async def cancel_often(caller, count):
    for _ in range(count):
        caller.cancel()
        for _ in range(3):
            await asyncio.sleep(0)


@pytest.mark.property
@settings(deadline=None, max_examples=24)
@given(st.integers(0, 4), st.booleans())
@example(0, True)
@example(2, True)
def test_a_cancelled_caller_of_run_to_end_leaves_after_the_work_and_loses_no_error(cancels, fails):
    async def run():
        release = asyncio.Event()
        asked = []

        async def work():
            await release.wait()
            if fails:
                raise OSError("the disk is gone")
            return "done"

        caller = asyncio.create_task(run_to_end(work(), on_cancel=lambda: asked.append(True)))
        await asyncio.sleep(0)
        await cancel_often(caller, cancels)
        assert not caller.done()
        release.set()
        outcome = (await asyncio.gather(caller, return_exceptions=True))[0]
        return outcome, asked

    outcome, asked = asyncio.run(run())
    assert asked == [True] * bool(cancels)
    if cancels:
        assert isinstance(outcome, asyncio.CancelledError)
    elif fails:
        assert isinstance(outcome, OSError)
    else:
        assert outcome == "done"


@pytest.mark.property
@settings(deadline=None, max_examples=24)
@given(st.integers(0, 4), st.booleans())
@example(0, True)
@example(1, False)
def test_cancel_and_wait_cancels_the_task_once_and_keeps_the_cancel_of_its_caller(cancels, fails):
    async def run():
        release = asyncio.Event()
        ended = []

        async def work():
            try:
                await asyncio.sleep(60)
            finally:
                await release.wait()
                ended.append(True)
                if fails:
                    raise OSError("the disk is gone")

        task = asyncio.create_task(work())
        await asyncio.sleep(0)
        caller = asyncio.create_task(cancel_and_wait(task))
        await asyncio.sleep(0)
        await cancel_often(caller, cancels)
        assert not caller.done() and not task.done()
        release.set()
        outcome = (await asyncio.gather(caller, return_exceptions=True))[0]
        return outcome, ended, task.cancelled()

    outcome, ended, task_cancelled = asyncio.run(run())
    assert ended == [True] and task_cancelled is not fails
    if cancels:
        assert isinstance(outcome, asyncio.CancelledError)
    elif fails:
        assert isinstance(outcome, OSError)
    else:
        assert outcome is None


def test_run_to_end_logs_the_error_that_the_cancel_of_its_caller_replaces(caplog):
    async def run():
        work = asyncio.get_running_loop().create_future()
        caller = asyncio.create_task(run_to_end(work))
        await asyncio.sleep(0)
        caller.cancel()
        await asyncio.sleep(0)
        work.set_exception(OSError("the disk is gone"))
        with pytest.raises(asyncio.CancelledError):
            await caller

    asyncio.run(run())
    assert [record.exc_info[1].args for record in caplog.records] == [("the disk is gone",)]


def test_a_cancelled_caller_of_await_shared_leaves_the_task_to_the_others():
    async def run():
        task = asyncio.create_task(asyncio.sleep(0.01, "done"))
        first, second = (asyncio.create_task(await_shared(task)) for _ in range(2))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second == "done"

    asyncio.run(run())

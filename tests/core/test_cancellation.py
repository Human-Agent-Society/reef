"""Waiting for work through the cancels of its caller."""

from __future__ import annotations

import asyncio

import pytest
from tests.support.cancellation import cancel_twice

from reef.core.cancellation import wait_ended

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("error", [None, OSError("the disk is gone")])
def test_the_wait_ends_with_the_work_and_leaves_its_outcome_to_the_caller(error: OSError | None) -> None:
    async def run() -> None:
        work: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        waiting = asyncio.create_task(wait_ended(work))
        await asyncio.sleep(0)
        await cancel_twice(waiting)
        assert not work.cancelled()
        if error is None:
            work.set_result("done")
        else:
            work.set_exception(error)
        assert await waiting is None
        assert work.exception() is error

    asyncio.run(run())


def test_work_that_ended_or_was_cancelled_needs_no_wait() -> None:
    async def run() -> None:
        work = asyncio.create_task(asyncio.sleep(60))
        work.cancel()
        await wait_ended(work)
        assert work.cancelled()
        await wait_ended(work)

    asyncio.run(run())

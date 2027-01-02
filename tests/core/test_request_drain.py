"""The end of the requests that run when a service stops (``reef.core.http.drain``)."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from unittest.mock import Mock

from aiohttp import ClientError, ClientSession, web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.cancellation import run_to_end
from reef.core.http.drain import FINISH_REQUESTS_SECONDS, finish_requests_on_stop
from reef.deploy.process import DEFAULT_GRACE_TIMEOUT_SECONDS
from reef.inference.api.routed_inference import RoutedInference

#: The time that running requests get in the test, in seconds. A "long" call never ends by itself.
GRACE = 0.25


@settings(max_examples=25, deadline=None)
@given(
    calls=st.lists(
        st.tuples(st.sampled_from(("ends", "long")), st.sampled_from((0.0, 0.01, 0.05)), st.booleans()),
        min_size=1,
        max_size=5,
    )
)
@example(calls=[("long", 0.05, True)])
def test_a_stop_ends_each_request_before_the_stores_close(calls: list[tuple[str, float, bool]]) -> None:
    """Whatever the lengths of the calls and of their record writes, each call writes its record to an open store, a
    short call gets its whole answer, and the stop takes no longer than the grace, one write and some overhead."""
    is_open = True
    records: list[tuple[int, bool]] = []

    async def store(app: web.Application) -> AsyncIterator[None]:
        nonlocal is_open
        yield
        is_open = False

    async def write_record(index: int) -> None:
        await asyncio.sleep(calls[index][1])
        records.append((index, is_open))

    async def call(request: web.Request) -> web.StreamResponse:
        index = int(request.match_info["index"])
        kind, _, has_started = calls[index]
        response = web.StreamResponse()
        try:
            if has_started:
                await response.prepare(request)
                await response.write(b"first")
            arrived.release()
            await asyncio.sleep(0.01 if kind == "ends" else 3600)
            if not has_started:
                await response.prepare(request)
            await response.write(b"last")
            return response
        finally:
            await run_to_end(write_record(index))

    async def run() -> tuple[list[bytes | None], float]:
        nonlocal arrived
        arrived = asyncio.Semaphore(0)
        app = web.Application()
        app.router.add_get("/{index}", call)
        app.cleanup_ctx.append(store)
        finish_requests_on_stop(app, seconds=GRACE)
        runner = web.AppRunner(app, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        host, port = runner.addresses[0][:2]
        async with ClientSession() as session:

            async def body(index: int) -> bytes | None:
                try:
                    async with session.get(f"http://{host}:{port}/{index}") as answer:
                        return await answer.read()
                except ClientError:
                    return None

            clients = [asyncio.create_task(body(index)) for index in range(len(calls))]
            for _ in calls:
                await arrived.acquire()
            begun = asyncio.get_running_loop().time()
            await runner.cleanup()
            return await asyncio.gather(*clients), asyncio.get_running_loop().time() - begun

    arrived = asyncio.Semaphore(0)
    bodies, seconds = asyncio.run(run())
    assert sorted(records) == [(index, True) for index in range(len(calls))]
    for (kind, _, _), body in zip(calls, bodies, strict=True):
        assert (body is not None and body.endswith(b"last")) is (kind == "ends")
    assert seconds < 5


def test_the_grace_of_requests_ends_before_the_orchestrator_kills_the_process() -> None:
    """The model of a stop (TLA+) needs 10 seconds to write the cut calls and to close the service."""
    assert FINISH_REQUESTS_SECONDS + 10 <= DEFAULT_GRACE_TIMEOUT_SECONDS


def test_a_cancelled_request_ends_only_after_the_write_that_it_submitted() -> None:
    """A stop cancels a report or an import whose write is on a thread; the drain then waits for that request."""

    async def run() -> None:
        begun, release, written = asyncio.Event(), threading.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def write() -> None:
            loop.call_soon_threadsafe(begun.set)
            assert release.wait(30)
            written.set()

        routed = RoutedInference(Mock(), None, Mock(), None, Mock())
        request = asyncio.create_task(routed.persist(asyncio.to_thread(write)))
        await begun.wait()
        request.cancel()
        done, _ = await asyncio.wait([request], timeout=0.05)
        assert not done
        release.set()
        await asyncio.wait([request])
        assert request.cancelled() and written.is_set()

    asyncio.run(run())

"""Unit tests for AsyncRolloutScheduler separate limits, shared HTTP session, and drain."""

from __future__ import annotations

import asyncio

import aiohttp
import pytest

from reef.execution.scheduler import AsyncRolloutScheduler


def test_scheduler_validates_limits_and_timeout() -> None:
    for bad in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            AsyncRolloutScheduler(max_sandboxes=bad, max_model_calls=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=bad)  # type: ignore[arg-type]
    for bad_timeout in (0.0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1, request_timeout_seconds=bad_timeout)  # type: ignore[arg-type]


def test_separate_sandbox_and_model_call_limits_and_shared_session() -> None:
    async def run() -> None:
        max_sbx_seen = 0
        max_model_seen = 0
        current_sbx = 0
        current_model = 0
        sessions: list[aiohttp.ClientSession] = []
        sandboxes_filled = asyncio.Event()
        release_sandboxes = asyncio.Event()

        async with AsyncRolloutScheduler(max_sandboxes=2, max_model_calls=4) as scheduler:
            assert scheduler.stats().completed == 0

            async def sandbox_job() -> int:
                nonlocal current_sbx, max_sbx_seen
                current_sbx += 1
                max_sbx_seen = max(max_sbx_seen, current_sbx)
                if current_sbx == 2:
                    sandboxes_filled.set()
                try:
                    await release_sandboxes.wait()
                    return 1
                finally:
                    current_sbx -= 1

            async def model_job(session: aiohttp.ClientSession) -> int:
                nonlocal current_model, max_model_seen
                sessions.append(session)
                current_model += 1
                max_model_seen = max(max_model_seen, current_model)
                try:
                    await asyncio.sleep(0.03)
                    return 2
                finally:
                    current_model -= 1

            sbx_tasks = [scheduler.submit(scheduler.run_sandbox(sandbox_job)) for _ in range(3)]
            await sandboxes_filled.wait()
            # All 4 model calls run concurrently even while sandbox slots are saturated.
            model_results = await asyncio.gather(*(scheduler.run_model_call(model_job) for _ in range(4)))
            assert model_results == [2, 2, 2, 2]
            assert max_model_seen == 4
            assert max_sbx_seen == 2
            assert len({id(s) for s in sessions}) == 1
            assert not sessions[0].closed

            release_sandboxes.set()
            assert await asyncio.gather(*sbx_tasks) == [1, 1, 1]
            stats = scheduler.stats()
            assert stats.completed == 7
            assert stats.failed == 0
            assert stats.cancelled == 0
            assert stats.active_sandboxes == 0
            assert stats.active_model_calls == 0

        assert sessions[0].closed

    asyncio.run(run())


def test_drain_refuses_new_work_finishes_in_grace_and_cancels_stragglers() -> None:
    async def run() -> None:
        scheduler = AsyncRolloutScheduler(max_sandboxes=2, max_model_calls=2)
        await scheduler.open()

        async def fast() -> str:
            await asyncio.sleep(0.02)
            return "ok"

        t_fast = scheduler.submit_sandbox(fast)
        assert await scheduler.drain(1.0) is True
        assert t_fast.result() == "ok"
        assert scheduler.draining is True
        with pytest.raises(RuntimeError, match="closed"):
            await scheduler.run_sandbox(fast)
        with pytest.raises(RuntimeError, match="closed"):
            scheduler.submit(fast())

        # Straggler beyond grace_seconds is cancelled and reported cleanly.
        scheduler2 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        with pytest.raises(ValueError):
            await scheduler2.drain(-0.5)
        with pytest.raises(ValueError):
            await scheduler2.drain(True)  # type: ignore[arg-type]

        async def slow() -> None:
            await asyncio.sleep(10.0)

        t_slow = scheduler2.submit(scheduler2.run_sandbox(slow))
        await asyncio.sleep(0.01)
        assert await scheduler2.drain(0.05) is False
        assert t_slow.cancelled()
        assert scheduler2.stats().cancelled == 1

    asyncio.run(run())


def test_submit_accepted_before_drain_still_runs_and_direct_calls_are_tracked() -> None:
    async def run() -> None:
        scheduler = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        await scheduler.open()
        ran: list[str] = []

        async def sbx() -> str:
            await asyncio.sleep(0.02)
            ran.append("sbx")
            return "sbx"

        # Task accepted via submit(run_sandbox(...)) runs even though drain starts before it executes.
        t_submitted = scheduler.submit(scheduler.run_sandbox(sbx))
        assert await scheduler.drain(1.0) is True
        assert ran == ["sbx"]
        assert t_submitted.result() == "sbx"

        # Direct run_model_call is tracked so drain waits for it before closing the session.
        scheduler2 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        session = await scheduler2.open()
        model_finished = asyncio.Event()

        async def model(sess: aiohttp.ClientSession) -> bool:
            await asyncio.sleep(0.03)
            model_finished.set()
            return sess.closed

        direct_task = asyncio.create_task(scheduler2.run_model_call(model))
        await asyncio.sleep(0.01)
        assert await scheduler2.drain(1.0) is True
        assert model_finished.is_set()
        assert await direct_task is False
        assert session.closed

    asyncio.run(run())


def test_queued_cancellation_is_counted_and_drain_bounds_cleanup_and_closes_on_cancel() -> None:
    async def run() -> None:
        scheduler = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        release = asyncio.Event()
        started = asyncio.Event()

        async def blocker() -> None:
            started.set()
            await release.wait()

        async def queued_op() -> None:
            raise AssertionError("should have been cancelled while queued")

        t1 = scheduler.submit_sandbox(blocker)
        await started.wait()
        t2 = scheduler.submit_sandbox(queued_op)
        await asyncio.sleep(0.01)
        assert scheduler.stats().queued_sandboxes == 1
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2
        assert scheduler.stats().queued_sandboxes == 0
        assert scheduler.stats().cancelled == 1
        release.set()
        await t1

        # Cancelling drain() still closes the HTTP session.
        scheduler2 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        session2 = await scheduler2.open()
        stuck_release = asyncio.Event()

        async def stuck() -> None:
            await stuck_release.wait()

        t_stuck = scheduler2.submit_sandbox(stuck)
        drain_task = asyncio.create_task(scheduler2.drain(5.0))
        await asyncio.sleep(0.01)
        drain_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain_task
        assert session2.closed
        stuck_release.set()
        await t_stuck

        # Unresponsive cleanup after cancel exits within cancel_timeout_seconds and keeps task tracked.
        scheduler3 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        cleanup_release = asyncio.Event()
        cleanup_entered = asyncio.Event()

        async def stubborn() -> None:
            try:
                await asyncio.sleep(10.0)
            finally:
                cleanup_entered.set()
                await cleanup_release.wait()

        t_stubborn = scheduler3.submit_sandbox(stubborn)
        await asyncio.sleep(0.01)
        assert await scheduler3.drain(0.02, cancel_timeout_seconds=0.05) is False
        assert cleanup_entered.is_set()
        assert t_stubborn in scheduler3._tasks
        cleanup_release.set()
        await asyncio.gather(t_stubborn, return_exceptions=True)
        await asyncio.sleep(0)
        assert t_stubborn not in scheduler3._tasks

    asyncio.run(run())


def test_gather_children_immediate_cancel_and_post_drain_closed_guard() -> None:
    async def run() -> None:
        # gather() children of an admitted task keep admission during drain grace.
        scheduler = AsyncRolloutScheduler(max_sandboxes=2, max_model_calls=2)
        await scheduler.open()
        started = asyncio.Event()

        async def child(value: int) -> int:
            await asyncio.sleep(0.02)
            return value

        async def rollout() -> list[int]:
            started.set()
            await asyncio.sleep(0.02)
            return list(
                await asyncio.gather(scheduler.run_sandbox(lambda: child(1)), scheduler.run_sandbox(lambda: child(2)))
            )

        t_rollout = scheduler.submit(rollout())
        await started.wait()
        assert await scheduler.drain(1.0) is True
        assert t_rollout.result() == [1, 2]
        assert scheduler._counted_cancels == set()

        # Immediate cancellation before first event-loop step is counted once.
        scheduler2 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        t_immediate = scheduler2.submit(scheduler2.run_sandbox(lambda: child(3)))
        t_immediate.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_immediate
        assert scheduler2.stats().cancelled == 1

        # Retained tasks cannot reopen HTTP or run new work after drain finalization.
        scheduler3 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        await scheduler3.open()
        release = asyncio.Event()
        reopen_error: list[BaseException] = []

        async def stubborn_model() -> None:
            try:
                await asyncio.sleep(10.0)
            finally:
                await release.wait()
                try:
                    await scheduler3.run_model_call(lambda s: child(4))
                except BaseException as exc:
                    reopen_error.append(exc)

        t_stubborn = scheduler3.submit(stubborn_model())
        await asyncio.sleep(0.01)
        assert await scheduler3.drain(0.02, cancel_timeout_seconds=0.05) is False
        release.set()
        await asyncio.gather(t_stubborn, return_exceptions=True)
        assert len(reopen_error) == 1 and isinstance(reopen_error[0], RuntimeError)
        assert scheduler3._session is None

    asyncio.run(run())


def test_drain_does_not_recancel_cleanup_handles_reentrant_child_and_concurrent_drains() -> None:
    async def run() -> None:
        # Admitted child already cancelled by drain can run sandbox cleanup without a second cancel.
        scheduler = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        cleanup_steps: list[str] = []
        started = asyncio.Event()

        async def child_with_cleanup() -> None:
            async def slow_op() -> None:
                started.set()
                await asyncio.sleep(10.0)

            async def cleanup_op() -> None:
                cleanup_steps.append("start")
                await asyncio.sleep(0.02)
                cleanup_steps.append("done")

            try:
                await scheduler.run_sandbox(slow_op)
            finally:
                await scheduler.run_sandbox(cleanup_op)

        async def parent() -> None:
            await asyncio.gather(child_with_cleanup())

        task = scheduler.submit(parent())
        await started.wait()
        assert await scheduler.drain(0.03, cancel_timeout_seconds=1.0) is False
        assert cleanup_steps == ["start", "done"]
        await asyncio.gather(task, return_exceptions=True)

        # Child that re-admits work before drain resumes does not end the grace wait early.
        scheduler2 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        completed_ops: list[int] = []
        child_tasks: list[asyncio.Task[None]] = []
        child_started = asyncio.Event()

        async def looping_child() -> None:
            for index in range(3):

                async def op(i: int = index) -> None:
                    child_started.set()
                    await asyncio.sleep(0.03)
                    completed_ops.append(i)

                await scheduler2.run_sandbox(op)

        async def parent2() -> None:
            child_tasks.append(asyncio.create_task(looping_child()))

        task2 = scheduler2.submit(parent2())
        await child_started.wait()
        assert task2.done()
        assert await scheduler2.drain(1.0) is True
        assert completed_ops == [0, 1, 2]
        await asyncio.gather(*child_tasks)

        # Overlapping drain() calls both wake when tracked work finishes instead of waiting for grace timeout.
        scheduler3 = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)

        async def short_op() -> None:
            await asyncio.sleep(0.03)

        t_short = scheduler3.submit_sandbox(short_op)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        drain_one = asyncio.create_task(scheduler3.drain(2.0))
        await asyncio.sleep(0)
        drain_two = asyncio.create_task(scheduler3.drain(2.0))
        results = await asyncio.gather(drain_one, drain_two)
        elapsed = loop.time() - t0
        assert results == [True, True]
        assert elapsed < 0.5
        assert t_short.done()

    asyncio.run(run())


def test_external_sandbox_semaphore_and_run_sandbox_once() -> None:
    async def run() -> None:
        shared = asyncio.Semaphore(1)
        scheduler = AsyncRolloutScheduler(max_sandboxes=4, max_model_calls=2, sandbox_semaphore=shared)
        active = 0
        peak = 0

        async def work() -> int:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return 1

        results = await asyncio.gather(
            scheduler.run_sandbox(work),
            scheduler.run_sandbox(work),
            scheduler.run_sandbox(work),
        )
        assert results == [1, 1, 1]
        assert peak == 1
        assert scheduler.stats().completed == 3

        calls: dict[str, int] = {"a": 0, "b": 0}

        async def build(key: str) -> str:
            calls[key] += 1
            await asyncio.sleep(0.01)
            return f"built-{key}"

        once_results = await asyncio.gather(
            scheduler.run_sandbox_once("a", lambda: build("a")),
            scheduler.run_sandbox_once("a", lambda: build("a")),
            scheduler.run_sandbox_once("b", lambda: build("b")),
        )
        assert once_results == ["built-a", "built-a", "built-b"]
        assert calls == {"a": 1, "b": 1}
        assert await scheduler.drain(1.0) is True

        with pytest.raises(TypeError, match=r"asyncio\.Semaphore"):
            AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1, sandbox_semaphore="bad")  # type: ignore[arg-type]

    asyncio.run(run())


def test_external_sandbox_semaphore_preserves_max_sandboxes_bound() -> None:
    async def run() -> None:
        shared = asyncio.Semaphore(3)
        scheduler = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=2, sandbox_semaphore=shared)
        active = 0
        peak = 0

        async def work() -> int:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return 1

        results = await asyncio.gather(
            scheduler.run_sandbox(work),
            scheduler.run_sandbox(work),
            scheduler.run_sandbox(work),
        )
        assert results == [1, 1, 1]
        assert peak == 1
        assert scheduler.stats().completed == 3
        assert await scheduler.drain(1.0) is True

    asyncio.run(run())


def test_run_sandbox_once_shields_from_waiter_cancellation() -> None:
    async def run() -> None:
        scheduler = AsyncRolloutScheduler(max_sandboxes=2, max_model_calls=1)
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def build() -> str:
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "ok"

        first = asyncio.create_task(scheduler.run_sandbox_once("k", build))
        second = asyncio.create_task(scheduler.run_sandbox_once("k", build))
        await started.wait()

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        release.set()
        assert await second == "ok"
        assert await scheduler.run_sandbox_once("k", build) == "ok"
        assert calls == 1
        assert await scheduler.drain(1.0) is True

    asyncio.run(run())


def test_run_sandbox_once_evicts_cancelled_shared_task() -> None:
    async def run() -> None:
        scheduler = AsyncRolloutScheduler(max_sandboxes=1, max_model_calls=1)
        started = asyncio.Event()
        never = asyncio.Event()

        async def stuck() -> str:
            started.set()
            await never.wait()
            return "never"

        waiter = asyncio.create_task(scheduler.run_sandbox_once("k", stuck))
        await started.wait()
        drained = await scheduler.drain(0.0, cancel_timeout_seconds=1.0)
        assert drained is False
        with pytest.raises(asyncio.CancelledError):
            await waiter
        with pytest.raises(RuntimeError, match="closed"):
            await scheduler.run_sandbox_once("k", stuck)

    asyncio.run(run())

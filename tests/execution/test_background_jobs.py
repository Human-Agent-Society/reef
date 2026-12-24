"""A background job worker runs its jobs on a thread, and cancels and closes them."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.support.cancellation import cancel_twice
from tests.support.polling import wait_for_value, wait_until

from reef.execution.jobs import (
    JOB_LISTENER,
    BackgroundJobRunner,
    BackgroundJobWorker,
    Failed,
    JobContext,
    JobListener,
    SupportsReceipt,
)
from reef.execution.sandbox.process import LocalExecutor


pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class StubJob(SupportsReceipt):
    receipt: str


@dataclass(frozen=True)
class StubAnswer(SupportsReceipt):
    receipt: str


class StubAnswers(BackgroundJobRunner):
    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        return StubAnswer(job.receipt)


class CrashingStub(BackgroundJobRunner):
    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        raise RuntimeError("boom")


def test_worker_resolves_a_crashing_runner_as_failed() -> None:
    worker = BackgroundJobWorker(CrashingStub(), thread_name="test-jobs")
    assert worker.submit(StubJob("r1"))
    try:
        assert wait_for_value(lambda: worker.poll() or None) == [Failed("r1")]
    finally:
        worker.close()


class BlockingJobRunner(BackgroundJobRunner):
    """A runner with a cooperative or deliberately delayed cancellation path."""

    def __init__(self, *, defer_cancellation: bool = False) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.cancelled = threading.Event()
        self.defer_cancellation = defer_cancellation
        self.calls: list[str] = []

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        self.calls.append(job.receipt)
        self.started.set()
        try:
            while not self.release.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.defer_cancellation:
                while not self.release.is_set():
                    await asyncio.sleep(0.01)
            raise
        return SupportsReceipt(job.receipt)


def test_worker_cancels_queued_jobs_without_running_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reef.execution.jobs.CLOSE_GRACE_S", 0.01)
    runner = BlockingJobRunner()
    worker = BackgroundJobWorker(runner, thread_name="queue-close", concurrency=1)
    try:
        assert worker.submit(SupportsReceipt("running"))
        assert runner.started.wait(5)
        assert worker.submit(SupportsReceipt("queued"))
    finally:
        worker.close()
    assert runner.calls == ["running"]
    results = worker.poll()
    assert sorted(result.receipt for result in results) == ["queued", "running"]
    assert all(isinstance(result, Failed) for result in results)
    assert worker.poll() == []
    assert worker.wait_closed(0)


def test_worker_reports_incomplete_close_until_runner_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reef.execution.jobs.CLOSE_GRACE_S", 0.01)
    runner = BlockingJobRunner(defer_cancellation=True)
    worker = BackgroundJobWorker(runner, thread_name="deferred-close")
    try:
        worker.submit(SupportsReceipt("job"))
        assert runner.started.wait(5)
        worker.request_stop()
        assert runner.cancelled.wait(5)
        assert not worker.wait_closed(0.01)
        assert worker.poll() == []
        assert not worker.submit(SupportsReceipt("late"))
    finally:
        runner.release.set()
        worker.close()
    assert worker.poll() == [Failed("job")]
    assert worker.wait_closed(0)


class ProcessJobRunner(BackgroundJobRunner):
    """Run a local process that ignores SIGTERM, and leave its cleanup to the worker."""

    def __init__(self, root: Path) -> None:
        self.root = root

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        program = (
            "import os,pathlib,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(60)"
        )
        await asyncio.to_thread(
            LocalExecutor().launch,
            [sys.executable, "-c", program],
            root=self.root,
            workspace=self.root,
            env={},
            timeout=60,
        )
        return SupportsReceipt(job.receipt)


class ProcessObserver(JobListener):
    """Records whether the process of ``pid_file`` still exists when the job's result is out."""

    def __init__(self, pid_file: Path) -> None:
        self.pid_file = pid_file
        self.process_exists: list[bool] = []

    def job_ended(self) -> None:
        try:
            os.kill(int(self.pid_file.read_text()), 0)
        except ProcessLookupError:
            self.process_exists.append(False)
        else:
            self.process_exists.append(True)


def test_worker_reaps_executor_process_before_publishing_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.execution.jobs.CLOSE_GRACE_S", 0.01)
    monkeypatch.setattr("reef.execution.jobs.PROCESS_CLOSE_GRACE_S", 0.2)
    pid_file = tmp_path / "pid"
    observer = ProcessObserver(pid_file)
    worker = BackgroundJobWorker(ProcessJobRunner(tmp_path), thread_name="process-close")
    listener = JOB_LISTENER.set(observer)
    try:
        worker.submit(SupportsReceipt("job"))
    finally:
        JOB_LISTENER.reset(listener)
    try:
        # write_text makes the file before it writes the pid: wait for the pid, not for the file.
        wait_until(lambda: pid_file.exists() and bool(pid_file.read_text()))
    finally:
        worker.close()
    assert worker.poll() == [Failed("job")]
    assert observer.process_exists == [False]


class SaturatedJobRunner(BackgroundJobRunner):
    """A one-thread executor held by a job until cancellation releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        pending = asyncio.create_task(asyncio.to_thread(self.release.wait))
        self.started.set()
        try:
            await asyncio.shield(pending)
        finally:
            self.release.set()
            await pending
        return SupportsReceipt(job.receipt)


def test_worker_shutdown_does_not_need_an_available_executor_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("reef.execution.jobs.CLOSE_GRACE_S", 0.01)
    runner = SaturatedJobRunner()
    worker = BackgroundJobWorker(runner, thread_name="saturated-worker", concurrency=1)
    try:
        worker.submit(SupportsReceipt("job"))
        assert runner.started.wait(5)
        worker.request_stop()
        assert worker.wait_closed(3)
        assert worker.poll() == [Failed("job")]
    finally:
        runner.release.set()
        worker.close()


def test_repeated_receipts_are_distinct_submissions() -> None:
    worker = BackgroundJobWorker(StubAnswers(), thread_name="repeated-receipts")
    assert worker.submit(StubJob("same"))
    assert worker.submit(StubJob("same"))
    results: list[SupportsReceipt] = []
    try:
        for _ in range(2):
            if len(results) < 2:
                results.extend(wait_for_value(lambda: worker.poll() or None))
        assert results == [StubAnswer("same"), StubAnswer("same")]
        assert worker.poll() == []
    finally:
        worker.close()


def test_worker_lifecycle_wait_can_start_before_stop() -> None:
    from reef.execution.lifecycle import Execution

    worker = BackgroundJobWorker(StubAnswers(), thread_name="lifecycle-wait")
    lifecycle: Execution = worker
    assert not lifecycle.wait_closed(0)
    with ThreadPoolExecutor() as pool:
        waiting = pool.submit(lifecycle.wait_closed, None)
        lifecycle.request_stop()
        lifecycle.request_stop()
        assert waiting.result(timeout=5)
    assert not worker.submit(SupportsReceipt("closed"))


class ContextJobRunner(BlockingJobRunner):
    """Expose a running job's context to test cancellation through Execution."""

    def __init__(self) -> None:
        super().__init__()
        self.context: JobContext | None = None

    async def run_in_context(self, job: SupportsReceipt, context: JobContext) -> SupportsReceipt:
        self.context = context
        return await self.run(job)


def test_job_execution_can_stop_without_stopping_its_worker() -> None:
    from reef.execution.lifecycle import Execution

    runner = ContextJobRunner()
    worker = BackgroundJobWorker(runner, thread_name="individual-job")
    try:
        assert worker.submit(SupportsReceipt("first"))
        assert runner.started.wait(5)
        assert runner.context is not None
        execution: Execution = runner.context
        execution.request_stop()
        assert execution.wait_closed(5)
        assert runner.cancelled.is_set()
        assert not worker.closed
        runner.release.set()
        assert worker.submit(SupportsReceipt("second"))
        wait_until(lambda: "second" in runner.calls)
    finally:
        worker.close()
    results = worker.poll()
    assert Failed("first") in results
    assert SupportsReceipt("second") in results


def test_a_job_that_is_cancelled_twice_finishes_after_its_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    context = JobContext()
    release = threading.Event()
    monkeypatch.setattr(context.processes, "wait_closed", lambda: release.wait(10))

    async def run() -> None:
        finishing = asyncio.create_task(context.finish())
        await asyncio.sleep(0)
        try:
            await cancel_twice(finishing)
            assert not context.finished.is_set()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await finishing

    asyncio.run(run())
    assert context.wait_closed(0)

"""Harbor trials on several event loops of one process: the shared build lock and litellm's logging worker."""

from __future__ import annotations

import asyncio
import gc
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from litellm.litellm_core_utils import logging_worker

from reef.core.evaluation.policy import RolloutRequest
from reef.core.work.evaluation import EVALUATIONS_QUEUE
from reef.harness.harbor import event_loops
from reef.harness.harbor.event_loops import LoopFreeLocks, ThreadLoggingWorker, end_rollout_loop, use_rollout_loops
from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow, TaskLab, TaskRolloutRunner
from tests.support.coordination import memory_coordination
from tests.support.rollout_worker import OpenEndpoints, ServedWorker, add_rollout, rollout


@pytest.fixture(autouse=True)
def harbor_and_litellm_as_imported(monkeypatch) -> None:
    """Harbor's own lock map and litellm's own logging worker, as a new process has them, and as it was after the
    test."""
    monkeypatch.setattr(DockerEnvironment, "_image_build_locks", {})
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", logging_worker.LoggingWorker())


class BuildingLab:
    """reef-eval's ``Lab``, whose trial only builds the task's image: it holds Harbor's build lock as
    ``DockerEnvironment.start`` does."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.store = SimpleNamespace(_conn=sqlite3.connect(":memory:"))

    async def run(self, task: str, agent: dict[str, object], **options: object) -> SimpleNamespace:
        async with DockerEnvironment._image_build_locks.setdefault(task, asyncio.Lock()):
            await asyncio.sleep(0.02)
        return SimpleNamespace(tags={}, rewards={"reward": 1.0}, uri=None)


def test_rollouts_of_one_task_on_several_loops_all_run_also_in_a_later_evaluation(tmp_path: Path, monkeypatch) -> None:
    # An evaluation worker runs each rollout with ``asyncio.run`` on the thread of a slot. Harbor's own lock failed the
    # rollouts that waited for a build of the same task or left them waiting, and stayed bound to the first loop for
    # later evaluations.
    # The source suite installs no reef-eval; the installed-wheel suite has it.
    reef_eval = pytest.importorskip("reef_eval")
    monkeypatch.setattr(reef_eval, "Lab", BuildingLab)
    lab = ReefEvalLab(tmp_path)

    def rollout(index: int) -> RolloutRow:
        trial = lab.run(tmp_path / "task", {"name": "nop"}, key=str(index), tags={}, overrides={})
        return asyncio.run(asyncio.wait_for(trial, 10))

    with ThreadPoolExecutor(max_workers=4) as slots:
        for _ in range(2):
            assert list(slots.map(rollout, range(4))) == [RolloutRow({"reward": 1.0})] * 4


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="lists the open files of the process")
@given(outcomes=st.lists(st.sampled_from(["reward", "error", "raise"]), min_size=1, max_size=6))
@hypothesis_settings(max_examples=20, deadline=None)
@pytest.mark.property
def test_an_ended_rollout_keeps_no_connection_to_the_results(outcomes: list[str]) -> None:
    """Without it, overlapping rollouts ran out of open files before the garbage collector closed the connections."""
    reef_eval = pytest.importorskip("reef_eval")
    executors = pytest.importorskip("reef_eval.executors")

    class Executor:
        def __init__(self, trials_dir: Path) -> None:
            self.trials_dir = trials_dir

        async def execute(self, spec) -> object:
            outcome = Path(spec.task).name
            if outcome == "raise":
                raise OSError("the trial failed")
            return executors.EpisodeResult(rewards={"reward": 1.0}, error="failed" if outcome == "error" else None)

    async def rollouts(root: Path) -> list:
        lab = ReefEvalLab(root)
        runs = (
            lab.run(root / outcome, {"name": "nop"}, key=str(i), tags={}, overrides={})
            for i, outcome in enumerate(outcomes)
        )
        return await asyncio.gather(*runs, return_exceptions=True)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(reef_eval.lab, "HarborExecutor", Executor)
        root = Path(directory).resolve()
        gc.disable()
        try:
            rows = asyncio.run(rollouts(root))
            opened = [os.path.realpath(entry) for entry in Path("/proc/self/fd").glob("*")]
        finally:
            gc.enable()
    expected = {"reward": "", "error": "failed", "raise": "the trial failed"}
    ended = [str(row) if isinstance(row, OSError) else row.error for row in rows]
    assert ended == [expected[outcome] for outcome in outcomes]
    assert [isinstance(row, RolloutRow) for row in rows] == [outcome != "raise" for outcome in outcomes]
    assert not [path for path in opened if path.startswith(str(root))]


def build_on_own_loops(locks: dict, rollouts: int) -> tuple[list[BaseException], int]:
    """Rollouts of one task on loops of their own threads, each holding Harbor's build lock of the task's image as
    ``DockerEnvironment.start`` does. Returns the errors and the most holders at one time."""
    errors: list[BaseException] = []
    holders, most, guard = 0, 0, threading.Lock()

    async def build() -> None:
        nonlocal holders, most
        async with locks.setdefault("traffic-generated-tasks-fail-x", asyncio.Lock()):
            with guard:
                holders += 1
                most = max(most, holders)
            await asyncio.sleep(0.02)
            with guard:
                holders -= 1

    def rollout() -> None:
        try:
            asyncio.run(build())
        except RuntimeError as error:
            errors.append(error)

    threads = [threading.Thread(target=rollout) for _ in range(rollouts)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors, most


def test_rollouts_on_their_own_loops_share_harbors_image_build_lock() -> None:
    # Harbor's own ``asyncio.Lock`` raises "is bound to a different event loop" for a waiter of a second loop, or
    # leaves it waiting for good; Reef's locks hold one build at a time, and every rollout builds.
    use_rollout_loops()
    assert isinstance(DockerEnvironment._image_build_locks, LoopFreeLocks)
    errors, most = build_on_own_loops(DockerEnvironment._image_build_locks, 8)
    assert errors == [] and most == 1


def log_on_own_loops(threads: int, rollouts: int, calls: int) -> tuple[list[object], list[tuple[int, int, int]]]:
    """Rollouts on loops of their own, ``rollouts`` one after another on each of ``threads`` threads, as
    Slime's ``on_own_loop`` runs them. Each model call queues a success callback on litellm's process worker, as litellm does
    after each completion. Returns the errors that the loops report and the callbacks that ran."""
    errors: list[object] = []
    ran: list[tuple[int, int, int]] = []
    guard = threading.Lock()

    async def success_callback(call: tuple[int, int, int]) -> None:
        await asyncio.sleep(0)
        with guard:
            ran.append(call)

    async def rollout(thread: int, index: int) -> None:
        asyncio.get_running_loop().set_exception_handler(
            lambda _, context: errors.append(context.get("exception") or context["message"])
        )
        for call in range(calls):
            await asyncio.sleep(0.001)
            logging_worker.GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                success_callback((thread, index, call))
            )
        # The rollout ends as soon as its last model call returns: its callback is still queued.

    def run(thread: int) -> None:
        for index in range(rollouts):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(rollout(thread, index))
            finally:
                # As Slime's ``on_own_loop`` does.
                end_rollout_loop(loop)

    workers = [threading.Thread(target=run, args=(thread,)) for thread in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    return errors, ran


def test_rollouts_on_their_own_loops_share_litellms_logging_worker() -> None:
    # litellm's one worker of the process moves its queue to the loop of each caller: concurrent loops took it from
    # each other and logged "is bound to a different event loop", "cannot reuse already awaited coroutine" and "Task
    # was destroyed but it is pending!". With a worker for each thread, each callback runs once and no loop errs, also
    # the callback of a rollout's last call, which is still queued when the rollout ends.
    use_rollout_loops()
    use_rollout_loops()
    assert isinstance(logging_worker.GLOBAL_LOGGING_WORKER, ThreadLoggingWorker)
    errors, ran = log_on_own_loops(threads=8, rollouts=10, calls=3)
    assert errors == []
    assert sorted(ran) == [(thread, index, call) for thread in range(8) for index in range(10) for call in range(3)]


def test_the_thread_logging_worker_gives_litellms_discard_callback_to_the_worker_of_its_thread(monkeypatch) -> None:
    # litellm passes ``on_discard`` with each success callback (from 1.115.0); a worker that dropped it raised
    # TypeError at each logged model call.
    queued: list[tuple[object, object]] = []
    monkeypatch.setattr(
        logging_worker.LoggingWorker,
        "ensure_initialized_and_enqueue",
        lambda self, coroutine, on_discard=None: queued.append((coroutine, on_discard)),
    )

    async def success_callback() -> None:
        return None

    def released() -> None:
        return None

    coroutine = success_callback()
    ThreadLoggingWorker().ensure_initialized_and_enqueue(coroutine, on_discard=released)
    coroutine.close()
    assert queued == [(coroutine, released)]


class LoggingLab(TaskLab):
    """A lab whose trial makes one litellm call: litellm's success callback starts, and still runs when the trial ends.

    ``ended`` counts the callbacks that ran to their end. With ``error``, the trial raises it. With ``held``, the trial
    sets that event and then runs until it is cancelled. With ``installs`` false, the lab leaves litellm's logging worker
    as it finds it, as a lab other than ``ReefEvalLab`` can.
    """

    def __init__(
        self, error: Exception | None = None, held: threading.Event | None = None, *, installs: bool = True
    ) -> None:
        self.error = error
        self.held = held
        self.installs = installs
        self.ended = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        if self.installs:
            use_rollout_loops()
        started = asyncio.Event()

        async def success_callback() -> None:
            started.set()
            await asyncio.sleep(0.05)
            self.ended += 1

        logging_worker.GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(success_callback())
        await started.wait()
        if self.error is not None:
            raise self.error
        if self.held is not None:
            self.held.set()
            await asyncio.Event().wait()
        return RolloutRow(rewards={"reward": 1.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def logging_runner(work_dir: Path, lab: LoggingLab) -> tuple[TaskRolloutRunner, Path]:
    """A runner of ``lab`` for an agent without a model, and a task directory for it."""
    task = work_dir / "task"
    task.mkdir()
    (task / "task.toml").write_text("")
    runner = TaskRolloutRunner(
        reef_url=None,
        scenario="s",
        model=None,
        work_dir=work_dir / "work",
        agent={"name": "x"},
        is_reporting=False,
        is_unrecorded=True,
        lab=lab,
    )
    return runner, task


@pytest.mark.parametrize("installs", [True, False], ids=["lab-installs-the-worker", "lab-leaves-the-worker"])
def test_a_runner_lets_the_logging_callbacks_of_its_trials_end_before_its_loop_closes(
    tmp_path: Path, installs: bool
) -> None:
    # ``asyncio.run`` cancels a callback that still runs, and litellm starts only an unstarted one again: a request to a
    # tracing service was cut off for good.
    lab = LoggingLab(installs=installs)
    runner, task = logging_runner(tmp_path, lab)
    assert runner.run(task).reward == 1.0
    assert lab.ended == 1
    request = RolloutRequest(runner.harness, runner.policy_model, str(task))
    assert [ran.reward for ran in runner.run_rollouts([request, request])] == [1.0, 1.0]
    assert lab.ended == 3


def test_a_runner_lets_the_logging_callbacks_end_also_when_a_trial_raises(tmp_path: Path) -> None:
    lab = LoggingLab(error=RuntimeError("the lab is gone"))
    runner, task = logging_runner(tmp_path, lab)
    with pytest.raises(RuntimeError, match="the lab is gone"):
        runner.run(task)
    assert lab.ended == 1


class FailingBatchLab(LoggingLab):
    """A ``LoggingLab`` whose first trial raises. Each later trial waits in ``running`` until it is cancelled."""

    def __init__(self) -> None:
        super().__init__(error=RuntimeError("the lab is gone"))
        self.running = 0
        self.running_at_callback_end: list[int] = []
        self.trials = 0

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        self.trials += 1
        if self.trials > 1:
            self.running += 1
            try:
                await asyncio.Event().wait()
            finally:
                self.running -= 1

        async def success_callback() -> None:
            await asyncio.sleep(0.05)
            self.running_at_callback_end.append(self.running)

        use_rollout_loops()
        logging_worker.GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(success_callback())
        return await super().run(task_path, agent, key=key, tags=tags, overrides=overrides)


def test_the_other_rollouts_of_a_failed_batch_stop_before_the_wait_for_logging_callbacks(tmp_path: Path) -> None:
    # They would call the model, and could report a score, for a batch that has already failed.
    lab = FailingBatchLab()
    runner, task = logging_runner(tmp_path, lab)
    runner.concurrency = 2
    request = RolloutRequest(runner.harness, runner.policy_model, str(task))
    with pytest.raises(RuntimeError, match="the lab is gone"):
        runner.run_rollouts([request] * 3)
    assert (lab.running_at_callback_end, lab.ended) == ([0], 1)


def test_a_runner_returns_its_rollout_when_a_logging_callback_runs_past_the_limit(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    monkeypatch.setattr(event_loops, "LOGGING_FLUSH_SECONDS", 0.01)
    lab = LoggingLab()
    runner, task = logging_runner(tmp_path, lab)
    assert runner.run(task).reward == 1.0
    assert lab.ended == 0
    assert "the logging callbacks of a rollout did not end within 0.01 seconds" in caplog.text


def logging_worker_of(root: Path, lab: LoggingLab, **settings: object) -> ServedWorker:
    """An evaluation worker of ``lab`` whose queue holds one rollout without a model, so the lab's trial needs no call
    through Reef to be scored."""
    queue = memory_coordination().work_queue
    agent = {"name": "oracle"}
    add_rollout(queue, replace(rollout(), artifact_id=None, component=None, model=None, selection={}, agent=agent))
    return ServedWorker(queue, OpenEndpoints(root), worker_id="w", lab=lab, poll_seconds=0.01, **settings)


@pytest.mark.parametrize("installs", [True, False], ids=["lab-installs-the-worker", "lab-leaves-the-worker"])
def test_an_evaluation_worker_lets_the_logging_callbacks_of_a_trial_end_before_its_loop_closes(
    tmp_path: Path, installs: bool
) -> None:
    lab = LoggingLab(installs=installs)
    worker = logging_worker_of(tmp_path, lab)
    assert worker.run_once()
    assert lab.ended == 1
    [item] = worker.queue.items(EVALUATIONS_QUEUE)
    assert item.state == "finished"


def test_an_evaluation_worker_lets_the_logging_callbacks_end_also_when_a_trial_raises(tmp_path: Path) -> None:
    lab = LoggingLab(error=RuntimeError("the lab is gone"))
    worker = logging_worker_of(tmp_path, lab)
    assert worker.run_once()
    assert lab.ended == 1
    [item] = worker.queue.items(EVALUATIONS_QUEUE)
    assert (item.state, item.error) == ("queued", "RuntimeError: the lab is gone")


def test_a_stop_ends_the_wait_for_logging_callbacks_and_keeps_the_finished_rollout(
    tmp_path: Path, monkeypatch
) -> None:
    # A process manager can kill the worker soon after its stop, and the score is not stored yet. The wait ends when the
    # stop begins, not at the end of the finish timeout.
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
    waiting, ended = threading.Event(), []

    async def endless_flush() -> None:
        waiting.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 30)
        finally:
            ended.append(asyncio.current_task().cancelling())

    monkeypatch.setattr(event_loops, "flush_logging_callbacks", endless_flush)
    worker = logging_worker_of(tmp_path, LoggingLab(), on_stop="finish", finish_timeout_s=3600.0)
    worker.start()
    try:
        assert waiting.wait(30)
    finally:
        worker.stop()
    assert not worker.rollouts_cancelled.is_set()
    [item] = worker.queue.items(EVALUATIONS_QUEUE)
    assert (item.state, ended) == ("finished", [1])


def test_a_stopped_evaluation_worker_hands_its_rollout_back_without_a_wait_for_logging_callbacks(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("reef.evaluation.service.lease.LEASE_CHECK_S", 0.01)
    flushes: list[None] = []

    async def flush() -> None:
        flushes.append(None)

    monkeypatch.setattr(event_loops, "flush_logging_callbacks", flush)
    lab = LoggingLab(held=threading.Event())
    worker = logging_worker_of(tmp_path, lab)
    worker.start()
    try:
        assert lab.held.wait(30)
    finally:
        worker.stop()
    [item] = worker.queue.items(EVALUATIONS_QUEUE)
    assert (item.state, item.error, flushes) == ("queued", "the worker stopped", [])

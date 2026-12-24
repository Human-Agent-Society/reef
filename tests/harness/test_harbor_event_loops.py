"""Harbor trials on several event loops of one process: the shared build lock and litellm's logging worker."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from litellm.litellm_core_utils import logging_worker

from reef.harness.harbor.event_loops import LoopFreeLocks, ThreadLoggingWorker, end_rollout_loop, use_rollout_loops
from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow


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

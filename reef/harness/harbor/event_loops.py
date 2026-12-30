"""Harbor trials on event loops of their own, several at a time in one process.

Reef runs each rollout with its own event loop, on a thread of an evaluation worker or a training job. Harbor and
litellm keep one ``asyncio`` object for the whole process: Harbor a build lock for each image, litellm a queue of
logging callbacks. Neither works for loops that run at the same time on several threads. ``use_rollout_loops`` replaces
both with objects that every loop can use. ``ReefEvalLab``, ``TaskRolloutRunner``'s own loops and the evaluation
worker call it before each trial. Other code that starts Harbor's trials on several loops of one process calls it
first. Code that owns the loop of a trial awaits ``flush_logging_callbacks`` before the loop closes, or ends the loop
with ``end_rollout_loop``.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine

from harbor.environments.docker.docker import DockerEnvironment
from litellm.litellm_core_utils import logging_worker
from litellm.litellm_core_utils.logging_worker import LoggingWorker

logger = logging.getLogger(__name__)

#: How often a rollout that waits for a lock of another loop looks again.
LOCK_POLL_SECONDS = 0.2
#: How long the end of a rollout's own loop waits for the logging callbacks that the rollout's model calls queued.
LOGGING_FLUSH_SECONDS = 10.0
#: Held while ``use_rollout_loops`` replaces the objects, so that two first trials install one set.
INSTALL_LOCK = threading.Lock()


class LoopFreeLock:
    """A lock that a coroutine on any event loop can take: one holder at a time in the process.

    Values: ``lock`` is the ``threading.Lock`` that it holds. Purpose: a waiter polls it without blocking its loop's
    thread, so a cancel of the waiting rollout ends the wait at once.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()

    async def __aenter__(self) -> None:
        while not self.lock.acquire(blocking=False):  # noqa: ASYNC110  # threading.Lock across event loops
            await asyncio.sleep(LOCK_POLL_SECONDS)

    async def __aexit__(self, *_: object) -> None:
        self.lock.release()


class LoopFreeLocks(dict[str, LoopFreeLock]):
    """Harbor's image build locks, one ``LoopFreeLock`` for each image, whatever lock Harbor offers.

    Harbor's ``DockerEnvironment`` keeps one ``asyncio.Lock`` for each image name in the whole process
    (``_image_build_locks``), so that one build of an image runs at a time. An ``asyncio.Lock`` binds itself to the first
    loop that waits on it: a second rollout of a task whose image builds, on another loop, raises "is bound to a different
    event loop" and gives no score. The lock stays bound, so later rollouts of the task fail in the same way.
    """

    def __init__(self) -> None:
        super().__init__()
        self.guard = threading.Lock()

    def setdefault(self, key: str, default: object = None) -> LoopFreeLock:
        with self.guard:
            return super().setdefault(key, LoopFreeLock())


class ThreadLoggingWorker(LoggingWorker):
    """litellm's logging worker of the process, that queues each callback on a ``LoggingWorker`` of the calling thread.

    Values: ``workers`` maps the ident of each thread that queued a callback to that thread's own ``LoggingWorker``.
    Purpose: litellm queues the success callback of each model call on ``GLOBAL_LOGGING_WORKER``, one worker for the
    whole process. Its queue and worker task belong to one event loop, and it moves them to the loop of each new caller.
    Loops that run at the same time on several threads take the queue from each other: litellm logs "is bound to a
    different event loop", "cannot reuse already awaited coroutine" and "Task was destroyed but it is pending!", and
    loses callbacks. A thread runs its loops one after another, and litellm's worker supports that.
    """

    def __init__(self) -> None:
        super().__init__()
        self.workers: dict[int, LoggingWorker] = {}
        self.guard = threading.Lock()

    def ensure_initialized_and_enqueue(
        self, async_coroutine: Coroutine[object, None, None], on_discard: Callable[[], None] | None = None
    ) -> None:
        """Queue ``async_coroutine`` on the worker of the calling thread. litellm passes ``on_discard`` with a success
        callback that holds a sync callback back; the worker calls it when it drops the coroutine unrun."""
        thread = threading.get_ident()
        with self.guard:
            if thread not in self.workers:
                self.workers[thread] = LoggingWorker()  # each LoggingWorker registers a flush at exit
            worker = self.workers[thread]
        worker.ensure_initialized_and_enqueue(async_coroutine, on_discard)

    def thread_worker(self) -> LoggingWorker | None:
        """The ``LoggingWorker`` of the calling thread, or None when the thread queued no callback."""
        with self.guard:
            return self.workers.get(threading.get_ident())


async def flush_logging_callbacks() -> None:
    """Wait until the logging callbacks that the calling thread's model calls queued have ended, for up to
    ``LOGGING_FLUSH_SECONDS``. The owner of a rollout's loop awaits it on that loop, after the rollout.

    The worker's task belongs to the loop. A callback that still runs when the loop closes is cancelled for good, and
    one that is still queued waits for the next loop of the thread or the end of the process.
    """
    worker = logging_worker.GLOBAL_LOGGING_WORKER
    thread_worker = worker.thread_worker() if isinstance(worker, ThreadLoggingWorker) else None
    if thread_worker is None:
        return
    try:
        await asyncio.wait_for(thread_worker.flush(), LOGGING_FLUSH_SECONDS)
    except TimeoutError:
        logger.warning(
            "the logging callbacks of a rollout did not end within %s seconds; the rest are dropped",
            LOGGING_FLUSH_SECONDS,
        )


def end_rollout_loop(loop: asyncio.AbstractEventLoop) -> None:
    """End ``loop``, the loop of one rollout, on the thread that ran it.

    First the logging callbacks of the rollout's model calls end (``flush_logging_callbacks``). Then the tasks that the
    rollout left (an agent or an SDK can leave some) are cancelled, and the loop closes.
    """
    loop.run_until_complete(flush_logging_callbacks())
    left = asyncio.all_tasks(loop)
    for leftover in left:
        leftover.cancel()
    if left:
        loop.run_until_complete(asyncio.gather(*left, return_exceptions=True))
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.close()


def use_rollout_loops() -> None:
    """Let Harbor trials run on several event loops of this process: give Harbor's Docker environments
    ``LoopFreeLocks`` and litellm a ``ThreadLoggingWorker``. A later call changes nothing.

    litellm's completion imports ``GLOBAL_LOGGING_WORKER`` from its module at each call, so the replacement takes effect.
    """
    with INSTALL_LOCK:
        if not isinstance(DockerEnvironment._image_build_locks, LoopFreeLocks):
            DockerEnvironment._image_build_locks = LoopFreeLocks()
        if not isinstance(logging_worker.GLOBAL_LOGGING_WORKER, ThreadLoggingWorker):
            logging_worker.GLOBAL_LOGGING_WORKER = ThreadLoggingWorker()  # type: ignore[misc]  # replaced on purpose

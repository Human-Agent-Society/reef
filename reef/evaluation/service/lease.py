"""Cancellation, lease loss and sandbox handoff for rollout and template work."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import TypeVar

from reef.core.work.evaluation import (
    EVALUATIONS_QUEUE,
    SANDBOX_STOP_RECORD_METADATA,
    sandbox_requeue_metadata,
)
from reef.core.work.queue import WorkItem
from reef.execution.sandbox.handoff import AttemptSandboxes
from reef.execution.workers import (
    ItemHandedBackError,
    WorkerStoppedError,
)
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)

#: The seconds between two checks of a running trial's lease.
LEASE_CHECK_S = 1.0
#: The first and the longest pause between two tries to show the sandboxes of a moved attempt gone, in seconds.
HANDOFF_STOP_FIRST_PAUSE_S = 2.0
HANDOFF_STOP_MAX_PAUSE_S = 60.0


@dataclass(frozen=True)
class MovableAttempt:
    """A rollout attempt whose sandboxes the sandbox service can ask to move, with the claim that runs it.

    Values: ``sandboxes`` are the attempt's sandboxes (``SandboxHandoff.attempt``); ``queue`` is the queue of ``item``,
    and ``item`` the work item of the claim that runs the attempt.
    Purpose: ``EvaluationRolloutWorker.run_item`` makes one for each attempt of a worker that has a sandbox handoff,
    and ``run_while_held`` moves the attempt with it.
    """

    sandboxes: AttemptSandboxes
    queue: WorkQueue
    item: WorkItem

    def save_stop_record(self) -> bool:
        """Save a complete stop record under this lease. If it cannot be saved, the trial must keep running."""
        record = self.sandboxes.record()
        if record is None:
            return False
        try:
            self.queue.write_metadata(
                EVALUATIONS_QUEUE, self.item.id, SANDBOX_STOP_RECORD_METADATA, record, lease=self.item
            )
        except self.queue.unavailable_errors:
            logger.warning("could not save the sandbox stop record; the trial runs on", exc_info=True)
            return False
        return True


Result = TypeVar("Result")


async def run_while_held(
    work: Awaitable[Result],
    lease_lost: threading.Event,
    stopped: threading.Event,
    movable: MovableAttempt | None = None,
) -> Result:
    """Run ``work`` of a rollout and return its result. When ``lease_lost`` or ``stopped`` is set first, cancel
    ``work``, so that Harbor stops a trial and its sandbox, or a template build stops. Then raise
    ``WorkLeaseLostError`` for ``lease_lost``: a client cancelled the rollout, or another worker took it. Raise
    ``WorkerStoppedError`` for ``stopped`` alone: the worker stops, and the rollout goes back to the queue. Work that
    had already ended when ``stopped`` alone is seen keeps its result. A process that ends with a trial still running
    leaves the trial's sandbox running, so a stopping worker does not wait for the trial.

    On a move request, completed work keeps its result. Otherwise save the stop record under the lease and cancel
    the trial before yielding control. Hand the rollout back only after the provider confirms its sandboxes stopped.
    If the record cannot be saved, the trial keeps running while the worker waits for another request."""
    run = asyncio.ensure_future(work)
    move = None if movable is None else asyncio.ensure_future(movable.sandboxes.move_requested())
    try:
        while not lease_lost.is_set() and not stopped.is_set():
            waits = {run} if move is None else {run, move}
            await asyncio.wait(waits, timeout=LEASE_CHECK_S, return_when=asyncio.FIRST_COMPLETED)
            if run.done():
                return run.result()
            if movable is None or move is None or not move.done() or lease_lost.is_set() or stopped.is_set():
                continue
            move.result()
            try:
                saved = movable.save_stop_record()
            except WorkLeaseLostError:
                lease_lost.set()
                continue
            if not saved:
                move = asyncio.ensure_future(movable.sandboxes.move_requested())
                continue
            # Harbor stops the trial. A result or an error of the cancelled run is not the rollout's.
            run.cancel()
            # Let the task finish its cancellation cleanup. A late exception belongs to
            # this abandoned attempt and must not prevent the sandbox handoff.
            await asyncio.wait({run})
            failure = None if run.cancelled() else run.exception()
            if isinstance(failure, Exception):
                logger.warning("the cancelled trial of a moved attempt ended with an error", exc_info=failure)
            elif failure is not None:
                raise failure
            await stop_sandboxes(movable.sandboxes, lease_lost, stopped)
            raise ItemHandedBackError(
                "the sandbox service moved the sandboxes of the attempt", sandbox_requeue_metadata(movable.item)
            )
        if run.done() and not run.cancelled() and not lease_lost.is_set():
            # The work ended before the stop could cancel it; the queue still fences the result to the lease holder.
            return run.result()
        run.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await run
        if lease_lost.is_set():
            raise WorkLeaseLostError("the evaluation worker lost its lease")
        raise WorkerStoppedError
    finally:
        if move is not None:
            move.cancel()


async def stop_sandboxes(sandboxes: AttemptSandboxes, lease_lost: threading.Event, stopped: threading.Event) -> None:
    """Stop ``sandboxes`` until the sandbox service shows each one gone, with a growing pause between tries.

    While the outcome stays unknown, the attempt keeps the rollout: it never goes back while one of its sandboxes can
    still run. Raise ``WorkLeaseLostError`` when the lease is lost (a cancel, or another worker has the rollout now),
    and ``WorkerStoppedError`` when the worker stops before the sandboxes are shown gone. The record of the sandboxes
    then stays in the item, and the next attempt stops them."""
    pause = HANDOFF_STOP_FIRST_PAUSE_S
    while True:
        if lease_lost.is_set():
            raise WorkLeaseLostError("the evaluation worker lost its lease")
        gone = await sandboxes.stop()
        if lease_lost.is_set():
            raise WorkLeaseLostError("the evaluation worker lost its lease")
        if gone:
            return
        if stopped.is_set():
            raise WorkerStoppedError
        await asyncio.sleep(pause)
        pause = min(2 * pause, HANDOFF_STOP_MAX_PAUSE_S)

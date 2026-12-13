"""The evaluation service's worker: it runs one rollout of an evaluation and writes its score.

Control keeps an evaluation in the scenario's evaluation store, and adds one ``evaluation_rollout`` item for each of
its rollouts to the ``evaluations`` queue (``reef.control.operations.artifact_evaluations``; the queue's items are
defined by ``EVALUATIONS_CONTRACT``). An ``EvaluationRolloutWorker`` takes a rollout item,
runs the task once with a Harbor agent against the candidate's model, and finishes the item with the rollout's
``RolloutScore``. Control reads the scores back when every rollout of the evaluation is final.

On ``e2b``, control first adds one ``evaluation_task_template`` item for each task, and adds the task's rollouts once
that item is final. A ``TaskTemplateWorker`` takes a template item and builds the task's sandbox templates for the
owner of the scenario's items. So a rollout that waits for a template builder holds no rollout slot of its evaluation
and no sandbox slot of a worker. A rollout of an evaluation that requires prepared templates runs no trial when its
task's template item failed, and its trial builds no template. A builder can also give the task's verified images;
then a trial starts each environment from its image when its template is missing, and builds nothing for it.

A worker asks inference to serve the candidate before each trial (a ``serve_artifact`` item of the ``serving`` queue),
and waits until the engine is ready. It answers the agent's model calls from that engine on a loopback endpoint
(``CandidateEndpoints``). The item writes no route, so no client reaches the candidate through ``served_models``, and
no call is a record, so an evaluation never trains the scenario. The worker keeps each call of the rollout, failed
calls too, as a record item of the scenario's owner in the data store as the call ends (``RolloutCalls``), so a client can read the calls
of a rollout while it runs. After each attempt, it also keeps the model calls and trajectories that the task's verifier
wrote to ``/logs/verifier/judge/`` (``verifier_output``, RFC #1293), and gives the trial to the deployment's
``TrialObserver``, when it names one.

The messages of the queue are in ``reef.evaluation.service.messages``, the harness of a rollout in
``reef.evaluation.service.harnesses``, the endpoints in ``reef.evaluation.service.endpoints``, and the kept calls in
``reef.evaluation.service.calls``.

A worker that has a sandbox handoff (``reef.execution.sandbox.handoff``) runs a rollout attempt again from the start
when the sandbox service asks to move its sandboxes. It keeps their record under the attempt's lease, stops the trial
and the sandboxes, and hands the attempt back without using a retry. A trial that ended first keeps its result. The
next attempt that finds a record stops those sandboxes before it runs a trial.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ReefError
from reef.core.evaluation import OTHER_FAILURE_CAUSE, TRIAL_EXCEPTION_CAUSES, RolloutRequest
from reef.core.messages import EmptyMessage
from reef.core.served_models import ServedArtifact
from reef.evaluation.service.calls import PendingCalls, RolloutCalls, verifier_output, verifier_rewards
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.messages import (
    EVALUATION_ROLLOUT_KIND,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    RolloutResult,
    TaskTemplateResult,
    template_item_id,
)
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.prepared_images import PreparedImage, TaskImages, prepared_images_from_json
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.workers import (
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    WorkerStoppedError,
)
from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import task_agent_tools, trial_directory
from reef.harness.harbor.rollouts import TaskLab, TaskRolloutRunner, trial_exception_type
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.served_models import (
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVING_QUEUE,
    ServeArtifactRequest,
)
from reef.storage.coordination.work_queue import JsonValue, WorkItem, WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)

#: The queue of evaluations and their rollouts.
EVALUATIONS_QUEUE = "evaluations"
#: The metadata of a rollout item that counts the agent calls of each attempt: the attempt, as a decimal string, to the
#: number of agent calls that its worker captured (``RolloutCalls``). The worker writes it before the attempt ends; the
#: calls can still be on their way to the data store then (``agent_calls_kept``).
AGENT_CALLS_METADATA = "agent_calls"
#: The metadata of a rollout item that names why an attempt ended with no score: the attempt, as a decimal string, to
#: a cause of ``ROLLOUT_FAILURE_CAUSES``. The worker writes it before it fails the attempt. An attempt without an
#: entry has the cause ``OTHER_FAILURE_CAUSE``.
FAILURE_CAUSES_METADATA = "failure_causes"
#: The metadata of a final rollout item that runs again once ``max_concurrent_rollouts`` lets it: a retry or a
#: resume chose it, or the worker parked it for want of capacity (``CAPACITY_WAIT_ERROR``).
RETRY_WAIT_METADATA = "waits_for_retry"
#: The error of a rollout item that the worker parked because a service that it needs had no capacity: the item is
#: final and waits (``RETRY_WAIT_METADATA``) until its ``available_at``, and control queues it again from then.
CAPACITY_WAIT_ERROR = "waiting for capacity"
#: The metadata of the first rollout item and of each rollout item that a retry of a failure stop ran again: the
#: number of rollouts that the stop left unstarted, which wait for a resume.
RETRY_STOP_METADATA = "retry_stopped"
#: The address at which a task's container reaches this host, by default.
DEFAULT_AGENT_HOST = "host.docker.internal"
#: The longest wait for inference to serve a candidate, in seconds: a first start can quantize its weights.
SERVE_WAIT_S = 12 * 3600.0
#: The wait between two reads of a serve item, in seconds.
SERVE_POLL_S = 1.0
#: The longest time one attempt waits for its task's templates, including time queued for a builder.
TEMPLATE_WAIT_S = 6 * 3600.0
#: Upper bounds on the first and last waits between temporary template refusals, in seconds.
TEMPLATE_FIRST_RETRY_S = 1.0
TEMPLATE_MAX_RETRY_S = 30.0
#: The seconds between two checks of a running trial's lease.
LEASE_CHECK_S = 1.0
#: The metadata key of the number of attempts that the worker handed back at the sandbox service's request
#: (``sandbox_requeue_metadata``). Each later attempt gives it to the handoff.
SANDBOX_REQUEUE_COUNT_METADATA = "sandbox_requeue_count"
#: The provider's stop record for the attempt, saved under the rollout lease.
SANDBOX_STOP_RECORD_METADATA = "sandbox_stop_record"
#: The first and the longest pause between two tries to show the sandboxes of a moved attempt gone, in seconds.
HANDOFF_STOP_FIRST_PAUSE_S = 2.0
HANDOFF_STOP_MAX_PAUSE_S = 60.0
#: What a stopping evaluation worker does with the rollouts that it runs: ``requeue`` cancels each one and gives it
#: back to the queue, where another worker starts it again; ``finish`` takes no new rollout and finishes each one,
#: and requeues those that still run at the end of the worker's ``finish_timeout_s``.
ON_STOP_CHOICES = ("requeue", "finish")


#: The rollout items of the evaluations queue.
EVALUATION_ROLLOUT_KIND_CONTRACT = WorkKind(
    EVALUATION_ROLLOUT_KIND,
    "Run one rollout of an evaluation: run one task once with the candidate's model and the evaluation's harness, "
    "and store its score.",
    EvaluationRollout,
    RolloutResult,
    EmptyMessage,
)
#: The template items of the evaluations queue: one for each task of an evaluation on e2b.
TASK_TEMPLATE_KIND_CONTRACT = WorkKind(
    TASK_TEMPLATE_KIND,
    "Build the e2b sandbox templates of one task of an evaluation before its rollouts run; the payload is the task's "
    "first rollout.",
    EvaluationRollout,
    TaskTemplateResult,
    EmptyMessage,
)
#: The protocol of the evaluations queue.
EVALUATIONS_CONTRACT = QueueContract(
    EVALUATIONS_QUEUE,
    "The rollouts of the artifact evaluations that control accepted, and on e2b the template builds of their tasks.",
    producers=("control",),
    consumers=("evaluation",),
    kinds=(EVALUATION_ROLLOUT_KIND_CONTRACT, TASK_TEMPLATE_KIND_CONTRACT),
    metadata={
        RETRY_WAIT_METADATA: "true on a final rollout item that runs again once max_concurrent_rollouts lets it, "
        "else false or missing. Control writes it for a retry or a resume; the evaluation worker writes it when it "
        "parks a rollout that found no capacity, whose error is then 'waiting for capacity' and which waits until "
        "its available_at. Control reads it.",
        RETRY_STOP_METADATA: "on the first rollout item and each rollout item that a retry of a failure stop ran "
        "again, the number of rollouts that the stop left unstarted, which wait for a resume; false or missing "
        "otherwise. Control writes it, reads it, and sets it to false on a resume.",
        FAILURE_CAUSES_METADATA: "an object of each attempt that ended with no score, as a decimal string, to the "
        "cause, a name of ROLLOUT_FAILURE_CAUSES; the evaluation worker writes it before it fails the attempt, and "
        "control reads the entry of the last attempt of a failed rollout.",
        AGENT_CALLS_METADATA: "an object of each attempt, as a decimal string, to the number of agent calls that "
        "it captured; the evaluation worker writes it before the attempt ends, and readers of the kept calls "
        "check them against it (agent_calls_kept).",
        SANDBOX_REQUEUE_COUNT_METADATA: "number of times the worker requeued this rollout at the sandbox "
        "provider's request without consuming a retry. Defaults to 0.",
        SANDBOX_STOP_RECORD_METADATA: "provider record used to stop the attempt's sandboxes and confirm "
        "they are gone before the rollout runs again. Null or absent when no stop is pending.",
    },
)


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


def sandbox_requeue_count(item: WorkItem) -> int:
    """Return the number of provider-requested requeues, or zero if the count is missing or invalid."""
    count = item.metadata.get(SANDBOX_REQUEUE_COUNT_METADATA, 0)
    return count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else 0


def sandbox_requeue_metadata(item: WorkItem) -> dict[str, JsonValue]:
    """The metadata that the hand-back of ``item`` sets once the sandboxes of its attempt are shown gone: no stop
    record, and one more requeue (``ItemHandedBackError``)."""
    return {SANDBOX_STOP_RECORD_METADATA: None, SANDBOX_REQUEUE_COUNT_METADATA: sandbox_requeue_count(item) + 1}


def agent_calls_kept(item: WorkItem, kept: Mapping[int, int]) -> bool:
    """Whether the data store keeps every agent call of the final rollout item ``item``: for each attempt that its
    ``AGENT_CALLS_METADATA`` counts, ``kept`` maps the attempt to at least that many kept agent calls.

    An attempt without a count captured no call, or its worker stopped before it wrote the count, or an older Reef
    ran it and kept its calls before it ended the attempt. None of them sends a call later, so it counts as complete.
    A count that is not an integer of at least 0 is no count.
    """
    counts = item.metadata.get(AGENT_CALLS_METADATA)
    if not isinstance(counts, Mapping):
        return True
    for attempt, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not str(attempt).isdecimal():
            continue
        if kept.get(int(attempt), 0) < count:
            return False
    return True


def rollout_of(item: WorkItem) -> EvaluationRollout:
    """The payload of ``item``, a rollout or a template item of the evaluations queue.

    Raises:
        MessageError: ``item`` is of another kind, or its payload is not a valid ``EvaluationRollout``.
    """
    rollout: EvaluationRollout = EVALUATIONS_CONTRACT.work_kind(item.kind).payload_of(item)
    return rollout


def prepared_task_images(template: WorkItem | None, task_digest: str | None) -> tuple[PreparedImage, ...]:
    """The prepared images that the template item ``template`` gives a trial of the task files ``task_digest``.

    They are the images of the item's result (``TaskTemplateResult``) when the item finished and its builder made
    them for ``task_digest``, which is not None. Every other case gives none: no item, an item that did not finish,
    an item whose builder gave none or that an older Reef finished, and images of another or an unknown version of
    the task. Raise ``MessageError`` for a finished item whose result is not valid."""
    if template is None or template.state != "finished" or task_digest is None:
        return ()
    result = TASK_TEMPLATE_KIND_CONTRACT.result_of(template)
    if result is None or result.prepared_images is None:
        return ()
    if result.task_digest != task_digest:
        logger.info("the prepared images of %s are for other task files; its trials do not start them", template.id)
        return ()
    return result.prepared_images


def check_finish_timeout(on_stop: str, finish_timeout_s: object, *, prefix: str = "") -> None:
    """Raise ``ValueError`` unless ``finish_timeout_s`` is None, or ``on_stop`` is ``finish`` and ``finish_timeout_s``
    is an int or float, not a bool, above 0 and at most ``threading.TIMEOUT_MAX``: the longest wait of the timer that
    ends it. ``prefix`` starts the name of each setting in the message, such as ``evaluation.``."""
    if finish_timeout_s is None:
        return
    if on_stop != "finish":
        raise ValueError(f"{prefix}finish_timeout_s needs {prefix}on_stop: finish")
    if (
        isinstance(finish_timeout_s, bool)
        or not isinstance(finish_timeout_s, (int, float))
        # A comparison, not math.isfinite: it refuses NaN and infinity, and does not overflow on a large int.
        or not 0 < finish_timeout_s <= threading.TIMEOUT_MAX
    ):
        raise ValueError(
            f"{prefix}finish_timeout_s is a number of seconds above 0 and at most {threading.TIMEOUT_MAX:.0f}"
        )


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
            try:
                await run
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("the cancelled trial of a moved attempt ended with an error", exc_info=True)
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


class EvaluationRolloutWorker(QueueWorker):
    """The worker of the evaluation service.

    Values: as ``QueueWorker``, on the rollouts of the evaluations queue, with one rollout in each slot;
    ``endpoints`` opens the candidate's model for each rollout; ``lab`` runs each Harbor trial, None for reef-eval's
    lab; ``trial_observer`` reads each trial before its directory is removed, None for none; ``sandbox_handoff`` moves
    the sandboxes of an attempt when their sandbox service asks for it, None for none; ``agent_host`` is the
    address at which a task's container reaches this host. ``on_stop`` is one of ``ON_STOP_CHOICES``: what the worker
    does with the rollouts that run when it begins to stop (``begin_stop``). With ``requeue``, it cancels each one and
    gives it back to the queue. With ``finish``, it takes no new rollout, and ``stop`` returns when each running one
    has finished, so a process that a scale-down or a deploy stops loses no work in its grace period.
    ``finish_timeout_s`` is None, or, with ``finish`` only, a positive number of seconds: the time from the first
    ``begin_stop`` to the cancellation of the rollouts that still run (``cancel_rollouts``). Each of those goes back
    to the queue, as with ``requeue``; a rollout whose trial has ended keeps its result. A failed rollout is retried: a
    trial fails for reasons outside its input, such as a sandbox that did not start. A rollout of a harness tree whose
    task needs what the tree's agent does not give it (``task_agent_tools``) fails for good, and so does a rollout
    that requires prepared templates when its task's template item did not finish, one whose sandbox request the
    sandbox service refused as invalid, and one that a provider's limit left with no score (``score``). A rollout
    whose sandbox found no capacity waits outside the queue (``ItemDeferredError``, ``defer``), and the worker goes on
    with other rollouts. With ``sandbox_handoff``, a rollout whose sandboxes the service asks to move goes back to the
    queue once they are shown gone, and that attempt does not count (``run_item``, ``run_while_held``).

    Purpose: the evaluation service starts one (``start``), lets it begin to stop as soon as the process begins to
    stop (``begin_stop``), and stops it (``stop``).
    """

    permanent_errors = ()

    def __init__(
        self,
        queue: WorkQueue,
        endpoints: CandidateEndpoints,
        *,
        worker_id: str,
        lab: TaskLab | None = None,
        trial_observer: TrialObserver | None = None,
        sandbox_handoff: SandboxHandoff | None = None,
        agent_host: str = DEFAULT_AGENT_HOST,
        poll_seconds: float = 0.5,
        slots: int = 1,
        on_stop: str = "requeue",
        finish_timeout_s: float | None = None,
    ) -> None:
        if on_stop not in ON_STOP_CHOICES:
            raise ValueError(f"on_stop must be one of {', '.join(ON_STOP_CHOICES)}, not {on_stop!r}")
        check_finish_timeout(on_stop, finish_timeout_s)
        super().__init__(
            queue,
            EVALUATIONS_QUEUE,
            [EVALUATION_ROLLOUT_KIND],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.endpoints = endpoints
        self.lab = lab
        self.trial_observer = trial_observer
        self.sandbox_handoff = sandbox_handoff
        self.agent_host = agent_host
        self.on_stop = on_stop
        self.finish_timeout_s = finish_timeout_s
        #: The event that cancels the running rollouts: the worker's stop with ``requeue``; with ``finish``, the end of
        #: ``finish_timeout_s``, and never without it.
        self.rollouts_cancelled = self.stopped if on_stop == "requeue" else threading.Event()
        #: The timer that ends ``finish_timeout_s``, from the first ``begin_stop`` until ``stop`` returns; else None.
        self.cancel_timer: threading.Timer | None = None
        #: Makes ``begin_stop`` one step, so that two calls start one timer.
        self.stop_lock = threading.Lock()
        #: The captured calls of this worker's rollouts that the data store does not keep yet.
        self.pending_calls = PendingCalls()

    def start(self) -> None:
        if self.thread is None:
            # A worker that starts again after a stop runs its rollouts to the end again.
            self.rollouts_cancelled.clear()
        super().start()

    def begin_stop(self) -> None:
        """Take no new rollout. With ``requeue``, cancel the running rollouts now. With ``finish_timeout_s``, start a
        timer that cancels the rollouts that still run that many seconds after the first call (``cancel_rollouts``).
        A later call does not move that time."""
        with self.stop_lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            if self.finish_timeout_s is None:
                return
            timer = threading.Timer(self.finish_timeout_s, self.cancel_rollouts)
            timer.daemon = True
            timer.start()
            # Only a started timer is kept, so that ``stop`` joins a thread that runs.
            self.cancel_timer = timer
        logger.info(
            "evaluation worker %s takes no new rollout; it cancels the rollouts that still run in %.0f s",
            self.worker_id,
            self.finish_timeout_s,
        )

    def cancel_rollouts(self) -> None:
        """Cancel the rollouts that still run at the end of ``finish_timeout_s``. Each one stops its trial and goes
        back to the queue (``run_while_held``), and another worker starts it again."""
        logger.warning(
            "evaluation worker %s cancels the rollouts that still run %.0f s after its stop began",
            self.worker_id,
            self.finish_timeout_s,
        )
        self.rollouts_cancelled.set()

    def stop(self) -> None:
        """Begin to stop (``begin_stop``), wait until each running rollout has finished or gone back to the queue,
        wait until the data store keeps each captured call (``pending_calls``), and end the timer of
        ``finish_timeout_s``."""
        self.begin_stop()
        super().stop()
        # The rollouts ended without waiting for their calls; the store keeps the last of them before it closes.
        if self.pending_calls.count:
            logger.info("evaluation worker %s waits for %d calls to be kept", self.worker_id, self.pending_calls.count)
        self.pending_calls.wait_at_most(0)
        with self.stop_lock:
            timer, self.cancel_timer = self.cancel_timer, None
        if timer is not None:
            timer.cancel()
            timer.join()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Score the rollout of ``item`` (``score``).

        With ``sandbox_handoff``, the attempt can move (``run_while_held``). An attempt that finds a stop record
        (``SANDBOX_STOP_RECORD_METADATA``) runs no trial: it stops those sandboxes until the service shows them gone
        (``SandboxHandoff.recover``), and is handed back as a moved attempt is (``sandbox_requeue_metadata``). When the
        worker has no handoff, or its handoff cannot stop them (``HandoffRecordError``), the attempt fails and the
        rollout is retried; a worker whose handoff can stop them runs it then."""
        record = item.metadata.get(SANDBOX_STOP_RECORD_METADATA)
        if record is not None:
            if self.sandbox_handoff is None:
                raise HandoffRecordError("an earlier attempt left moving sandboxes, and this worker has no handoff")
            asyncio.run(stop_sandboxes(self.sandbox_handoff.recover(record), lease_lost, self.rollouts_cancelled))
            raise ItemHandedBackError(
                "the sandboxes of the moved attempt are shown gone", sandbox_requeue_metadata(item)
            )
        if self.sandbox_handoff is None:
            return self.score(rollout_of(item), lease_lost, item.attempt_count).to_json()
        with self.sandbox_handoff.attempt(sandbox_requeue_count(item)) as sandboxes:
            movable = MovableAttempt(sandboxes, self.queue, item)
            return self.score(rollout_of(item), lease_lost, item.attempt_count, movable).to_json()

    def defer(self, item: WorkItem, reason: str) -> None:
        """Park ``item``, a rollout that found no capacity, outside the queue, in one change of the queue.

        The item is given back as ``QueueWorker.defer`` gives it back: the attempt does not count, its deferral count
        grows, and its ``available_at`` is the end of its wait (``deferral_seconds``). In the same change it becomes
        final with ``CAPACITY_WAIT_ERROR`` and ``RETRY_WAIT_METADATA`` (``WorkQueue.give_back`` with ``final``): no
        worker takes it, and it holds no place of its evaluation's ``max_concurrent_rollouts``, so a ready rollout of
        the evaluation can run meanwhile. Control queues it again once its wait ended and the limit lets it
        (``EvaluationResults.settle``). The log keeps ``reason``. When the worker no longer holds the item, a cancel
        or another worker has it, and nothing changes."""
        delay_seconds = self.deferral_seconds(item)
        logger.info("worker %s parks %s for %.0f s: %s", self.worker_id, item.id, delay_seconds, reason.strip())
        try:
            self.queue.give_back(
                EVALUATIONS_QUEUE,
                item.id,
                self.worker_id,
                available_at=time.time() + delay_seconds,
                error=CAPACITY_WAIT_ERROR,
                deferred=True,
                claim=item,
                final=True,
                metadata={RETRY_WAIT_METADATA: True},
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def served_candidate(self, rollout: EvaluationRollout, lease_lost: threading.Event) -> ServedArtifact | None:
        """Ask inference to serve the candidate of ``rollout``, wait until it is ready, and return the value that
        reaches it: None for a runtime with no address. Raise ``ReefError`` when inference fails or takes too long, so
        that the rollout fails and does not score 0.

        The serve items of one candidate run one at a time, in order: the rollouts of an evaluation wait for one start
        and do not fill each serving slot of inference with the same start. A rollout that stops waiting cancels its
        item, so that inference does not start the candidate for a rollout that is gone."""
        item_id = f"{SERVE_ARTIFACT_KIND}:{uuid.uuid4().hex}"
        candidate = ServeArtifactRequest(ArtifactSelection.from_dict(rollout.selection), rollout.component)
        serial_key = f"{SERVE_ARTIFACT_KIND}:{rollout.scenario}:{rollout.artifact_id}"
        self.queue.append(
            SERVE_ARTIFACT_KIND_CONTRACT.new_work(
                SERVING_QUEUE, item_id, rollout.scenario, SERVE_ARTIFACT_KIND, candidate, serial_key=serial_key
            )
        )
        item = None
        deadline = time.monotonic() + SERVE_WAIT_S
        try:
            while time.monotonic() < deadline:
                if self.rollouts_cancelled.is_set():
                    raise WorkerStoppedError
                if lease_lost.is_set():
                    raise WorkLeaseLostError("the evaluation worker lost its lease")
                item = self.queue.read(SERVING_QUEUE, item_id)
                if item is not None and item.final:
                    if item.state != "finished":
                        raise ReefError(f"inference could not serve artifact {rollout.artifact_id}: {item.error}")
                    result = SERVE_ARTIFACT_KIND_CONTRACT.result_of(item)
                    if result is None:
                        raise ReefError(f"inference finished serving artifact {rollout.artifact_id} with no result")
                    return result.served
                time.sleep(SERVE_POLL_S)
            raise ReefError(f"inference did not serve artifact {rollout.artifact_id} in {SERVE_WAIT_S:.0f} s")
        finally:
            if item is None or not item.final:
                try:
                    self.queue.cancel(
                        SERVING_QUEUE, item_id, "the evaluation rollout stopped waiting for the candidate"
                    )
                except self.queue.unavailable_errors:
                    # The outage that ended the wait can also prevent cancellation. Keep the wait's error.
                    logger.exception("could not cancel abandoned candidate serving item %s", item_id)

    def score(
        self,
        rollout: EvaluationRollout,
        lease_lost: threading.Event,
        attempt: int,
        movable: MovableAttempt | None = None,
    ) -> RolloutResult:
        """Run ``rollout`` once, when its candidate is ready, and return its result: its score, the rewards of its
        verifier (``verifier_rewards``), the reason of a failed score (None for a scored rollout), the class of the
        error that ended its trial, and the count of its truncated agent calls. ``attempt`` is the
        1-based attempt of the rollout's work item; the rollout's calls are kept under it (``RolloutCalls``).
        ``movable`` is the attempt whose sandboxes can move, None for none. Raise ``ItemHandedBackError`` when the
        sandbox service moved them (``run_while_held``).

        A rollout that requires prepared templates runs only when its task's template item finished, and its trial
        builds no template. Else it fails for good with the template item's error, before its candidate is served.
        On e2b, the trial starts the prepared images of the finished template item (``prepared_task_images``). The
        endpoints hold the task directory from the start of the trial to the end of its verifier (``held_task_version``).

        A sandbox capacity refusal raises ``ItemDeferredError``. An invalid sandbox request fails the rollout.
        Both leave the score unset, even if the agent already called the model.

        When a provider's limit refused a model call that reached the agent (``RolloutCalls.refusal``), the rollout
        fails for good with no score: for payment or access, also when later calls were answered; for a rate limit,
        only when no later call was answered. When a rollout makes tool-bearing calls, a refused last call without
        tools fails only a trial that failed with an error. When the inference service failed its model calls
        (``RolloutCalls.service_failure``), the attempt fails with no score, and the rollout is retried as any other
        failed attempt."""
        template = (
            self.queue.read(EVALUATIONS_QUEUE, template_item_id(rollout.evaluation_id, rollout.task_index))
            if rollout.sandbox == "e2b"
            else None
        )
        if rollout.requires_prepared_templates:
            unprepared = f"the templates of task {rollout.task_name!r} were not prepared"
            if template is None:
                raise ItemFailedError(f"{unprepared}: the queue no longer holds its template item")
            if template.state != "finished":
                raise ItemFailedError(f"{unprepared}: {template.error or f'its template item is {template.state}'}")
        # The trial reads the task directory again when its verifier starts, so the directory stays until it ends.
        with self.endpoints.held_task_version(rollout) as (task_directory, task_digest):
            if rollout.task_digest is not None and task_digest != rollout.task_digest:
                raise ItemFailedError("the task resolver returned different files from the pinned version")
            prepared_images = prepared_task_images(template, task_digest)
            if rollout.tree is not None:
                # A retry runs the same task with the same tree, so a task that asks for what the tree's agent cannot
                # give fails for good, before its candidate is served.
                tools = task_agent_tools(get_adapter(rollout.tree.adapter), task_directory)
                if tools:
                    raise ItemFailedError(
                        f"task {rollout.task_name!r} needs {', '.join(tools)}, which adapter {rollout.tree.adapter!r} "
                        "does not give its agent"
                    )
            served = self.served_candidate(rollout, lease_lost)
            # A tree in a remote environment reaches the capture proxy through the bridge, on loopback (RFC #986).
            bridged = rollout.tree is not None and rollout.sandbox != "docker"
            calls = RolloutCalls(self.endpoints, rollout, attempt, self.pending_calls)
            with (
                tempfile.TemporaryDirectory(prefix="reef-evaluation-") as work,
                self.endpoints.open(rollout, served) as endpoint,
            ):
                runner = TaskRolloutRunner(
                    reef_url=endpoint.url,
                    scenario=rollout.scenario,
                    model=rollout.model.name,
                    model_adapter=rollout.model.adapter,
                    token=endpoint.token,
                    work_dir=Path(work),
                    agent=(
                        rollout.tree.agent(Path(work), bridge=bridged, task_directory=task_directory)
                        if rollout.tree is not None
                        else rollout.agent
                    ),
                    # A tree's agent on Docker runs in the task's container, which reaches the capture proxy at this address.
                    agent_host=None if rollout.tree is None or bridged else self.agent_host,
                    environment=rollout.sandbox,
                    is_reporting=False,
                    is_unrecorded=True,
                    concurrency=1,
                    lab=self.lab,
                    capture_observer=calls,
                    # ``calls`` keeps each call as it lands, so the runner keeps no call body: an agent's request holds
                    # the whole conversation so far, and a long rollout's bodies reached hundreds of MiB.
                    keeps_turns=False,
                    # Managed trials use the prepared template or its verified image.
                    builds_templates=not rollout.requires_prepared_templates,
                    task_images=TaskImages.of_task(task_directory, prepared_images) if prepared_images else None,
                )
                request = RolloutRequest(runner.harness, runner.policy_model, str(task_directory))
                try:
                    [result] = asyncio.run(
                        run_while_held(
                            runner.run_rollouts_async([request], asyncio.Semaphore(1)),
                            lease_lost,
                            self.rollouts_cancelled,
                            movable,
                        )
                    )
                finally:
                    calls.close()
                    self.write_agent_calls(rollout, attempt, calls.submitted)
                # The trial directory is under ``work``, so read it before the block removes it.
                trial = trial_directory(result.trial_uri)
                self.keep_verifier_output(rollout, attempt, trial)
                # A trial that the sandbox service refused for want of capacity waits in the queue for capacity and runs
                # again, and the attempt does not count. That holds also after the agent called the model: a separate
                # verifier that found no sandbox gave no score of the candidate. A sandbox request that the service
                # refused as invalid fails the same way again, so the rollout fails for good, with the service's reason
                # and no score.
                exception_type = trial_exception_type(result.trial_uri)
                self.observe_trial(
                    rollout,
                    EvaluationTrial(
                        rollout.scenario,
                        rollout.evaluation_id,
                        rollout.task_index,
                        rollout.task_name,
                        rollout.repeat,
                        attempt,
                        trial,
                        result.error,
                        deferred=exception_type in SANDBOX_CAPACITY_ERRORS,
                    ),
                )
                if exception_type in SANDBOX_CAPACITY_ERRORS:
                    raise ItemDeferredError(f"waiting for sandbox capacity: {result.error}")
                if exception_type in SANDBOX_REQUEST_ERRORS:
                    self.write_failure_cause(rollout, attempt, "sandbox_start_failed")
                    raise ItemFailedError(f"the sandbox service refused the sandbox: {result.error}")
                # A required tool-less agent step (such as a native sub-agent with ``tools: []``) fails the trial
                # with ``result.error``, so a refusal of the last call counts then.
                refusal = calls.refusal(trial_failed=bool(result.error))
                if refusal is not None:
                    # The agent met a provider refusal, so a score, 0 above all, would judge the provider, and a new
                    # sandbox at once would meet the same refusal.
                    self.write_failure_cause(
                        rollout, attempt, calls.refusal_cause(trial_failed=bool(result.error)) or OTHER_FAILURE_CAUSE
                    )
                    raise ItemFailedError(refusal)
                service_failure = calls.service_failure()
                if service_failure is not None:
                    # The agent stopped on a failed call or lost much of its time to them, so a score, 0 above all, would
                    # judge the service. Another attempt can find the service well again.
                    self.write_failure_cause(rollout, attempt, "provider_unavailable")
                    raise ReefError(service_failure)
                if not calls.answered:
                    # A verifier can write a reward with no call, so that reward says nothing of the candidate's model. A
                    # trial whose sandbox did not start makes no call either, so the attempt fails with the reason, and
                    # the rollout is retried as any other failed attempt.
                    if exception_type in TRIAL_EXCEPTION_CAUSES:
                        self.write_failure_cause(rollout, attempt, TRIAL_EXCEPTION_CAUSES[exception_type])
                    raise ReefError(f"the rollout reached no model: {result.error or 'the agent made no model call'}")
                score = runner.rollout_score(result)
                if score.is_failed:
                    # The rollout's item finishes with this score, so the item has no error; keep the reason in the result.
                    return RolloutResult(score, None, result.error, exception_type, calls.truncated)
                # A trial that ended with an error can still have a score: the verifier scores what an agent left when
                # it ran out of time. The class of the error stays with the score, so a reader can count such rollouts.
                return RolloutResult(score, verifier_rewards(result.rewards), None, exception_type, calls.truncated)

    def write_agent_calls(self, rollout: EvaluationRollout, attempt: int, count: int) -> None:
        """Write that attempt ``attempt`` of ``rollout`` captured ``count`` agent calls (``AGENT_CALLS_METADATA``),
        before the attempt ends. It writes with no lease: a worker that lost its lease still counts its own attempt.
        A failed write is logged; a reader then takes the kept calls of the attempt as complete."""
        try:
            found = self.queue.read_items(EVALUATIONS_QUEUE, [rollout.item_id()], payload=False)
            if not found:
                return
            item = found[0]
            stored = item.metadata.get(AGENT_CALLS_METADATA)
            counts = dict(stored) if isinstance(stored, Mapping) else {}
            counts[str(attempt)] = count
            self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, AGENT_CALLS_METADATA, counts)
        except Exception:
            logger.exception("could not count the agent calls of attempt %d of rollout %s", attempt, rollout.item_id())

    def write_failure_cause(self, rollout: EvaluationRollout, attempt: int, cause: str) -> None:
        """Write that attempt ``attempt`` of ``rollout`` ends with no score for ``cause``, a name of
        ``ROLLOUT_FAILURE_CAUSES`` (``FAILURE_CAUSES_METADATA``), before the attempt fails. The write needs the
        claim of this attempt, so an attempt that lost its claim cannot replace the causes of a later attempt. A
        refused or failed write is logged; a reader then takes ``OTHER_FAILURE_CAUSE``."""
        try:
            found = self.queue.read_items(EVALUATIONS_QUEUE, [rollout.item_id()], payload=False)
            if not found:
                return
            item = found[0]
            stored = item.metadata.get(FAILURE_CAUSES_METADATA)
            causes = dict(stored) if isinstance(stored, Mapping) else {}
            causes[str(attempt)] = cause
            self.queue.write_metadata(
                EVALUATIONS_QUEUE, item.id, FAILURE_CAUSES_METADATA, causes, lease=(self.worker_id, attempt)
            )
        except WorkLeaseLostError:
            logger.info("attempt %d of rollout %s lost its claim; its failure cause is not kept", attempt, item.id)
        except Exception:
            logger.exception(
                "could not write the failure cause of attempt %d of rollout %s", attempt, rollout.item_id()
            )

    def observe_trial(self, rollout: EvaluationRollout, trial: EvaluationTrial) -> None:
        """Give ``trial`` of ``rollout`` to the trial observer, when there is one. Its failure is logged, and the
        rollout and its score do not change."""
        if self.trial_observer is None:
            return
        try:
            self.trial_observer.observe(trial)
        except Exception:
            logger.exception("the trial observer failed on rollout %s", rollout.item_id())

    def keep_verifier_output(self, rollout: EvaluationRollout, attempt: int, trial: Path | None) -> None:
        """Keep the calls and trajectories that the verifier of attempt ``attempt`` of ``rollout`` wrote to the trial
        directory ``trial`` (``verifier_output``). They are for people to read, so a file that Reef cannot read, or a
        call or trajectory that it cannot keep, is logged, and the rollout and its score do not change."""
        try:
            calls, trajectories, skipped = verifier_output(trial, rollout, attempt)
        except OSError:
            logger.exception("could not read the verifier output of rollout %s", rollout.item_id())
            return
        if skipped:
            logger.warning("skipped %d verifier lines or files of rollout %s", skipped, rollout.item_id())
        for call in calls:
            try:
                self.endpoints.add_call(rollout, call)
            except Exception:
                logger.exception(
                    "could not keep verifier call %d of rollout %s", call.summary.index, rollout.item_id()
                )
        for trajectory in trajectories:
            try:
                self.endpoints.add_trajectory(rollout, trajectory)
            except Exception:
                logger.exception(
                    "could not keep verifier trajectory %s of rollout %s", trajectory.name, rollout.item_id()
                )


class TaskTemplateWorker(QueueWorker):
    """The worker that builds the sandbox templates of the tasks of evaluations on e2b.

    Values: as ``QueueWorker``, on the template items of the evaluations queue (``TASK_TEMPLATE_KIND``), with one
    item in each slot. An item's payload is the payload of the task's first rollout (``EvaluationRollout``).
    ``endpoints`` gives the directory of each task's stored files (``stored_task_version``) and the owner that the
    scenario's record stores now, and ``builder`` makes the task's templates ready for that owner
    (``TaskTemplateBuilder.build_for_version``). The trials' view of a task can wait until that build is done, so the
    item reads the stored files and waits in ``builder`` only. An item whose payload
    names an owner fails for good, with no build, when the record stores another owner or none. An item that an older
    Reef queued names no owner, so the record's owner alone counts. Every failure of a build is retryable, until the
    item uses up its attempts. Control adds a task's rollouts once its item is final, also when the build failed. The
    trial then builds the template itself, and its failure is the rollout's failure; but a rollout that requires
    prepared templates fails with the item's error, and runs no trial. When the builder gives prepared images, the item
    finishes with them and the task digest that the builder got (``TaskTemplateResult``); else with an empty result. The trials of that digest start the images (``prepared_task_images``).

    Purpose: the evaluation service starts one beside its ``EvaluationRolloutWorker``. A wait for a template builder
    then holds a slot of this worker, not a rollout slot of the evaluation or a sandbox slot.
    """

    permanent_errors = ()

    def __init__(
        self,
        queue: WorkQueue,
        endpoints: CandidateEndpoints,
        builder: TaskTemplateBuilder,
        *,
        worker_id: str,
        poll_seconds: float = 0.5,
        slots: int = 1,
    ) -> None:
        super().__init__(
            queue,
            EVALUATIONS_QUEUE,
            [TASK_TEMPLATE_KIND],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.endpoints = endpoints
        self.builder = builder

    def begin_stop(self) -> None:
        """Take no new template item, and cancel the running builds now: each one goes back to the queue."""
        self.stopped.set()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        deadline = time.monotonic() + TEMPLATE_WAIT_S
        rollout = rollout_of(item)
        owner = self.endpoints.task_owner(rollout)
        if rollout.owner is not None and owner != rollout.owner:
            # The scenario was replaced by one of another owner, or removed: its templates are not this item's.
            found = "no owner" if owner is None else f"the owner {owner!r}"
            raise ItemFailedError(
                f"scenario {rollout.scenario!r} has {found} now, not {rollout.owner!r}, the owner of the evaluation's "
                f"tasks: the templates of task {rollout.task_name!r} are not built for another owner"
            )
        task_directory, task_digest = self.endpoints.stored_task_version(rollout)
        if rollout.task_digest is not None and task_digest != rollout.task_digest:
            raise ItemFailedError("the task resolver returned different files from the pinned version")
        images = asyncio.run(
            run_while_held(
                self.build_task_template(owner, rollout, task_directory, task_digest, deadline),
                lease_lost,
                self.stopped,
            )
        )
        if images is None:
            return TaskTemplateResult().to_json()
        return TaskTemplateResult(images, task_digest).to_json()

    async def build_task_template(
        self,
        owner: str | None,
        rollout: EvaluationRollout,
        task_directory: Path,
        task_digest: str | None,
        deadline: float,
    ) -> tuple[PreparedImage, ...] | None:
        """Build the templates for the resolved task version within the attempt's monotonic deadline.

        Lookup, builder calls and waits share this deadline. The builder can return verified images or None.
        Retry capacity timeouts within the remaining time. Expiry, another build error or invalid descriptors fail
        this queue attempt.
        """
        retry_seconds = TEMPLATE_FIRST_RETRY_S
        last_refusal = None
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                while time.monotonic() < deadline:
                    try:
                        images = await self.builder.build_for_version(
                            owner, rollout.scenario, rollout.task_name, task_directory, task_digest=task_digest
                        )
                    except TimeoutError as error:
                        last_refusal = error
                        if time.monotonic() >= deadline:
                            break
                        logger.info(
                            "the template of task %r is not ready; waiting again: %s", rollout.task_name, error
                        )
                        await asyncio.sleep(retry_seconds * random.uniform(0.5, 1.0))
                        retry_seconds = min(TEMPLATE_MAX_RETRY_S, retry_seconds * 2)
                        continue
                    # A builder can suppress cancellation or return before the loop delivers it.
                    if time.monotonic() < deadline:
                        return None if images is None else prepared_images_from_json(images)
                    break
        except TimeoutError:
            pass
        message = f"the template of task {rollout.task_name!r} was not ready after {TEMPLATE_WAIT_S:.0f} s"
        if last_refusal is not None:
            message += f": {last_refusal}"
        raise ReefError(message) from last_refusal


__all__ = [
    "AGENT_CALLS_METADATA",
    "CAPACITY_WAIT_ERROR",
    "EVALUATIONS_CONTRACT",
    "EVALUATIONS_QUEUE",
    "EVALUATION_ROLLOUT_KIND_CONTRACT",
    "RETRY_STOP_METADATA",
    "RETRY_WAIT_METADATA",
    "SANDBOX_REQUEUE_COUNT_METADATA",
    "SANDBOX_STOP_RECORD_METADATA",
    "TASK_TEMPLATE_KIND_CONTRACT",
    "EvaluationRolloutWorker",
    "MovableAttempt",
    "TaskTemplateWorker",
    "agent_calls_kept",
    "check_finish_timeout",
    "prepared_task_images",
    "rollout_of",
    "sandbox_requeue_count",
    "sandbox_requeue_metadata",
    "stop_sandboxes",
]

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

A dedicated evaluation prepares its server before control queues any rollouts. Workers use the result of that
one ``serve_artifact`` item. For shared servers and older evaluations, a worker asks inference to serve the candidate
before each trial. It answers the agent's model calls from that engine on a loopback endpoint
(``CandidateEndpoints``). The item writes no route, so no client reaches the candidate through ``served_models``, and
no call is a record, so an evaluation never trains the scenario. The worker keeps each call of the rollout, failed
calls too, as a record item of the scenario's owner in the data store as the call ends (``RolloutCalls``), so a client can read the calls
of a rollout while it runs. After each attempt, it also keeps the model calls and trajectories that the task's verifier
wrote to ``/logs/verifier/judge/`` (``verifier_output``, RFC #1293), and gives the trial to the deployment's
``TrialObserver``, when it names one.

The messages of the queue are in ``reef.core.work.evaluation``, the harness of a rollout in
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
import errno
import json
import logging
import tempfile
import threading
import time
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from reef.core.evaluation import TRIAL_EXCEPTION_CAUSES, RolloutRequest
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import (
    AGENT_CALLS_METADATA,
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_WAIT_METADATA,
    SANDBOX_STOP_RECORD_METADATA,
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
    RolloutResult,
    candidate_work,
    preparation_id,
    rollout_of,
    sandbox_requeue_count,
    sandbox_requeue_metadata,
    template_item_id,
)
from reef.core.work.images import PreparedImage
from reef.core.work.inference import SERVE_ARTIFACT_KIND_CONTRACT, SERVING_QUEUE
from reef.core.work.queue import WorkItem
from reef.evaluation.service.calls import PendingCalls, RolloutCalls, verifier_output, verifier_rewards
from reef.evaluation.service.endpoints import CandidateEndpoint, CandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness, release_pin, resolve_package
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.handoff import AttemptSandboxes, HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS, SANDBOX_REQUEST_ERRORS
from reef.execution.sandbox.task_environment import package_source
from reef.execution.workers import (
    ItemAttemptFailedError,
    ItemDeferredError,
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    WorkerStoppedError,
)
from reef.harness.adapters import get_adapter
from reef.harness.harbor.releases import PACKAGE, bind_release, scope_of
from reef.harness.harbor.rollouts import TaskLab, TaskRolloutRunner, trial_exception_type
from reef.harness.harbor.runner import task_agent_tools, trial_directory
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.samples.generator import TaskRollout
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)

#: The address at which a task's container reaches this host, by default.
DEFAULT_AGENT_HOST = "host.docker.internal"
#: The longest wait for inference to serve a candidate, in seconds: a first start can quantize its weights.
SERVE_WAIT_S = 12 * 3600.0
#: The wait between two reads of a serve item, in seconds.
SERVE_POLL_S = 1.0
#: The seconds between two checks of a running trial's lease.
LEASE_CHECK_S = 1.0
#: The first and the longest pause between two tries to show the sandboxes of a moved attempt gone, in seconds.
HANDOFF_STOP_FIRST_PAUSE_S = 2.0
HANDOFF_STOP_MAX_PAUSE_S = 60.0
#: What a stopping evaluation worker does with the rollouts that it runs: ``requeue`` cancels each one and gives it
#: back to the queue, where another worker starts it again; ``finish`` takes no new rollout and finishes each one,
#: and requeues those that still run at the end of the worker's ``finish_timeout_s``.
ON_STOP_CHOICES = ("requeue", "finish")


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


def failed_attempt(error: Exception, attempt: int, cause: str) -> ItemAttemptFailedError:
    """``error``, which fails attempt ``attempt`` of a rollout, with the record that the attempt has no score for
    ``cause``, a name of ``ROLLOUT_FAILURE_CAUSES`` (``FAILURE_CAUSE_METADATA``). The change that fails the attempt
    sets the record, so an attempt that does not end the item records nothing."""
    return ItemAttemptFailedError(error, {FAILURE_CAUSE_METADATA: {"attempt": attempt, "cause": cause}})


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

    def served_candidate(
        self, rollout: EvaluationRollout, lease_lost: threading.Event, attempt: int
    ) -> ServedArtifact | None:
        """Use the dedicated server that control prepared or ask inference to serve the candidate. Return the value that
        reaches it: None for a runtime with no address. Raise ``ReefError`` when inference fails or takes too long, so
        that the rollout fails and does not score 0.

        The serve items for one server run in order. The rollouts of an evaluation wait for one start
        and do not fill each serving slot of inference with the same start. A rollout that stops waiting cancels its
        item, so that inference does not start the candidate for a rollout that is gone."""
        if rollout.dedicated:
            # Control admits these rollouts only after the evaluation's serving item has finished.
            # Evaluations accepted before this protocol have no such item.
            found = self.queue.read_items(SERVING_QUEUE, [preparation_id(rollout.evaluation_id)], payload=False)
            if found:
                prepared = found[0]
                if prepared.scenario != rollout.scenario or prepared.state != "finished":
                    raise ReefError("the evaluation server is not ready")
                result = SERVE_ARTIFACT_KIND_CONTRACT.result_of(prepared)
                if result is None:
                    raise ReefError("inference returned no result for the evaluation server")
                return result.served
        item_id = self.queue.append(candidate_work(rollout, attempt)).id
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
        template = self.prepared_template(rollout)
        # The trial reads the task directory again when its verifier starts, so the directory stays until it ends.
        with (
            self.endpoints.held_task_version(rollout) as (task_directory, task_digest),
            contextlib.ExitStack() as resources,
        ):
            if rollout.task_digest is not None and task_digest != rollout.task_digest:
                raise ItemFailedError("the task resolver returned different files from the pinned version")
            prepared_images = prepared_task_images(template, task_digest)
            effective, services = rollout, None
            if rollout.agent is not None and rollout.agent.get("name") == PACKAGE:
                try:
                    owner = self.endpoints.task_owner(rollout)
                    if package_source(rollout.sandbox) == "workspace":
                        args = rollout.agent.get("kwargs")
                        if (
                            not owner
                            or owner != rollout.owner
                            or not isinstance(args, dict)
                            or args.get("scope") != scope_of(owner)
                        ):
                            raise ValueError("the application workspace changed")
                        item = args.get("item")
                        digest, _ = release_pin(args.get("release"))
                        if not isinstance(item, str):
                            raise ValueError("a managed package requires a pinned item")
                        files = self.endpoints.package_files(owner, item)
                        resources.enter_context(bind_release(owner, digest, files))
                    agent, services = resolve_package(rollout.agent, owner, rollout.sandbox, task_directory)
                    effective = replace(rollout, agent=agent)
                except (ValueError, OSError) as exc:
                    if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                        raise ItemDeferredError(f"waiting for Harbor package space: {exc}") from exc
                    raise ItemFailedError(str(exc)) from exc
            if rollout.tree is not None:
                # A retry runs the same task with the same tree, so a task that asks for what the tree's agent cannot
                # give fails for good, before its candidate is served.
                tools = task_agent_tools(get_adapter(rollout.tree.adapter), task_directory)
                if tools:
                    raise ItemFailedError(
                        f"task {rollout.task_name!r} needs {', '.join(tools)}, which adapter {rollout.tree.adapter!r} "
                        "does not give its agent"
                    )
            served = self.served_candidate(rollout, lease_lost, attempt)
            calls = RolloutCalls(self.endpoints, rollout, attempt, self.pending_calls)
            with (
                tempfile.TemporaryDirectory(prefix="reef-evaluation-") as work,
                self.endpoints.open(rollout, served) as endpoint,
            ):
                runner = self.rollout_runner(effective, endpoint, Path(work), task_directory, prepared_images, calls)
                if services is not None:
                    overlay_path = Path(work) / "services.yaml"
                    overlay_path.write_text(json.dumps(services), encoding="utf-8")
                    runner.application_overlay = overlay_path
                elif rollout.agent is not None and rollout.agent.get("name") == PACKAGE:
                    runner.offline_agent = True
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
                return self.trial_result(rollout, attempt, runner, result, calls, trial)

    def prepared_template(self, rollout: EvaluationRollout) -> WorkItem | None:
        """The template item of ``rollout``'s task on ``e2b``; None on another sandbox, or when the queue no longer
        holds the item. Raise ``ItemFailedError`` for a rollout that requires prepared templates when that item is
        missing or did not finish: the rollout fails for good with the item's error."""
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
        return template

    def rollout_runner(
        self,
        rollout: EvaluationRollout,
        endpoint: CandidateEndpoint,
        work_dir: Path,
        task_directory: Path,
        prepared_images: tuple[PreparedImage, ...],
        calls: RolloutCalls,
    ) -> TaskRolloutRunner:
        """The runner of one trial of ``rollout`` in ``work_dir``, whose agent calls the candidate at ``endpoint``.

        The agent is the rollout's own, or the agent of its harness tree, which reaches the capture proxy through the
        bridge in a remote sandbox and at ``agent_host`` on Docker. ``calls`` keeps each call as it ends, so the runner
        keeps no call body. The trial builds no template when the rollout requires prepared ones, and starts
        ``prepared_images``, when there are any, for the environments of ``task_directory``."""
        # A tree in a remote environment reaches the capture proxy through the bridge, on loopback (RFC #986).
        bridged = rollout.tree is not None and rollout.sandbox != "docker"
        return TaskRolloutRunner(
            reef_url=endpoint.url,
            scenario=rollout.scenario,
            model=rollout.model.name,
            model_adapter=rollout.model.adapter,
            token=endpoint.token,
            work_dir=work_dir,
            agent=(
                TreeHarness.from_spec(rollout.tree).agent(work_dir, bridge=bridged, task_directory=task_directory)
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

    def trial_result(
        self,
        rollout: EvaluationRollout,
        attempt: int,
        runner: TaskRolloutRunner,
        result: TaskRollout,
        calls: RolloutCalls,
        trial: Path | None,
    ) -> RolloutResult:
        """The result of attempt ``attempt`` of ``rollout`` from its ended trial: ``result`` of ``runner``, the
        kept ``calls``, and the trial directory ``trial``, which must still exist. First give the trial to the
        observer (``observe_trial``). Raise as ``score`` documents for a trial with no score of the candidate: a
        sandbox with no capacity, an invalid sandbox request, a provider refusal, a failed inference service, and a
        rollout that reached no model."""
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
            raise failed_attempt(
                ItemFailedError(f"the sandbox service refused the sandbox: {result.error}"),
                attempt,
                "sandbox_start_failed",
            )
        # A required tool-less agent step (such as a native sub-agent with ``tools: []``) fails the trial
        # with ``result.error``, so a refusal of the last call counts then.
        refusal = calls.refusal_and_cause(trial_failed=bool(result.error))
        if refusal is not None:
            # The agent met a provider refusal, so a score, 0 above all, would judge the provider, and a new
            # sandbox at once would meet the same refusal.
            refusal_error, refusal_cause = refusal
            raise failed_attempt(ItemFailedError(refusal_error), attempt, refusal_cause)
        service_failure = calls.service_failure()
        if service_failure is not None:
            # The agent stopped on a failed call or lost much of its time to them, so a score, 0 above all, would
            # judge the service. Another attempt can find the service well again.
            raise failed_attempt(ReefError(service_failure), attempt, "provider_unavailable")
        if not calls.answered:
            # A verifier can write a reward with no call, so that reward says nothing of the candidate's model. A
            # trial whose sandbox did not start makes no call either, so the attempt fails with the reason, and
            # the rollout is retried as any other failed attempt.
            no_model = ReefError(f"the rollout reached no model: {result.error or 'the agent made no model call'}")
            if exception_type in TRIAL_EXCEPTION_CAUSES:
                raise failed_attempt(no_model, attempt, TRIAL_EXCEPTION_CAUSES[exception_type])
            raise no_model
        score = runner.rollout_score(result)
        if score.is_failed:
            # The rollout's item finishes with this score, so the item has no error; keep the reason in the result.
            return RolloutResult(score, None, result.error, exception_type, calls.truncated, result.extra_instructions)
        # A trial that ended with an error can still have a score: the verifier scores what an agent left when
        # it ran out of time. The class of the error stays with the score, so a reader can count such rollouts.
        return RolloutResult(
            score,
            verifier_rewards(result.rewards),
            None,
            exception_type,
            calls.truncated,
            result.extra_instructions,
        )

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


__all__ = [
    "EvaluationRolloutWorker",
    "MovableAttempt",
    "check_finish_timeout",
    "prepared_task_images",
    "stop_sandboxes",
]

"""The evaluation service's worker: it runs one rollout of an evaluation and writes its score.

Control keeps an evaluation in the scenario's evaluation store, and adds one ``evaluation_rollout`` item for each of
its rollouts to the ``evaluations`` queue (``reef.control.evaluations.artifact_evaluations``; the queue's items are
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

A deployment that builds its own worker can give it a ``RolloutPreparer``
(``reef.evaluation.service.rollout_preparer``). The worker opens a preparation around each attempt. The preparation
gives the harness that the attempt runs, and wraps the lab of its trial.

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
import json
import logging
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from reef.core.evaluation.policy import RolloutRequest
from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE, ROLLOUT_FAILURE_CAUSES
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import (
    ATTEMPTS_METADATA,
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_WAIT_METADATA,
    SANDBOX_STOP_RECORD_METADATA,
    EvaluationRollout,
    RolloutAttempt,
    RolloutResult,
    candidate_work,
    compact_attempt_error,
    preparation_id,
    recorded_attempt_metadata,
    rollout_of,
    sandbox_requeue_count,
    sandbox_requeue_metadata,
    template_item_id,
)
from reef.core.work.images import PreparedImage
from reef.core.work.inference import SERVE_ARTIFACT_KIND_CONTRACT, SERVING_QUEUE
from reef.core.work.queue import WorkItem
from reef.evaluation.service.attempt import prepare_attempt
from reef.evaluation.service.calls import PendingCalls, RolloutCalls
from reef.evaluation.service.endpoints import CandidateEndpoint, CandidateEndpoints
from reef.evaluation.service.harnesses import TreeHarness
from reef.evaluation.service.lease import MovableAttempt, run_while_held, stop_sandboxes
from reef.evaluation.service.policy import ON_STOP_CHOICES, SERVE_POLL_S, SERVE_WAIT_S, check_finish_timeout
from reef.evaluation.service.rollout_preparer import RolloutPreparer
from reef.evaluation.service.rollout_results import RolloutRecords, trial_result
from reef.evaluation.service.trials import EvaluationTrial, TrialObserver
from reef.execution.sandbox.handoff import HandoffRecordError, SandboxHandoff
from reef.execution.sandbox.prepared_images import TaskImages
from reef.execution.sandbox.process import SANDBOX_CAPACITY_ERRORS
from reef.execution.workers import (
    ItemFailedError,
    ItemHandedBackError,
    QueueWorker,
    WorkerStoppedError,
    check_grace_seconds,
)
from reef.harness.harbor.releases import PACKAGE
from reef.harness.harbor.rollouts import TaskLab, TaskRolloutRunner, trial_exception_type
from reef.harness.harbor.runner import trial_directory
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.samples.generator import TaskRollout
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)

#: The address at which a task's container reaches this host, by default.
DEFAULT_AGENT_HOST = "host.docker.internal"


class EvaluationRolloutWorker(QueueWorker):
    """The worker of the evaluation service.

    Values: as ``QueueWorker``, on the rollouts of the evaluations queue, with one rollout in each slot;
    ``endpoints`` opens the candidate's model for each rollout; ``lab`` runs each Harbor trial, None for reef-eval's
    lab; ``trial_observer`` reads each trial before its directory is removed, None for none; ``rollout_preparer``
    prepares each attempt and wraps the lab of its trial, None for none; ``sandbox_handoff`` moves the sandboxes of an
    attempt when their sandbox service asks for it, None for none; ``agent_host`` is the
    address at which a task's container reaches this host. ``work_directory`` is the directory under which each trial
    has its own directory while it runs, made when it is missing, or None for the system's temp directory. Harbor
    bind-mounts log directories of the trial into the task's container, so the Docker daemon must see
    ``work_directory`` at the same path. ``on_stop`` is one of ``ON_STOP_CHOICES``: what the worker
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
        rollout_preparer: RolloutPreparer | None = None,
        sandbox_handoff: SandboxHandoff | None = None,
        agent_host: str = DEFAULT_AGENT_HOST,
        poll_seconds: float = 0.5,
        slots: int = 1,
        on_stop: str = "requeue",
        finish_timeout_s: float | None = None,
        work_directory: Path | None = None,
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
        self.records = RolloutRecords(queue, endpoints, trial_observer)
        self.rollout_preparer = rollout_preparer
        self.sandbox_handoff = sandbox_handoff
        self.agent_host = agent_host
        self.on_stop = on_stop
        self.finish_timeout_s = finish_timeout_s
        self.work_directory = work_directory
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

    def drain(self, grace_seconds: float) -> bool:
        """As ``QueueWorker.drain``; the store write of each captured call (``pending_calls``) must also end in that
        time. A write that failed ended too: the log names its call."""
        deadline = time.monotonic() + check_grace_seconds(grace_seconds)
        return super().drain(grace_seconds) and self.pending_calls.wait_at_most(
            0, timeout_seconds=max(0.0, deadline - time.monotonic())
        )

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
        (``EvaluationResults.settle``). The log and ``ATTEMPTS_METADATA`` keep ``reason``. When the worker no longer
        holds the item, a cancel or another worker has it, and nothing changes."""
        now = self.queue.current_time()
        delay_seconds = self.deferral_seconds(item)
        detail = compact_attempt_error(reason) or CAPACITY_WAIT_ERROR
        logger.info("worker %s parks %s for %.0f s: %s", self.worker_id, item.id, delay_seconds, detail)
        attempts = recorded_attempt_metadata(
            item,
            item.attempt_count,
            RolloutAttempt("deferred", error=detail, started_at=item.attempt_started_at, ended_at=now),
        )
        try:
            self.queue.give_back(
                EVALUATIONS_QUEUE,
                item.id,
                self.worker_id,
                available_at=now + delay_seconds,
                error=CAPACITY_WAIT_ERROR,
                deferred=True,
                claim=item,
                final=True,
                metadata={RETRY_WAIT_METADATA: True, ATTEMPTS_METADATA: attempts},
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def give_back_stopped(self, item: WorkItem) -> None:
        """Give ``item`` back because this worker is stopping, recording the attempt in ``ATTEMPTS_METADATA``."""
        attempts = recorded_attempt_metadata(
            item,
            item.attempt_count,
            RolloutAttempt(
                "stopped",
                error="the worker stopped",
                started_at=item.attempt_started_at,
                ended_at=self.queue.current_time(),
            ),
        )
        try:
            self.queue.give_back(
                EVALUATIONS_QUEUE,
                item.id,
                self.worker_id,
                claim=item,
                metadata={ATTEMPTS_METADATA: attempts},
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def give_back_handed_back(self, item: WorkItem, reason: str, metadata: Mapping[str, JsonValue]) -> None:
        """Give ``item`` back for a sandbox handoff, recording the attempt in ``ATTEMPTS_METADATA``."""
        detail = compact_attempt_error(reason) or "the worker handed the attempt back"
        attempts = recorded_attempt_metadata(
            item,
            item.attempt_count,
            RolloutAttempt(
                "handed_back",
                error=detail,
                started_at=item.attempt_started_at,
                ended_at=self.queue.current_time(),
            ),
        )
        super().give_back_handed_back(item, reason, {**metadata, ATTEMPTS_METADATA: attempts})

    def fail(
        self, item: WorkItem, error: str, *, retryable: bool, metadata: Mapping[str, JsonValue] | None = None
    ) -> None:
        """Fail ``item`` and record the attempt's failure and cause in ``ATTEMPTS_METADATA`` in the same change."""
        detail = compact_attempt_error(error) or "the work item failed"
        updated = dict(metadata or {})
        cause_record = updated.get(FAILURE_CAUSE_METADATA)
        cause = OTHER_FAILURE_CAUSE
        if (
            isinstance(cause_record, Mapping)
            and cause_record.get("attempt") == item.attempt_count
            and isinstance(cause_record.get("cause"), str)
            and cause_record["cause"] in ROLLOUT_FAILURE_CAUSES
        ):
            cause = cause_record["cause"]
        updated[ATTEMPTS_METADATA] = recorded_attempt_metadata(
            item,
            item.attempt_count,
            RolloutAttempt(
                "failed",
                error=detail,
                cause=cause,
                started_at=item.attempt_started_at,
                ended_at=self.queue.current_time(),
            ),
        )
        super().fail(item, error, retryable=retryable, metadata=updated)

    def served_candidate(
        self, rollout: EvaluationRollout, lease_lost: threading.Event, attempt: int
    ) -> ServedArtifact | None:
        """Use the dedicated server that control prepared or ask inference to serve the candidate. Return the value that
        reaches it: None for a runtime with no address. A rollout that calls the model that the scenario serves gives
        that route at once (``EvaluationRollout.served``), and nothing starts. Raise ``ReefError`` when inference fails or takes too long, so
        that the rollout fails and does not score 0.

        The serve items for one server run in order. The rollouts of an evaluation wait for one start
        and do not fill each serving slot of inference with the same start. A rollout that stops waiting cancels its
        item, so that inference does not start the candidate for a rollout that is gone."""
        if rollout.served is not None:
            return rollout.served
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

        With ``rollout_preparer``, the attempt runs in the block of ``RolloutPreparer.prepare``. The block opens after
        the check of the prepared templates and before the hold of the task directory, and closes last. Each later step
        uses the harness of the ``PreparedRollout``, and the trial runs in the lab of ``PreparedRollout.wrap_lab``. The
        rollout fails for good when the prepared one differs from it in a field other than ``agent`` and ``tree``: the
        other fields identify the work item, the candidate and the task.

        A rollout without a model (``rollout.model`` is None) has no candidate: no serving starts, no endpoint opens, and
        its score needs no model call.

        A sandbox capacity refusal raises ``ItemDeferredError``. An invalid sandbox request fails the rollout.
        Both leave the score unset, even if the agent already called the model.

        When a provider's limit refused a model call that reached the agent (``RolloutCalls.refusal``), the rollout
        fails for good with no score: for payment or access, also when later calls were answered; for a rate limit,
        only when no later call was answered. When a rollout makes tool-bearing calls, a refused last call without
        tools fails only a trial that failed with an error. When the inference service failed its model calls
        (``RolloutCalls.service_failure``), the attempt fails with no score, and the rollout is retried as any other
        failed attempt."""
        template = self.prepared_template(rollout)
        with prepare_attempt(rollout, attempt, template, self.endpoints, self.rollout_preparer) as held:
            rollout = held.prepared.rollout
            served = None if rollout.model is None else self.served_candidate(rollout, lease_lost, attempt)
            calls = RolloutCalls(self.endpoints, rollout, attempt, self.pending_calls)
            if self.work_directory is not None:
                self.work_directory.mkdir(parents=True, exist_ok=True)
            with (
                tempfile.TemporaryDirectory(prefix="reef-evaluation-", dir=self.work_directory) as work,
                (
                    contextlib.nullcontext() if rollout.model is None else self.endpoints.open(rollout, served)
                ) as endpoint,
            ):
                runner = self.rollout_runner(
                    held.effective, endpoint, Path(work), held.task_directory, held.images, calls
                )
                try:
                    runner.lab = held.prepared.wrap_lab(runner.lab)
                except asyncio.CancelledError as exc:
                    # As in ``preparation_of``: ``QueueWorker`` catches no cancellation.
                    raise ReefError("the rollout preparation was cancelled while it wrapped the lab") from exc
                if held.services is not None:
                    overlay_path = Path(work) / "services.yaml"
                    overlay_path.write_text(json.dumps(held.services), encoding="utf-8")
                    runner.application_overlay = overlay_path
                elif rollout.agent is not None and rollout.agent.get("name") == PACKAGE:
                    runner.offline_agent = True
                request = RolloutRequest(runner.harness, runner.policy_model, str(held.task_directory))
                try:
                    [result] = asyncio.run(self.run_trial(runner, request, lease_lost, movable))
                finally:
                    calls.close()
                    self.records.write_agent_calls(rollout, attempt, calls.submitted)
                # The trial directory is under ``work``, so read it before the block removes it.
                trial = trial_directory(result.trial_uri)
                self.records.keep_verifier_output(rollout, attempt, trial)
                exception_type = trial_exception_type(result.trial_uri)
                self.records.observe_trial(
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
                return trial_result(attempt, runner, result, calls, exception_type)

    async def run_trial(
        self,
        runner: TaskRolloutRunner,
        request: RolloutRequest,
        lease_lost: threading.Event,
        movable: MovableAttempt | None,
    ) -> list[TaskRollout]:
        """Run the one trial of ``request`` while the worker holds the rollout (``run_while_held``), then let the
        logging callbacks of its model calls end, also when the trial raises. A trial that the worker cancels gets no
        such wait, so its rollout goes back to the queue at once. The begin of a stop (``begin_stop``) and a lost lease
        end the wait, and the result stays: a stopping worker stores its results first, long before
        ``finish_timeout_s`` ends. The loops are made ready before the trial (``use_rollout_loops``), so the wait also
        covers the callbacks of a lab that does not make them ready itself."""
        # litellm takes a second or more to import, so a worker imports it with its first trial.
        from reef.harness.harbor import event_loops

        event_loops.use_rollout_loops()
        is_cancelled = False
        try:
            return await run_while_held(
                runner.run_rollouts_async([request], asyncio.Semaphore(1)),
                lease_lost,
                self.rollouts_cancelled,
                movable,
            )
        except (WorkLeaseLostError, WorkerStoppedError, ItemHandedBackError):
            is_cancelled = True
            raise
        finally:
            if not is_cancelled:
                with contextlib.suppress(WorkLeaseLostError, WorkerStoppedError):
                    await run_while_held(event_loops.flush_logging_callbacks(), lease_lost, self.stopped)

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
        endpoint: CandidateEndpoint | None,
        work_dir: Path,
        task_directory: Path,
        prepared_images: tuple[PreparedImage, ...],
        calls: RolloutCalls,
    ) -> TaskRolloutRunner:
        """The runner of one trial of ``rollout`` in ``work_dir``, whose agent calls the candidate at ``endpoint``;
        ``endpoint`` is None for a rollout without a model.

        The agent is the rollout's own, or the agent of its harness tree, which reaches the capture proxy through the
        bridge in a remote sandbox and at ``agent_host`` on Docker. ``calls`` keeps each call as it ends, so the runner
        keeps no call body. The trial builds no template when the rollout requires prepared ones, and starts
        ``prepared_images``, when there are any, for the environments of ``task_directory``."""
        # A tree in a remote environment reaches the capture proxy through the bridge, on loopback (RFC #986).
        bridged = rollout.tree is not None and rollout.sandbox != "docker"
        return TaskRolloutRunner(
            reef_url=None if endpoint is None else endpoint.url,
            scenario=rollout.scenario,
            model=None if rollout.model is None else rollout.model.name,
            model_adapter=None if rollout.model is None else rollout.model.adapter,
            token=None if endpoint is None else endpoint.token,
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


__all__ = ["EvaluationRolloutWorker"]

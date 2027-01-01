"""How Reef ends the artifact evaluations of a scenario as their rollouts end.

The evaluation service's workers run each ``evaluation_rollout`` item of the ``evaluations`` work queue.
``EvaluationResults`` reads the queue's changes in a thread. It adds the next rollouts of an evaluation under
``max_concurrent_rollouts``, stops an evaluation whose rollouts fail too often (``max_failed_fraction``), and, when
every rollout is final, stores the evaluation's ``PolicyEvaluation`` and gives it to the scenario's activation rule.
``reef.control.evaluation_progress`` holds the pure rollout and progress helpers, and
``reef.control.evaluations.artifact_evaluations`` starts evaluations and holds one ``EvaluationResults``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluation_progress import (
    CANCELLED_ERROR,
    STOPPED_ERROR,
    evaluation_progress,
    evaluation_stop_reason,
    planned_rollout,
    rollout_ended,
    rollout_parked,
    rollout_work,
    settled_state,
)
from reef.control.evaluation_reads import EvaluationReads
from reef.control.evaluations.activations import EvaluationActivations, StorageEvaluationSource
from reef.control.evaluations.reruns import PENDING_RERUNS, AutomaticOwnership, RerunPlan
from reef.control.evaluations.scheduling import queue_waiting_rollouts
from reef.control.evaluations.settlement import EvaluationFailure, PendingRollouts, plan_prefix, plan_settlement
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.serving import ScenarioServing
from reef.core.activation import Activate, ArtifactEvaluated
from reef.core.errors import InternalError, ScenarioDeletedError, ScenarioNotFoundError
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.evaluation.requests import ArtifactEvaluationRequest, harness_item
from reef.core.work.evaluation import (
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    PREPARATION_PREFIX,
    RETRY_STOP_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    item_position,
    preparation_id,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.evaluation.service.worker import SERVE_POLL_S, SERVE_WAIT_S
from reef.protocol.base import ReefError
from reef.storage.scenario.automatic import AUTOMATIC_START_PREFIX
from reef.storage.scenario.evaluations import EvaluationStore, KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)

#: The seconds between two reads of the queue's changes when nothing changed.
RESULT_POLL_SECONDS = 0.2
#: The seconds after which a settle at the end of a rollout's capacity wait runs again when it failed.
DUE_SETTLE_RETRY_SECONDS = 5.0
SERVER_FAILURE = "inference could not serve the evaluation: "


class EvaluationResults:
    """Ends the artifact evaluations of a service's scenarios as their rollouts end.

    Scenario access, rollout reads and serving belong to one deployment. Only settlement needs write access.
    The work retention interval determines how long missing initial work can be recovered.
    Service settings require a positive, finite interval.
    For a pending start with missing initial work, start_work_expired compares the evaluation's age
    with that interval. At or beyond the interval, recovery fails the evaluation because the queue
    may have removed completed work. Journaled automatic starts stay protected while active.
    For these and for younger starts, recovery appends the missing work.

    The optional thread runs read_results until the stopped event is set. The due_settles map holds
    times of the queue (``WorkQueue.current_time``) by scenario and evaluation ID. Its lock, due_settles_lock, also guards
    the EvaluationActivations instance (activations), which uses access and the dispatcher's serving service.

    Purpose: ``ArtifactEvaluations`` holds one: it ends an
    evaluation whose rollouts ended before it was stored (``settle``). At ``open``, it fails the evaluations whose
    rollouts the queue lost (``fail_stopped``).
    """

    def __init__(
        self, access: ScenarioAccess, reads: EvaluationReads, serving: ScenarioServing, work_retention_seconds: float
    ) -> None:
        self.access = access
        self.reads = reads
        self.work_retention_seconds = work_retention_seconds
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()
        #: The time from which each evaluation needs a settle that no change of its rollouts starts: the end of the
        #: capacity wait of a parked rollout (``settle``). By scenario and evaluation ID; ``read_results`` runs them.
        self.due_settles: dict[tuple[str, str], float] = {}
        self.due_settles_lock = threading.Lock()
        self.activations = EvaluationActivations(self.access, serving, self.due_settles_lock)
        self.automatic: AutomaticOwnership | None = None

    def open(self) -> None:
        """Start the thread that ends evaluations; a second call does nothing."""
        if self.thread is not None:
            return
        self.stopped.clear()
        self.thread = threading.Thread(target=self.read_results, name="reef-evaluation-results", daemon=True)
        self.thread.start()

    def close(self) -> None:
        """Stop the thread. Queued rollouts stay in the queue; another instance of the service ends them."""
        self.stopped.set()
        if self.thread is not None:
            # A marker read may still hold the scenario. Let it leave before the caller closes
            # the store or a subsequent open clears the stop event for a new reader.
            self.thread.join()
            self.thread = None

    def read_results(self) -> None:
        """Fail the evaluations whose rollouts the queue lost (``fail_stopped``), then settle each evaluation whose
        rollouts changed, and each one whose due settle time came (``due_settles``), until ``close``. A first read of
        the changes reads every item, so a new thread settles each evaluation, and finds the due times again."""
        reconcile_at: float | None = 0.0
        retry_scenarios: tuple[str, ...] | None = None
        sequence = 0
        replay_preparations_at: float | None = 0.0
        # The state of each rollout that its evaluation was settled with (``settled_state``). A change that leaves it,
        # such as a lease extension or a progress line, settles nothing: a settle would find what the last one found.
        settled: OrderedDict[str, tuple[str, int, bool]] = OrderedDict()
        settled_limit = 100_000
        while not self.stopped.is_set():
            if reconcile_at is not None and time.time() >= reconcile_at:
                try:
                    retry_scenarios = self.fail_stopped(retry_scenarios)
                except (SQLAlchemyError, ReefError, OSError, RuntimeError):
                    logger.exception("could not reconcile stopped evaluations")
                    reconcile_at = time.time() + DUE_SETTLE_RETRY_SECONDS
                else:
                    reconcile_at = time.time() + DUE_SETTLE_RETRY_SECONDS if retry_scenarios else None
            self.activations.reconcile_due(self.stopped)
            if self.stopped.is_set():
                return
            if replay_preparations_at is not None and time.time() >= replay_preparations_at:
                # Failure of this scan must not stall ordinary rollout settlement.
                try:
                    starts = self.reads.queue.items(
                        SERVING_QUEUE, id_prefix=PREPARATION_PREFIX, states=("failed", "finished"), payload=False
                    )
                except Exception:
                    logger.exception("could not read evaluation server starts")
                    replay_preparations_at = time.time() + DUE_SETTLE_RETRY_SECONDS
                else:
                    for start in starts:
                        self.settle_after(
                            start.scenario, start.id.removeprefix(PREPARATION_PREFIX), self.reads.queue.current_time()
                        )
                    replay_preparations_at = None
            try:
                changes = self.reads.queue.read_changes(EVALUATIONS_QUEUE, sequence, payload=False)
            except Exception:
                # The store can fail for a moment; the thread reads again after its poll time.
                logger.exception("could not read the evaluations queue")
                self.stopped.wait(RESULT_POLL_SECONDS)
                continue
            touched: dict[str, str] = {}
            states: dict[str, dict[str, tuple[str, int, bool]]] = {}
            for item in changes:
                sequence = item.changed_sequence
                if item.kind not in (EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND):
                    continue
                if settled.get(item.id) != settled_state(item):
                    # The ID names the evaluation, as the payload does.
                    evaluation_id = item_position(item.id)[0]
                    touched[evaluation_id] = item.scenario
                    states.setdefault(evaluation_id, {})[item.id] = settled_state(item)
            for evaluation_id, scenario in touched.items():
                # A final rollout may never change again after the queue cursor advances.
                if self.settle_changed(scenario, evaluation_id):
                    for item_id, item_state in states[evaluation_id].items():
                        settled[item_id] = item_state
                        settled.move_to_end(item_id)
                    while len(settled) > settled_limit:
                        settled.popitem(last=False)
                else:
                    self.settle_after(
                        scenario, evaluation_id, self.reads.queue.current_time() + DUE_SETTLE_RETRY_SECONDS
                    )
            now = self.reads.queue.current_time()
            with self.due_settles_lock:
                due = [key for key, due_at in self.due_settles.items() if due_at <= now]
                for key in due:
                    self.due_settles.pop(key)
                activations = self.activations.pop_due(time.time())
            for scenario, evaluation_id in due:
                if not self.settle_changed(scenario, evaluation_id):
                    self.settle_after(scenario, evaluation_id, now + DUE_SETTLE_RETRY_SECONDS)
            for activation_key, retry in activations.items():
                if self.stopped.is_set():
                    return
                # A failed activation of a waiting request ends no evaluation: the reader goes on with the
                # other evaluations, and logs the failure as ``settle_changed`` logs a failed settle.
                try:
                    self.activations.activate_due(activation_key, retry)
                except Exception:
                    logger.exception("could not activate artifact %s of %s", activation_key[2], activation_key[0])
            if not changes:
                self.stopped.wait(RESULT_POLL_SECONDS)

    def start_rerun(self, current: Scenario, stored: StoredEvaluation, plan: RerunPlan) -> StoredEvaluation:
        """Journal the plan before any mutation. A lost reply to the journal write needs a check too."""
        try:
            plan.save(current.store.states.open(PENDING_RERUNS), stored.evaluation_id)
            return self.finish_rerun(current, stored, plan)
        except Exception:
            self.settle_after(
                current.name, stored.evaluation_id, self.reads.queue.current_time() + DUE_SETTLE_RETRY_SECONDS
            )
            raise

    def finish_rerun(self, current: Scenario, stored: StoredEvaluation, plan: RerunPlan) -> StoredEvaluation:
        """Apply or supersede an accepted plan under the scenario lock, then retire its journal entry."""
        if plan.cancelled:
            updated = self.cancel_stored(current.name, current.store.evaluations, stored)
        else:
            updated = plan.apply(current.store, self.reads.queue, stored)
            # A retry can finish here through settlement or a repeated request after a lost reply.
            if self.automatic is not None and updated.request.component is not None:
                self.automatic.release_automatic_ownership(
                    current.name, updated.request.component, stored.evaluation_id
                )
        plan.complete(current.store, stored.evaluation_id)
        return updated

    def cancel_stored(self, scenario: str, store: EvaluationStore, stored: StoredEvaluation) -> StoredEvaluation:
        """Finish an earlier cancellation or cancel work that is still active."""
        evaluation_id = stored.evaluation_id
        if stored.state in ("queued", "running"):
            return self.cancel_active(scenario, store, evaluation_id)
        if evaluation_stop_reason(stored) == "cancelled":
            preparation = self.reads.preparation(evaluation_id)
            if preparation is not None and not preparation.final:
                self.reads.queue.cancel(SERVING_QUEUE, preparation.id, CANCELLED_ERROR)
            self.cancel_rollouts(scenario, store, stored)
        return stored

    def cancel_active(self, scenario: str, store: EvaluationStore, evaluation_id: str) -> StoredEvaluation:
        """Cancel an active evaluation under the scenario lock, before another rollout can start."""
        self.reads.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
        cancelled = store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
        self.cancel_rollouts(scenario, store, cancelled)
        return cancelled

    def cancel_rollouts(self, scenario: str, store: EvaluationStore, cancelled: StoredEvaluation) -> None:
        """Finish cancellation under the scenario lock, including retries after a partial queue failure."""
        evaluation_id = cancelled.evaluation_id
        items = self.reads.rollouts(evaluation_id, scenario, payload=False)
        templates = self.reads.templates(evaluation_id, scenario, payload=False)
        item_ids = [item.id for item in (*items, *templates.values())]
        if item_ids:
            self.reads.queue.cancel_items(EVALUATIONS_QUEUE, item_ids, CANCELLED_ERROR)
        updated_items = self.clear_wait_marks(scenario, evaluation_id, CANCELLED_ERROR)
        if not self.complete_ended_items(cancelled, updated_items, time.time()):
            return
        # Preserve progress already saved for this end, even if retention pruned some or all items.
        self.keep_progress(scenario, store, cancelled, items=updated_items, only_if_missing=True)

    def complete_ended_items(self, ended: StoredEvaluation, items: Sequence[WorkItem], now: float) -> bool:
        """Whether ``items`` can supply complete progress for ``ended`` without risking retention loss."""
        if not all(rollout_ended(item) for item in items):
            return False
        if not items:
            return (
                ended.finished_at is not None
                and evaluation_stop_reason(ended) == "cancelled"
                and ended.finished_at > now - self.work_retention_seconds
            )
        if ended.result is not None:
            scores = ended.result.scores
            return len(items) == len(scores.tasks) * scores.count
        if ended.finished_at is None:
            return False
        if ended.finished_at <= now - self.work_retention_seconds:
            # Within retention the sweeper protects even a partial plan from an early stop.
            # After that, missing items might have been deleted rather than never scheduled.
            planned = len(ended.request.task_names) * ended.request.rollouts_per_task
            return len(items) == planned
        return True

    def clear_wait_marks(self, scenario: str, evaluation_id: str, error: str) -> tuple[WorkItem, ...]:
        """Take ``RETRY_WAIT_METADATA`` off each rollout of an evaluation whose items a cancel or a stop just ended
        with ``error`` (``WorkQueue.cancel_items``), so that none of them waits. A rollout that a retry or a resume
        chose keeps the error of its last attempt. A rollout parked for want of capacity (``CAPACITY_WAIT_ERROR``)
        gets ``error`` in the same change (``WorkQueue.relabel_failed``), as if the cancel had ended it queued, so
        that ``rollout_cancelled`` and the evaluation's error say what ended it. The rollouts are read after the
        cancel: a worker parks only a rollout that it holds (``EvaluationRolloutWorker.defer``), and a cancelled one
        is final, so this read finds every rollout that a worker parked before the cancel."""
        items = self.reads.rollouts(evaluation_id, scenario, payload=False)
        updated: list[WorkItem] = []
        for item in items:
            if item.metadata.get(RETRY_WAIT_METADATA) is not True:
                updated.append(item)
                continue
            if item.error == CAPACITY_WAIT_ERROR:
                changed = self.reads.queue.relabel_failed(
                    EVALUATIONS_QUEUE, item.id, error, {RETRY_WAIT_METADATA: False}
                )
            else:
                changed = self.reads.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, False)
            if changed is not None:
                updated.append(replace(changed, payload={}))
        return tuple(updated)

    def settle_after(self, scenario: str, evaluation_id: str, due_at: float) -> None:
        """Let ``read_results`` settle the evaluation at ``due_at``, or earlier when it has an earlier due time."""
        with self.due_settles_lock:
            key = (scenario, evaluation_id)
            self.due_settles[key] = min(due_at, self.due_settles.get(key, due_at))

    def keep_progress(
        self,
        scenario: str,
        store: EvaluationStore,
        ended: StoredEvaluation,
        *,
        items: tuple[WorkItem, ...] | None = None,
        only_if_missing: bool = False,
    ) -> None:
        """Keep in ``store`` the progress of ``ended``, an evaluation that just ended
        (``EvaluationStore.keep_ended_progress``): the ``evaluation_progress`` that its rollouts give now, or None
        without rollouts or a dedicated start. Later reads can use that progress even after the queue deletes the
        items. With ``only_if_missing``, preserve any value already saved for that end. The caller holds the
        scenario's lock and ended the rollouts before the call; it keeps nothing while a rollout has not ended."""
        try:
            current_items = (
                self.reads.rollouts(ended.evaluation_id, scenario, payload=False) if items is None else items
            )
            if ended.finished_at is not None and all(rollout_ended(item) for item in current_items):
                progress = self.reads.progress(ended, current_items, time.time())
                store.keep_ended_progress(
                    ended.evaluation_id, ended.finished_at, progress, only_if_missing=only_if_missing
                )
        except (ReefError, OSError, ValueError):
            self.settle_after(
                scenario, ended.evaluation_id, self.reads.queue.current_time() + DUE_SETTLE_RETRY_SECONDS
            )
            raise

    def settle_changed(self, scenario: str, evaluation_id: str) -> bool:
        """Settle the evaluation ``evaluation_id`` of ``scenario``, whose rollout items changed (``settle``), and log
        a failure; return whether the settle ended without one. The queue keeps the rollout items of a deleted
        scenario until their retention ends, and the evaluation went with the scenario, so an unknown scenario is no
        failure."""
        try:
            self.settle(scenario, evaluation_id)
        except ScenarioNotFoundError:
            logger.debug("evaluation %s: its scenario %s no longer exists", evaluation_id, scenario)
        except Exception:
            logger.exception("could not end evaluation %s of %s", evaluation_id, scenario)
            return False
        return True

    def waiting_for_server(self, scenario: str, store: EvaluationStore, evaluation_id: str) -> bool:
        """Check one serving lease before either admission path. No worker waits for the server."""
        item = self.reads.preparation(evaluation_id)
        if item is None or item.state == "finished":
            return False
        now = self.reads.queue.current_time()
        # A retry resets available_at, so a resume gets the full startup window.
        if not item.final:
            if now < item.available_at + SERVE_WAIT_S:
                self.settle_after(scenario, evaluation_id, now + SERVE_POLL_S)
                return True
            # Inference can finish between the read and the timeout.
            stopped = self.reads.queue.cancel(
                SERVING_QUEUE, item.id, "the evaluation server did not become ready in time"
            )
            if stopped is not None and stopped.state == "finished":
                return False
            if stopped is not None:
                item = stopped
        error = f"{SERVER_FAILURE}{item.error}"
        self.clear_wait_marks(scenario, evaluation_id, error)
        failed = store.fail(evaluation_id, error=error, finished_at=time.time())
        self.keep_progress(scenario, store, failed)
        return True

    def settle_rollout_prefix(self, scenario: str, stored: StoredEvaluation) -> bool | None:
        """Admit rollouts from a contiguous queue prefix and return whether a worker holds a rollout.

        Return None if settlement needs complete rows.
        """
        request = stored.request
        per_task = request.rollouts_per_task
        if len(request.task_names) > 100_000 or per_task > 100_000:
            return None
        evaluation_id = stored.evaluation_id
        first_id = rollout_item_id(evaluation_id, 0, 0)
        counts = self.reads.queue.prefix_state_counts(
            EVALUATIONS_QUEUE,
            scenario=scenario,
            kind=EVALUATION_ROLLOUT_KIND,
            id_prefix=first_id.rsplit(":", 2)[0] + ":",
            marker=RETRY_WAIT_METADATA,
        )
        prefix = plan_prefix(stored, counts)
        if prefix is None:
            return None
        started, positions = prefix
        if positions:
            item = self.reads.queue.read(EVALUATIONS_QUEUE, first_id)
            if item is None or item.metadata.get(RETRY_STOP_METADATA):
                return None
            first = rollout_of(item)
            batch = [
                rollout_work(planned_rollout(first, request, *divmod(position, per_task))) for position in positions
            ]
            if len(batch) == 1:
                self.reads.queue.append(batch[0])
            else:
                self.reads.queue.append_many(batch)
        return started

    def settle(self, scenario: str, evaluation_id: str) -> None:
        """Start the evaluation once a worker took one of its rollouts or template items; stop it when too many of
        its ended rollouts failed (``max_failed_fraction``); while fewer than ``max_concurrent_rollouts`` rollouts are
        not final, queue again the rollouts that wait to run again (``rollout_waits``), then add the rollouts that wait
        for their first run; end the evaluation once all of them are in the queue and ended. When the queue no longer
        holds a rollout that a settle added, the evaluation fails with ``ROLLOUTS_LOST_ERROR``: the rollout does not run
        again.

        On e2b, the rollouts of a task wait for their first run until the task's template item is final. The
        evaluation keeps template items for the first ``TEMPLATE_TASKS_AHEAD`` tasks that have rollouts to add, and
        queues again each one that a cancel or a stop ended. A template item counts against no limit: its build holds
        no rollout slot. The rollouts of later tasks whose templates are ready start before those of a task whose
        template still builds, so a slow template holds back its own task only. A rollout that requires prepared
        templates and waits to run again also waits until its task's template item is final; until then it keeps no
        place of ``max_concurrent_rollouts`` from the rollouts of other tasks.

        A retry of a cancelled or stopped evaluation leaves cancelled and unstarted rollouts for a resume.
        Cancelled rollouts count as neither ended nor failed for the failure check. A retry of a failure stop
        without cancelled rollouts keeps a stop marker in rollout metadata (``RETRY_STOP_METADATA``) until a
        resume.

        A rollout that its worker parked for want of capacity (``rollout_parked``) waits as a rollout of a retry
        does, and also until its ``available_at``, the end of its wait. It holds no place meanwhile, so a ready rollout
        of the evaluation runs in its place. The settle asks ``read_results`` to run again at that time
        (``settle_after``). Queued again, it keeps its deferral count, which ``WorkQueue.retry`` resets, so that its
        next wait for capacity is longer."""
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            stored = evaluations.read(evaluation_id)
            if stored is None:
                return
            # A queue notification can arrive after any individual rerun write. Never let a
            # partial selection affect scoring, activation, or a decision to stop early.
            pending = RerunPlan.read(current.store.states.open(PENDING_RERUNS), evaluation_id)
            if pending is not None:
                stored = self.finish_rerun(current, stored, pending)
            if stored.finished_at is not None:
                # Startup replays retained items. Repair an interrupted end without repeating activation
                # or replacing a concurrent settlement, even when it saved a null progress value.
                if evaluation_id in evaluations.ended_progress([evaluation_id]):
                    return
                items = self.reads.rollouts(evaluation_id, scenario, payload=False)
                now = time.time()
                if not items:
                    start = self.reads.preparation(evaluation_id)
                    if start is None or not start.final:
                        return
                    failed_start = start.state == "failed" and stored.error == f"{SERVER_FAILURE}{start.error}"
                    # A cancellation can race with readiness. Only infer zero published rollouts
                    # while the sweeper still protects every item of this end.
                    cancelled = evaluation_stop_reason(stored) == "cancelled" and stored.finished_at > (
                        now - self.work_retention_seconds
                    )
                    if not (failed_start or cancelled):
                        return
                elif not self.complete_ended_items(stored, items, now):
                    return
                progress = evaluation_progress(stored, items, now)
                evaluations.keep_ended_progress(evaluation_id, stored.finished_at, progress, only_if_missing=True)
                return
            if self.waiting_for_server(scenario, evaluations, evaluation_id):
                return
            started = self.settle_rollout_prefix(scenario, stored)
            if started is not None:
                if stored.state == "queued" and started:
                    evaluations.begin(evaluation_id)
                return
            # Read under the lock: a retry changes the evaluation and its rollouts under it, and rollouts read
            # before it would count as failed again.
            request = stored.request
            # Only the shared rollout inputs need a payload. Retention can remove the first item, in which case
            # the first remaining rollout or template supplies those inputs as before.
            # Older requests can lack task names. Read those names and their scores from the same queue rows.
            if request.task_names:
                rollout_seed = self.reads.queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
                if rollout_seed is None and request.sandbox == "e2b":
                    seed = self.reads.queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 0))
                else:
                    seed = rollout_seed
            else:
                seed = None
            items = self.reads.rollouts(evaluation_id, scenario, payload=seed is None)
            templates = (
                self.reads.templates(evaluation_id, scenario, payload=seed is None) if request.sandbox == "e2b" else {}
            )
            plan = plan_settlement(request, current.activation_rule, seed, items, templates)
            if isinstance(plan, EvaluationFailure) and plan.item_error is not None:
                if plan.reason == "decided_stop":
                    logger.info("evaluation %s of %s stopped early: %s", evaluation_id, scenario, plan.error)
                else:
                    logger.warning("evaluation %s of %s stopped: %s", evaluation_id, scenario, plan.error)
                self.stop(
                    scenario,
                    evaluations,
                    evaluation_id,
                    (*items, *templates.values()),
                    item_error=plan.item_error,
                    error=plan.error,
                    stop_reason=plan.reason,
                )
                return
            if isinstance(plan, PendingRollouts):
                if plan.missing or plan.retries:
                    now = self.reads.queue.current_time()
                    waits = [
                        item.available_at for item in plan.retries if rollout_parked(item) and item.available_at > now
                    ]
                    if waits:
                        self.settle_after(scenario, evaluation_id, min(waits))
                    queue_waiting_rollouts(
                        self.reads.queue,
                        stored,
                        seed,
                        items,
                        templates,
                        plan.missing,
                        plan.retries,
                        now=now,
                    )
                started = any(item.state in ("assigned", "running") for item in (*items, *templates.values()))
                if stored.state == "queued" and started:
                    evaluations.begin(evaluation_id)
                return

            # Commit under the same lock as the snapshot so a retry cannot invalidate these scores.
            if not self.end(current, evaluation_id, request, plan):
                return
            marker = self.activations.finish_marker(scenario, request, evaluation_id)
        if marker is not None:
            self.activations.activate_finished(scenario, request, marker)

    def stop(
        self,
        scenario: str,
        store: EvaluationStore,
        evaluation_id: str,
        items: Sequence[WorkItem],
        *,
        item_error: str,
        error: str,
        stop_reason: str,
    ) -> None:
        """Stop the evaluation ``evaluation_id`` of ``scenario``: end each of its queue ``items`` that is not final
        with ``item_error``, take the wait marks off its rollouts, fail it in ``store`` with ``error`` and
        ``stop_reason``, and keep its progress.

        The rollouts end first, so that a reader that sees the failed evaluation counts them. The caller holds the
        scenario's lock, so no settle adds a rollout to the evaluation meanwhile.
        """
        self.reads.queue.cancel_items(EVALUATIONS_QUEUE, [item.id for item in items], item_error)
        updated_items = self.clear_wait_marks(scenario, evaluation_id, item_error)
        stopped = store.fail(evaluation_id, error=error, finished_at=time.time(), stop_reason=stop_reason)
        self.keep_progress(scenario, store, stopped, items=updated_items)

    def end(
        self,
        current: Scenario,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        result: PolicyEvaluation | EvaluationFailure,
    ) -> bool:
        """Persist final scores or failure under the scenario lock. Return whether to activate after release.

        A retry cannot change the rollouts between the read and the write. Release this lock before
        attempting activation so a pending commit can proceed. The serving change has its own lock
        scope, which must revalidate the marker in case a retry intervened.
        """
        activates = False
        commit_number: int | None = None
        try:
            evaluations = current.store.evaluations
            current_state = evaluations.read(evaluation_id)
            if current_state is not None and current_state.state == "queued":
                evaluations.begin(evaluation_id)
            if isinstance(result, PolicyEvaluation):
                # A score with a harness from an item says nothing of the harness that the deployment serves.
                # A candidate's publishing commit keeps it out of automatic activation, even after a restart
                # or a change to the scenario's activation rule. Explicit evaluations still keep their scores.
                # The tasks of a named benchmark can be tasks that the scenario trains on, and an evaluation of tasks
                # alone has no artifact to activate. A round that started an evaluation decides on its own.
                call = None if current_state is None else current_state.recipe_call
                if (
                    request.artifact_id is not None
                    and request.component is not None
                    and request.benchmark is None
                    and not (call is not None and call.from_round)
                    and harness_item(request.harness) is None
                    and not current.artifact_catalog.isolated_artifact(request.artifact_id)
                ):
                    score_request = current_state.request if current_state is not None else request
                    mean_score = (
                        result.mean_score
                        if score_request.collection is None
                        else score_request.collection.mean_score(result.scores)
                    )
                    evaluated = ArtifactEvaluated(
                        request.artifact_id,
                        result,
                        mean_score,
                        current.artifact_catalog.training_request_id(request.artifact_id),
                        current.artifact_catalog.source_uri(request.artifact_id),
                    )
                    try:
                        activates = isinstance(current.activation.handle(evaluated), Activate)
                    except Exception:
                        logger.exception(
                            "activation rule failed for artifact %s of %s", request.artifact_id, current.name
                        )
                        activates = False
                    if activates:
                        commit_number = current.artifact_catalog.artifact_commit_number(
                            request.artifact_id, request.component
                        )
                        active_commit = current.artifact_catalog.active_commit_number(request.component)
                        if commit_number is not None and active_commit is not None and commit_number < active_commit:
                            activates = False
                # Persist the end and the pending-activation marker in one transaction so a crash cannot lose it.
                finished = evaluations.finish(
                    evaluation_id,
                    result=result,
                    finished_at=time.time(),
                    activation_pending=activates,
                )
                if activates:
                    self.activations.remember_activation_commit(current.name, request, commit_number)
                if activates and finished.finished_at is not None:
                    self.activations.remember_pending_activation(
                        current.name, request, evaluation_id, finished.finished_at
                    )
                try:
                    self.keep_progress(current.name, evaluations, finished)
                except (ReefError, ValueError) as exc:
                    logger.warning("could not keep progress of evaluation %s: %s", evaluation_id, exc)
            else:
                failed = evaluations.fail(
                    evaluation_id,
                    error=result.error,
                    finished_at=time.time(),
                    stop_reason=result.reason,
                )
                self.keep_progress(current.name, evaluations, failed)
        except (InternalError, SQLAlchemyError, OSError, RuntimeError):
            # The end and its marker can already be committed despite a lost reply. A later
            # rollout settle sees a finished evaluation, so only marker recovery can activate it.
            if activates:
                self.activations.reconcile_later(current.name)
            raise
        except (ReefError, ValueError) as exc:
            if activates and isinstance(exc, ReefError) and exc.retryable:
                self.activations.reconcile_later(current.name)
                raise
            # The evaluation ended already: nothing is left to record it in.
            logger.warning("could not store the end of evaluation %s: %s", evaluation_id, exc)
            return False
        return activates

    def fail_stopped(self, scenarios: tuple[str, ...] | None = None) -> tuple[str, ...]:
        """Fail each queued or running evaluation whose rollouts are not in the queue, with ``STOPPED_ERROR``.

        Complete each pending keyed start first. An evaluation without initial work after this step lost its queue.
        Return the scenarios that need another scan. A pending resume can have no queue rows to wake the reader.
        """
        startup_source = (
            StorageEvaluationSource(self.access.registry.storage)
            if isinstance(self.access.registry, ScenarioRegistry)
            else None
        )
        names = self.access.registry.directory.names() if scenarios is None else scenarios
        failed: list[str] = []
        for scenario in names:
            if self.stopped.is_set():
                return ()
            try:
                if startup_source is not None:
                    # Inspect storage directly so idle scenarios are not loaded into ScenarioRegistry.
                    # The lock waits for an admission that stored its start and did not yet queue its first item.
                    with self.access.registry.lock_for(scenario):
                        if scenarios is not None and not self.access.registry.directory.has(scenario):
                            continue
                        with closing(startup_source.storage.open(scenario)) as session:
                            evaluations = session.evaluations
                            has_reruns = bool(session.states.open(PENDING_RERUNS).state_document_keys())
                            has_pending = isinstance(evaluations, KeyedEvaluationStore) and bool(
                                evaluations.pending_starts()
                            )
                            has_active = bool(evaluations.active())
                    if not has_pending and not has_active and not has_reruns:
                        continue
                with self.access.locked(scenario) as current:
                    evaluations = current.store.evaluations
                    pending = current.store.states.open(PENDING_RERUNS).state_documents()
                    if pending:
                        oldest = min(json.loads(document)["created_at"] for document in pending.values())
                        logger.warning(
                            "recovering %d pending evaluation reruns of %s, oldest %.1fs",
                            len(pending),
                            scenario,
                            time.time() - oldest,
                        )
                        for evaluation_id in pending:
                            self.settle_after(scenario, evaluation_id, self.reads.queue.current_time())
                    if isinstance(evaluations, KeyedEvaluationStore):
                        for evaluation_id, first_work_json in evaluations.pending_starts():
                            if evaluation_id in pending:
                                continue
                            started = evaluations.read(evaluation_id)
                            if started is not None and started.state in ("queued", "running"):
                                self.publish_start(evaluations, started, first_work_json)
                            # A cancelled start can still need its first work item when the client resumes it.
                            elif started is None or evaluation_stop_reason(started) != "cancelled":
                                evaluations.complete_start(evaluation_id)
                    for stored in evaluations.active():
                        if stored.evaluation_id in pending:
                            continue
                        if not self.reads.rollouts(
                            stored.evaluation_id, scenario, payload=False
                        ) and not self.reads.templates(stored.evaluation_id, scenario, payload=False):
                            if self.reads.preparation(stored.evaluation_id) is not None:
                                self.settle_after(scenario, stored.evaluation_id, self.reads.queue.current_time())
                                continue
                            evaluations.fail(
                                stored.evaluation_id,
                                error=STOPPED_ERROR,
                                finished_at=time.time(),
                                stop_reason="service_stopped",
                            )
            except (ScenarioDeletedError, ScenarioNotFoundError):
                continue
            except Exception:
                failed.append(scenario)
                logger.exception("could not fail the stopped evaluations of %s", scenario)
        if scenarios is None:
            self.activations.reconcile_pending_activations(source=startup_source, stopped=self.stopped)
        return tuple(failed)

    def start_work_expired(self, stored: StoredEvaluation) -> bool:
        """Return whether the queue could already have removed the initial work for this start."""
        return time.time() - stored.created_at >= self.work_retention_seconds

    def publish_start(
        self, evaluations: KeyedEvaluationStore, stored: StoredEvaluation, first_work_json: str
    ) -> StoredEvaluation:
        """Publish the pending work under the scenario lock, or fail if the queue could have removed it."""
        work = NewWork(**json.loads(first_work_json))
        if self.reads.queue.read(work.queue, work.id) is None:
            # The retention sweeper protects initial work while its automatic evaluation is active.
            # A journaled start can therefore recover a failed append even after a long outage.
            expired = self.start_work_expired(stored)
            if expired and evaluations.start_ids([stored.evaluation_id]).get(stored.evaluation_id, "").startswith(
                AUTOMATIC_START_PREFIX
            ):
                expired = False
            if expired:
                stored = evaluations.fail(
                    stored.evaluation_id, error=STOPPED_ERROR, finished_at=time.time(), stop_reason="service_stopped"
                )
            else:
                self.reads.queue.append(work)
        evaluations.complete_start(stored.evaluation_id)
        return stored

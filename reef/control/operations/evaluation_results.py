"""How Reef ends the artifact evaluations of a scenario as their rollouts end.

The evaluation service's workers run each ``evaluation_rollout`` item of the ``evaluations`` work queue.
``EvaluationResults`` reads the queue's changes in a thread. It adds the next rollouts of an evaluation under
``max_concurrent_rollouts``, stops an evaluation whose rollouts fail too often (``max_failed_fraction``), and, when
every rollout is final, stores the evaluation's ``PolicyEvaluation`` and gives it to the scenario's activation rule.
``reef.control.operations.evaluation_progress`` holds the pure rollout and progress helpers, and
``reef.control.operations.artifact_evaluations`` starts evaluations and holds one ``EvaluationResults``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Collection, Sequence

from reef.control.dispatcher import Dispatcher
from reef.control.operations.data import DataAccess
from reef.control.operations.evaluation_activations import EvaluationActivations
from reef.control.operations.evaluation_progress import (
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
from reef.control.operations.evaluation_scheduling import queue_waiting_rollouts
from reef.control.operations.evaluation_settlement import (
    EvaluationFailure,
    PendingRollouts,
    plan_prefix,
    plan_settlement,
)
from reef.control.recipe.interface.decisions import Activate
from reef.control.recipe.interface.events import ArtifactEvaluated
from reef.control.scenario.scenario import Scenario
from reef.core.errors import InternalError, ScenarioNotFoundError
from reef.core.evaluation.policy import PolicyEvaluation
from reef.core.evaluation.requests import ArtifactEvaluationRequest, harness_item
from reef.core.work.evaluation import (
    CAPACITY_WAIT_ERROR,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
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
from reef.protocol.base import JsonValue, ReefError
from reef.storage.scenario.evaluations import EvaluationStore, KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)

#: The seconds between two reads of the queue's changes when nothing changed.
RESULT_POLL_SECONDS = 0.2
#: The seconds after which a settle at the end of a rollout's capacity wait runs again when it failed.
DUE_SETTLE_RETRY_SECONDS = 5.0


#: How many of a scenario's newest evaluations ``fail_stopped`` reads.
MAX_STOPPED_EVALUATIONS = 1000


class EvaluationResults:
    """Ends the artifact evaluations of a service's scenarios as their rollouts end.

    The dispatcher supplies ScenarioAccess (access) and the WorkQueue (queue) that carries rollouts.
    The DataAccess in data uses the same queue, the dispatcher's settings, its optional data store
    and its image policy. EvaluationCallReads uses it to read stored calls.

    The float work_retention_seconds is the dispatcher's retention interval in seconds at construction.
    Service settings require a positive, finite interval.
    For a pending start with missing initial work, start_work_expired compares the evaluation's age
    with that interval. At or beyond the interval, recovery fails the evaluation because the queue
    may have removed completed work. Below it, recovery appends the missing work.

    The optional thread runs read_results until the stopped event is set. The due_settles map holds
    Unix times in seconds by scenario and evaluation ID. Its lock, due_settles_lock, also guards
    the EvaluationActivations instance (activations), which uses access and the dispatcher's serving service.

    Purpose: ``ArtifactEvaluations`` holds one: it lists an evaluation's rollouts (``rollouts``) and ends an
    evaluation whose rollouts ended before it was stored (``settle``). At ``open``, it fails the evaluations whose
    rollouts the queue lost (``fail_stopped``).
    """

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.access = dispatcher.access
        self.data = DataAccess.of(dispatcher)
        self.work_retention_seconds = dispatcher.work_retention_seconds
        self.queue = dispatcher.queue
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()
        #: The time from which each evaluation needs a settle that no change of its rollouts starts: the end of the
        #: capacity wait of a parked rollout (``settle``). By scenario and evaluation ID; ``read_results`` runs them.
        self.due_settles: dict[tuple[str, str], float] = {}
        self.due_settles_lock = threading.Lock()
        self.activations = EvaluationActivations(self.access, dispatcher.serving, self.due_settles_lock)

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
            self.thread.join(timeout=5)
            self.thread = None

    def rollouts(
        self,
        evaluation_id: str,
        scenario: str,
        *,
        payload: bool = True,
        states: Collection[str] | None = None,
    ) -> tuple[WorkItem, ...]:
        """The rollout items of one evaluation, in task and repeat order. The queue reads only the items of this
        evaluation: their IDs start with one prefix.

        Without ``payload``, each item has an empty payload. Each rollout's payload repeats the evaluation's harness,
        and a harness tree holds its files: a read for the states or the scores of the rollouts leaves the payloads
        out, so it does not grow with the size of the harness. The ID of such an item gives its task and repeat
        (``item_position``); the item gives no ``EvaluationRollout``."""
        prefix = rollout_item_id(evaluation_id, 0, 0).rsplit(":", 2)[0] + ":"
        found = self.queue.items(
            EVALUATIONS_QUEUE,
            scenario=scenario,
            kind=EVALUATION_ROLLOUT_KIND,
            id_prefix=prefix,
            states=states,
            payload=payload,
        )
        return tuple(sorted(found, key=lambda item: item_position(item.id)[1:]))

    def templates(self, evaluation_id: str, scenario: str, *, payload: bool = True) -> dict[int, WorkItem]:
        """The template items of one evaluation (``template_work``), by task index. Only an evaluation on e2b has
        them. Each item ID contains its task index, including when the caller omits payloads."""
        prefix = template_item_id(evaluation_id, 0).rsplit(":", 1)[0] + ":"
        found = self.queue.items(
            EVALUATIONS_QUEUE, scenario=scenario, kind=TASK_TEMPLATE_KIND, id_prefix=prefix, payload=payload
        )
        return {item_position(item.id)[1]: item for item in found}

    def read_results(self) -> None:
        """Fail the evaluations whose rollouts the queue lost (``fail_stopped``), then settle each evaluation whose
        rollouts changed, and each one whose due settle time came (``due_settles``), until ``close``. A first read of
        the changes reads every item, so a new thread settles each evaluation, and finds the due times again."""
        self.fail_stopped()
        sequence = 0
        # The state of each rollout that its evaluation was settled with (``settled_state``). A change that leaves it,
        # such as a lease extension or a progress line, settles nothing: a settle would find what the last one found.
        settled: dict[str, tuple[str, int, bool]] = {}
        while not self.stopped.is_set():
            try:
                changes = self.queue.read_changes(EVALUATIONS_QUEUE, sequence)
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
                # A failed settle keeps the earlier states, so the next change of a rollout settles again.
                if self.settle_changed(scenario, evaluation_id):
                    settled.update(states[evaluation_id])
            now = time.time()
            with self.due_settles_lock:
                due = [key for key, due_at in self.due_settles.items() if due_at <= now]
                for key in due:
                    self.due_settles.pop(key)
                activations = self.activations.pop_due(now)
            for scenario, evaluation_id in due:
                if not self.settle_changed(scenario, evaluation_id):
                    self.settle_after(scenario, evaluation_id, now + DUE_SETTLE_RETRY_SECONDS)
            for activation_key, retry in activations.items():
                # A failed activation of a waiting request ends no evaluation: the reader goes on with the
                # other evaluations, and logs the failure as ``settle_changed`` logs a failed settle.
                try:
                    self.activations.activate_due(activation_key, retry)
                except Exception:
                    logger.exception("could not activate artifact %s of %s", retry[0].artifact_id, activation_key[0])
            if not changes:
                self.stopped.wait(RESULT_POLL_SECONDS)

    def cancel_active(self, scenario: str, store: EvaluationStore, evaluation_id: str) -> StoredEvaluation:
        """Cancel an active evaluation under the scenario lock, before another rollout can start."""
        self.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
        cancelled = store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
        self.cancel_rollouts(scenario, store, cancelled)
        return cancelled

    def cancel_rollouts(self, scenario: str, store: EvaluationStore, cancelled: StoredEvaluation) -> None:
        """Finish cancellation under the scenario lock, including retries after a partial queue failure."""
        evaluation_id = cancelled.evaluation_id
        items = self.rollouts(evaluation_id, scenario, payload=False)
        templates = self.templates(evaluation_id, scenario, payload=False)
        self.queue.cancel_items(
            EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], CANCELLED_ERROR
        )
        self.clear_wait_marks(scenario, evaluation_id, CANCELLED_ERROR)
        self.keep_progress(scenario, store, cancelled)

    def clear_wait_marks(self, scenario: str, evaluation_id: str, error: str) -> None:
        """Take ``RETRY_WAIT_METADATA`` off each rollout of an evaluation whose items a cancel or a stop just ended
        with ``error`` (``WorkQueue.cancel_items``), so that none of them waits. A rollout that a retry or a resume
        chose keeps the error of its last attempt. A rollout parked for want of capacity (``CAPACITY_WAIT_ERROR``)
        gets ``error`` in the same change (``WorkQueue.relabel_failed``), as if the cancel had ended it queued, so
        that ``rollout_cancelled`` and the evaluation's error say what ended it. The rollouts are read after the
        cancel: a worker parks only a rollout that it holds (``EvaluationRolloutWorker.defer``), and a cancelled one
        is final, so this read finds every rollout that a worker parked before the cancel."""
        for item in self.rollouts(evaluation_id, scenario, payload=False):
            if item.metadata.get(RETRY_WAIT_METADATA) is not True:
                continue
            if item.error == CAPACITY_WAIT_ERROR:
                self.queue.relabel_failed(EVALUATIONS_QUEUE, item.id, error, {RETRY_WAIT_METADATA: False})
            else:
                self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, False)

    def settle_after(self, scenario: str, evaluation_id: str, due_at: float) -> None:
        """Let ``read_results`` settle the evaluation at ``due_at``, or earlier when it has an earlier due time."""
        with self.due_settles_lock:
            key = (scenario, evaluation_id)
            self.due_settles[key] = min(due_at, self.due_settles.get(key, due_at))

    def progress(self, stored: StoredEvaluation, items: Sequence[WorkItem], now: float) -> dict[str, JsonValue] | None:
        """A dedicated evaluation has a known plan and zero running rollouts while its server starts."""
        if not items and self.preparation(stored.evaluation_id) is None:
            return None
        return evaluation_progress(stored, items, now)

    def keep_progress(self, scenario: str, store: EvaluationStore, ended: StoredEvaluation) -> None:
        """Keep in ``store`` the progress of ``ended``, an evaluation that just ended
        (``EvaluationStore.keep_ended_progress``): the ``evaluation_progress`` that its rollouts give now, or None
        without rollouts or a dedicated start. Later reads can use that progress even after the queue deletes the
        items. The caller holds the scenario's lock and ended the rollouts
        before the call; it keeps nothing while a rollout has not ended."""
        items = self.rollouts(ended.evaluation_id, scenario, payload=False)
        if ended.finished_at is not None and all(rollout_ended(item) for item in items):
            progress = self.progress(ended, items, time.time())
            store.keep_ended_progress(ended.evaluation_id, ended.finished_at, progress)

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

    def preparation(self, evaluation_id: str) -> WorkItem | None:
        """Read the status and result of a dedicated start without loading the harness tree."""
        items = self.queue.read_items(SERVING_QUEUE, [preparation_id(evaluation_id)], payload=False)
        return items[0] if items else None

    def waiting_for_server(self, scenario: str, store: EvaluationStore, evaluation_id: str) -> bool:
        """Check one serving lease before either admission path. No worker waits for the server."""
        item = self.preparation(evaluation_id)
        if item is None or item.state == "finished":
            return False
        now = time.time()
        # A retry resets available_at, so a resume gets the full startup window.
        if not item.final:
            if now < item.available_at + SERVE_WAIT_S:
                self.settle_after(scenario, evaluation_id, now + SERVE_POLL_S)
                return True
            # Inference can finish between the read and the timeout.
            stopped = self.queue.cancel(SERVING_QUEUE, item.id, "the evaluation server did not become ready in time")
            if stopped is not None and stopped.state == "finished":
                return False
            if stopped is not None:
                item = stopped
        error = f"inference could not serve the evaluation: {item.error}"
        self.clear_wait_marks(scenario, evaluation_id, error)
        failed = store.fail(evaluation_id, error=error, finished_at=now)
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
        counts = self.queue.prefix_state_counts(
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
            item = self.queue.read(EVALUATIONS_QUEUE, first_id)
            if item is None or item.metadata.get(RETRY_STOP_METADATA):
                return None
            first = rollout_of(item)
            batch = [
                rollout_work(planned_rollout(first, request, *divmod(position, per_task))) for position in positions
            ]
            if len(batch) == 1:
                self.queue.append(batch[0])
            else:
                self.queue.append_many(batch)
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
        activates = False
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            stored = evaluations.read(evaluation_id)
            if stored is None or stored.state in ("finished", "failed"):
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
                rollout_seed = self.queue.read(EVALUATIONS_QUEUE, rollout_item_id(evaluation_id, 0, 0))
                if rollout_seed is None and request.sandbox == "e2b":
                    seed = self.queue.read(EVALUATIONS_QUEUE, template_item_id(evaluation_id, 0))
                else:
                    seed = rollout_seed
            else:
                seed = None
            items = self.rollouts(evaluation_id, scenario, payload=seed is None)
            templates = (
                self.templates(evaluation_id, scenario, payload=seed is None) if request.sandbox == "e2b" else {}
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
                    now = time.time()
                    waits = [
                        item.available_at for item in plan.retries if rollout_parked(item) and item.available_at > now
                    ]
                    if waits:
                        self.settle_after(scenario, evaluation_id, min(waits))
                    queue_waiting_rollouts(
                        self.queue,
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
            activates = self.end(current, evaluation_id, request, plan)
        if activates:
            self.activations.activate(scenario, request)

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
        self.queue.cancel_items(EVALUATIONS_QUEUE, [item.id for item in items], item_error)
        self.clear_wait_marks(scenario, evaluation_id, item_error)
        stopped = store.fail(evaluation_id, error=error, finished_at=time.time(), stop_reason=stop_reason)
        self.keep_progress(scenario, store, stopped)

    def end(
        self,
        current: Scenario,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        result: PolicyEvaluation | EvaluationFailure,
    ) -> bool:
        """Persist final scores or failure under the scenario lock. Return whether to activate after release.

        A retry cannot change the rollouts between the read and the write. Activation can wait for a
        commit that needs this lock, so the caller activates outside it.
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
                if harness_item(request.harness) is None and not current.artifact_catalog.isolated_artifact(
                    request.artifact_id
                ):
                    score_request = current_state.request if current_state is not None else request
                    mean_score = (
                        result.mean_score
                        if score_request.collection is None
                        else score_request.collection.mean_score(result.scores)
                    )
                    evaluated = ArtifactEvaluated(request.artifact_id, result, mean_score)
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
        except InternalError:
            raise
        except (ReefError, ValueError) as exc:
            # The evaluation ended already: nothing is left to record it in.
            logger.warning("could not store the end of evaluation %s: %s", evaluation_id, exc)
            return False
        return activates

    def fail_stopped(self) -> None:
        """Fail each queued or running evaluation whose rollouts are not in the queue, with ``STOPPED_ERROR``.

        Complete each pending keyed start first. An evaluation without initial work after this step lost its queue.
        Load each known scenario once.
        """
        for row in self.access.registry.list():
            scenario = row["scenario"]
            try:
                with self.access.locked(scenario) as current:
                    evaluations = current.store.evaluations
                    if isinstance(evaluations, KeyedEvaluationStore):
                        for evaluation_id, first_work_json in evaluations.pending_starts():
                            started = evaluations.read(evaluation_id)
                            if started is not None and started.state in ("queued", "running"):
                                self.publish_start(evaluations, started, first_work_json)
                            # A cancelled start can still need its first work item when the client resumes it.
                            elif started is None or evaluation_stop_reason(started) != "cancelled":
                                evaluations.complete_start(evaluation_id)
                    for stored in evaluations.newest(limit=MAX_STOPPED_EVALUATIONS):
                        if (
                            stored.state in ("queued", "running")
                            and not self.rollouts(stored.evaluation_id, scenario, payload=False)
                            and not self.templates(stored.evaluation_id, scenario, payload=False)
                        ):
                            if self.preparation(stored.evaluation_id) is not None:
                                self.settle_after(scenario, stored.evaluation_id, time.time())
                                continue
                            evaluations.fail(
                                stored.evaluation_id,
                                error=STOPPED_ERROR,
                                finished_at=time.time(),
                                stop_reason="service_stopped",
                            )
            except Exception:
                logger.exception("could not fail the stopped evaluations of %s", scenario)
        self.activations.reconcile_pending_activations()

    def start_work_expired(self, stored: StoredEvaluation) -> bool:
        """Return whether the queue could already have removed the initial work for this start."""
        return time.time() - stored.created_at >= self.work_retention_seconds

    def publish_start(
        self, evaluations: KeyedEvaluationStore, stored: StoredEvaluation, first_work_json: str
    ) -> StoredEvaluation:
        """Publish the pending work under the scenario lock, or fail if the queue could have removed it."""
        work = NewWork(**json.loads(first_work_json))
        if self.queue.read(work.queue, work.id) is None:
            if self.start_work_expired(stored):
                stored = evaluations.fail(
                    stored.evaluation_id, error=STOPPED_ERROR, finished_at=time.time(), stop_reason="service_stopped"
                )
            else:
                self.queue.append(work)
        evaluations.complete_start(stored.evaluation_id)
        return stored

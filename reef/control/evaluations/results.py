"""How Reef ends the artifact evaluations of a scenario as their rollouts end.

The evaluation service's workers run each ``evaluation_rollout`` item of the ``evaluations`` work queue.
``ResultReader`` follows queue changes. ``EvaluationResults`` adds the next rollouts of an evaluation under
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
from collections.abc import Callable

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluation_progress import (
    STOPPED_ERROR,
    planned_rollout,
    rollout_parked,
    rollout_work,
)
from reef.control.evaluation_work import EvaluationWork
from reef.control.evaluations import polling
from reef.control.evaluations.activations import EvaluationActivations, StorageEvaluationSource
from reef.control.evaluations.cleanup import SERVER_FAILURE, EvaluationCleanup
from reef.control.evaluations.polling import SettlementCursor, SettlementSchedule
from reef.control.evaluations.recovery import reconcile_scenario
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
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    PREPARATION_PREFIX,
    RETRY_STOP_METADATA,
    RETRY_WAIT_METADATA,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import NewWork
from reef.evaluation.service.policy import SERVE_POLL_S, SERVE_WAIT_S
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.automatic import AUTOMATIC_START_PREFIX
from reef.storage.scenario.evaluations import EvaluationStore, KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)


class ResultReader:
    """Own one polling thread and its stop event.

    The queue, timer schedule and activation retries outlive each reader. Only the running
    thread holds callbacks for startup reconciliation and transactional settlement.
    """

    def __init__(self, queue: WorkQueue, schedule: SettlementSchedule, activations: EvaluationActivations) -> None:
        self.queue = queue
        self.schedule = schedule
        self.activations = activations
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()

    def open(
        self, reconcile: Callable[[tuple[str, ...] | None], tuple[str, ...]], settle: Callable[[str, str], bool]
    ) -> None:
        """Start the thread that ends evaluations; a second call does nothing."""
        if self.thread is not None:
            return
        self.stopped.clear()
        self.thread = threading.Thread(
            target=self.read_results, args=(reconcile, settle), name="reef-evaluation-results", daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        """Stop the thread. Queued rollouts stay in the queue; another instance of the service ends them."""
        self.stopped.set()
        if self.thread is not None:
            # A marker read may still hold the scenario. Let it leave before the caller closes
            # the store or a subsequent open clears the stop event for a new reader.
            self.thread.join()
            self.thread = None

    def read_results(
        self, reconcile: Callable[[tuple[str, ...] | None], tuple[str, ...]], settle: Callable[[str, str], bool]
    ) -> None:
        """Fail the evaluations whose rollouts the queue lost (``fail_stopped``), then settle each evaluation whose
        rollouts changed, and each one whose due settle time came (``schedule``), until ``close``. A first read of
        the changes reads every item, so a new thread settles each evaluation, and finds the due times again."""
        reconcile_at: float | None = 0.0
        retry_scenarios: tuple[str, ...] | None = None
        cursor = SettlementCursor()
        replay_preparations_at: float | None = 0.0
        while not self.stopped.is_set():
            if reconcile_at is not None and time.time() >= reconcile_at:
                try:
                    retry_scenarios = reconcile(retry_scenarios)
                except (SQLAlchemyError, ReefError, OSError, RuntimeError):
                    logger.exception("could not reconcile stopped evaluations")
                    reconcile_at = time.time() + polling.DUE_SETTLE_RETRY_SECONDS
                else:
                    reconcile_at = time.time() + polling.DUE_SETTLE_RETRY_SECONDS if retry_scenarios else None
            self.activations.reconcile_due(self.stopped)
            if self.stopped.is_set():
                return
            if replay_preparations_at is not None and time.time() >= replay_preparations_at:
                # Failure of this scan must not stall ordinary rollout settlement.
                try:
                    starts = self.queue.items(
                        SERVING_QUEUE, id_prefix=PREPARATION_PREFIX, states=("failed", "finished"), payload=False
                    )
                except Exception:
                    logger.exception("could not read evaluation server starts")
                    replay_preparations_at = time.time() + polling.DUE_SETTLE_RETRY_SECONDS
                else:
                    for start in starts:
                        self.schedule.settle_after(
                            start.scenario, start.id.removeprefix(PREPARATION_PREFIX), self.queue.current_time()
                        )
                    replay_preparations_at = None
            try:
                changes = self.queue.read_changes(EVALUATIONS_QUEUE, cursor.sequence, payload=False)
            except Exception:
                # The store can fail for a moment; the thread reads again after its poll time.
                logger.exception("could not read the evaluations queue")
                self.stopped.wait(polling.RESULT_POLL_SECONDS)
                continue
            cursor.apply(changes, settle, self.schedule, self.queue, polling.DUE_SETTLE_RETRY_SECONDS)
            activations = self.schedule.apply_due(
                self.queue.current_time(), self.activations, settle, polling.DUE_SETTLE_RETRY_SECONDS
            )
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
                self.stopped.wait(polling.RESULT_POLL_SECONDS)


class EvaluationResults:
    """Ends the artifact evaluations of a service's scenarios as their rollouts end.

    Scenario access, rollout reads and serving belong to one deployment. Only settlement needs write access.
    The work retention interval determines how long missing initial work can be recovered.
    Service settings require a positive, finite interval.
    For a pending start with missing initial work, start_work_expired compares the evaluation's age
    with that interval. At or beyond the interval, recovery fails the evaluation because the queue
    may have removed completed work. Journaled automatic starts stay protected while active.
    For these and for younger starts, recovery appends the missing work.

    The reader drives settlement. The schedule holds due
    times of the queue (``WorkQueue.current_time``) by scenario and evaluation ID. The schedule lock also guards
    the EvaluationActivations instance (activations), which uses access and the dispatcher's serving service.

    Purpose: ``ArtifactEvaluations`` holds one: it ends an
    evaluation whose rollouts ended before it was stored (``settle``). At ``open``, it fails the evaluations whose
    rollouts the queue lost (``fail_stopped``).
    """

    def __init__(
        self, access: ScenarioAccess, reads: EvaluationWork, serving: ScenarioServing, work_retention_seconds: float
    ) -> None:
        self.access = access
        self.reads = reads
        self.schedule = SettlementSchedule()
        self.activations = EvaluationActivations(self.access, serving, self.schedule.lock)
        self.automatic = AutomaticOwnership()
        self.cleanup = EvaluationCleanup(reads, self.schedule, work_retention_seconds)
        self.reader = ResultReader(reads.queue, self.schedule, self.activations)

    def open(self) -> None:
        self.reader.open(self.fail_stopped, self.settle_changed)

    def close(self) -> None:
        self.reader.close()

    def start_rerun(self, current: Scenario, stored: StoredEvaluation, plan: RerunPlan) -> StoredEvaluation:
        """Journal the plan before any mutation. A lost reply to the journal write needs a check too."""
        try:
            plan.save(current.store.states.open(PENDING_RERUNS), stored.evaluation_id)
            return self.finish_rerun(current, stored, plan)
        except Exception:
            self.settle_after(
                current.name, stored.evaluation_id, self.reads.queue.current_time() + polling.DUE_SETTLE_RETRY_SECONDS
            )
            raise

    def finish_rerun(self, current: Scenario, stored: StoredEvaluation, plan: RerunPlan) -> StoredEvaluation:
        """Apply or supersede an accepted plan under the scenario lock, then retire its journal entry."""
        if plan.cancelled:
            updated = self.cleanup.cancel_stored(current.name, current.store.evaluations, stored)
        else:
            updated = plan.apply(current.store, self.reads.queue, stored)
            # A retry can finish here through settlement or a repeated request after a lost reply.
            if updated.request.component is not None:
                self.automatic.release_automatic_ownership(
                    current.name, updated.request.component, stored.evaluation_id
                )
        plan.complete(current.store, stored.evaluation_id)
        return updated

    def settle_after(self, scenario: str, evaluation_id: str, due_at: float) -> None:
        """Let ``ResultReader.read_results`` settle the evaluation at ``due_at``, or earlier when it has an earlier due time."""
        self.schedule.settle_after(scenario, evaluation_id, due_at)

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
        self.cleanup.clear_wait_marks(scenario, evaluation_id, error)
        failed = store.fail(evaluation_id, error=error, finished_at=time.time())
        self.cleanup.keep_progress(scenario, store, failed)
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
                self.cleanup.repair_progress(scenario, evaluations, stored)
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
                self.cleanup.stop(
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
                    self.cleanup.keep_progress(current.name, evaluations, finished)
                except (ReefError, ValueError) as exc:
                    logger.warning("could not keep progress of evaluation %s: %s", evaluation_id, exc)
            else:
                failed = evaluations.fail(
                    evaluation_id,
                    error=result.error,
                    finished_at=time.time(),
                    stop_reason=result.reason,
                )
                self.cleanup.keep_progress(current.name, evaluations, failed)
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
            if self.reader.stopped.is_set():
                return ()
            try:
                reconcile_scenario(
                    scenario,
                    self.access,
                    self.reads,
                    self.schedule,
                    startup_source,
                    retry=scenarios is not None,
                    publish_start=self.publish_start,
                )
            except (ScenarioDeletedError, ScenarioNotFoundError):
                continue
            except Exception:
                failed.append(scenario)
                logger.exception("could not fail the stopped evaluations of %s", scenario)
        if scenarios is None:
            self.activations.reconcile_pending_activations(source=startup_source, stopped=self.reader.stopped)
        return tuple(failed)

    def start_work_expired(self, stored: StoredEvaluation) -> bool:
        """Return whether the queue could already have removed the initial work for this start."""
        return time.time() - stored.created_at >= self.cleanup.work_retention_seconds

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

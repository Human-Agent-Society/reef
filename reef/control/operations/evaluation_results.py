"""How Reef ends the artifact evaluations of a scenario as their rollouts end.

The evaluation service's workers run each ``evaluation_rollout`` item of the ``evaluations`` work queue.
``EvaluationResults`` reads the queue's changes in a thread. It adds the next rollouts of an evaluation under
``max_concurrent_rollouts``, stops an evaluation whose rollouts fail too often (``max_failed_fraction``), and, when
every rollout is final, stores the evaluation's ``PolicyEvaluation`` and gives it to the scenario's activation rule.
``reef.control.operations.evaluation_progress`` holds the pure rollout and progress helpers, and
``reef.control.operations.artifact_evaluations`` starts evaluations and holds one ``EvaluationResults``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Sequence
from typing import cast

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_activations import EvaluationActivations
from reef.control.operations.evaluation_progress import (
    CANCELLED_ERROR,
    DECIDED_ERROR,
    DECIDED_STOP_PREFIX,
    FAILURE_STOP_PREFIX,
    FAILURES_ERROR,
    ROLLOUTS_LOST_ERROR,
    evaluation_progress,
    planned_rollout,
    rollout_cancelled,
    rollout_ended,
    rollout_failed,
    rollout_result,
    rollout_waits,
    rollout_work,
    settled_state,
)
from reef.control.operations.evaluation_results_end import EvaluationResultsFinisher, EvaluationResultsFinisherHost
from reef.core.errors import ScenarioNotFoundError
from reef.core.evaluation import ArtifactEvaluationRequest, PolicyEvaluation
from reef.core.work.evaluation import (
    CAPACITY_WAIT_ERROR,
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    item_position,
    preparation_id,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import WorkItem
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.harnesses import rollout_harness
from reef.evaluation.service.worker import SERVE_POLL_S, SERVE_WAIT_S
from reef.protocol.base import JsonValue
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores
from reef.storage.scenario.evaluations import EvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)

#: The rollouts that must end before Reef checks ``max_failed_fraction``; a smaller evaluation checks at its end.
FAILURE_CHECK_ROLLOUTS = 10
#: The seconds between two reads of the queue's changes when nothing changed.
RESULT_POLL_SECONDS = 0.2
#: The seconds after which a settle at the end of a rollout's capacity wait runs again when it failed.
DUE_SETTLE_RETRY_SECONDS = 5.0


class EvaluationResults(EvaluationResultsFinisherHost):
    """Ends the artifact evaluations of a service's scenarios as their rollouts end.

    Values: ``dispatcher`` holds the scenarios and the activation of an evaluated artifact; ``queue`` is its work
    queue, which carries the rollouts. ``thread`` runs ``read_results`` between ``open`` and ``close``.
    ``activations`` records and executes pending activations. ``finisher`` stops evaluations, queues waiting
    rollouts, stores final results, and recovers stopped starts.

    Purpose: ``ArtifactEvaluations`` holds one: it lists an evaluation's rollouts (``rollouts``) and ends an
    evaluation whose rollouts ended before it was stored (``settle``). At ``open``, it fails the evaluations whose
    rollouts the queue lost (``finisher.fail_stopped``).
    """

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher
        self.queue = dispatcher.queue
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()
        #: The time from which each evaluation needs a settle that no change of its rollouts starts: the end of the
        #: capacity wait of a parked rollout (``settle``). By scenario and evaluation ID; ``read_results`` runs them.
        self.due_settles: dict[tuple[str, str], float] = {}
        self.due_settles_lock = threading.Lock()
        self.activations = EvaluationActivations(dispatcher, self.due_settles_lock)
        self.finisher = EvaluationResultsFinisher(self)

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
        self.finisher.fail_stopped()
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
        if not counts or "failed" in counts or any(marked for _, _, marked in counts.values()):
            return None
        held = sum(count for count, _, _ in counts.values())
        finished = counts.get("finished", (0, "", False))[0]
        active = held - finished
        total = len(request.task_names) * per_task
        # A finished item can hold a failed score. Read its result once the failure check can stop the evaluation.
        if request.max_failed_fraction is not None and finished >= min(FAILURE_CHECK_ROLLOUTS, total):
            return None
        if request.stop_when_decided and finished > 0:
            return None
        started = bool(counts.keys() & {"assigned", "running"})
        if held == total and active and (request.sandbox != "e2b" or started or stored.state == "running"):
            return started
        if held == total or request.sandbox == "e2b":
            return None
        # A retained prefix has exactly one item per position through the largest ID.
        if held > total or max(largest for _, largest, _ in counts.values()) != rollout_item_id(
            evaluation_id, *divmod(held - 1, per_task)
        ):
            return None
        free = total - held if request.max_concurrent_rollouts is None else request.max_concurrent_rollouts - active
        positions = range(held, min(total, held + free))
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
        with self.dispatcher.locked_scenario(scenario) as current:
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
            per_task = request.rollouts_per_task
            total = len(request.task_names) * per_task

            # Stop the evaluation when the queue lost rollouts, when too many ended rollouts failed, or when the
            # activation rule already decided that the artifact fails.
            # Settle adds the rollouts of a task in repeat order and, off e2b, the tasks in order. A rollout that the
            # queue does not hold below the highest held one of its run (the task on e2b, else the evaluation) was
            # added and lost. Retention keeps the items of an evaluation that has not ended, so only a store that
            # lost items gets here. The evaluation fails rather than run the rollout again (issue #1888).
            offsets: dict[int, list[int]] = {}
            for item in items:
                index, repeat = item_position(item.id)[1:]
                if request.sandbox == "e2b":
                    offsets.setdefault(index, []).append(repeat)
                else:
                    offsets.setdefault(0, []).append(index * per_task + repeat)
            if any(max(held) + 1 != len(held) for held in offsets.values()):
                logger.warning(
                    "evaluation %s of %s failed: the queue lost some of its rollouts", evaluation_id, scenario
                )
                self.finisher.stop(
                    scenario,
                    evaluations,
                    evaluation_id,
                    (*items, *templates.values()),
                    item_error=ROLLOUTS_LOST_ERROR,
                    error=ROLLOUTS_LOST_ERROR,
                    stop_reason="rollouts_lost",
                )
                return
            ended = [item for item in items if rollout_ended(item) and not rollout_cancelled(item)]
            failed = sum(rollout_failed(item) for item in ended)
            limit = request.max_failed_fraction
            if limit is not None and len(ended) >= min(FAILURE_CHECK_ROLLOUTS, total) and failed > limit * len(ended):
                error = (
                    f"{FAILURE_STOP_PREFIX} {failed} of {len(ended)} ended ({failed / len(ended):.0%}), "
                    f"over the limit of {limit:.0%}"
                )
                logger.warning("evaluation %s of %s stopped: %s", evaluation_id, scenario, error)
                self.finisher.stop(
                    scenario,
                    evaluations,
                    evaluation_id,
                    (*items, *templates.values()),
                    item_error=FAILURES_ERROR,
                    error=error,
                    stop_reason="failure_stop",
                )
                return
            decided_stop_bypassed = any(
                item.metadata.get(DECIDED_STOP_BYPASS_METADATA) for item in (*items, *templates.values())
            )
            rule = current.activation_rule
            if (
                not decided_stop_bypassed
                and request.stop_when_decided
                and 0 < len(ended) < total
                and type(rule) is EvaluatedActivation
                and rule.decided_outcome(
                    total,
                    [None if rollout_failed(item) else rollout_result(item).score.value for item in ended],
                    score_bounds=None,
                )
                == "fail"
            ):
                error = (
                    f"{DECIDED_STOP_PREFIX} cannot reach activation threshold after {len(ended)} of {total} rollouts"
                )
                logger.info("evaluation %s of %s stopped early: %s", evaluation_id, scenario, error)
                self.finisher.stop(
                    scenario,
                    evaluations,
                    evaluation_id,
                    (*items, *templates.values()),
                    item_error=DECIDED_ERROR,
                    error=error,
                    stop_reason="decided_stop",
                )
                return

            # Queue the rollouts that wait, while the evaluation has free places.
            cancelled = [item for item in items if rollout_cancelled(item)]
            unstarted_at_stop = next(
                (
                    cast(int, item.metadata[RETRY_STOP_METADATA])
                    for item in items
                    if item.metadata.get(RETRY_STOP_METADATA)
                ),
                0,
            )
            # Each rollout has a fixed ID, so two settles at once add it once. The rollouts to add are those that the
            # queue does not hold, in task and repeat order.
            held = {item_position(item.id)[1:] for item in items}
            missing = [position for position in range(total) if divmod(position, per_task) not in held]
            waiting = 0 if unstarted_at_stop else len(missing)
            retry_waiting = [item for item in items if rollout_waits(item)]
            if waiting > 0 or retry_waiting:
                self.finisher.queue_waiting_rollouts(
                    scenario,
                    stored,
                    seed,
                    items,
                    templates,
                    missing,
                    retry_waiting,
                    new_rollout_count=waiting,
                    waits_for_resume=bool(cancelled or unstarted_at_stop),
                )
            if (waiting > 0 and not cancelled) or retry_waiting or not all(item.final for item in items):
                started = any(item.state in ("assigned", "running") for item in (*items, *templates.values()))
                if stored.state == "queued" and started:
                    evaluations.begin(evaluation_id)
                return

            # Every rollout in the queue ended: end the evaluation.
            unstarted_stop_reason = next(
                (
                    cast(str, item.metadata[RETRY_STOP_REASON_METADATA])
                    for item in items
                    if item.metadata.get(RETRY_STOP_REASON_METADATA)
                ),
                "failure_stop",
            )
            result, end_error, end_reason = evaluation_end(
                request, seed, items, cancelled, len(missing), unstarted_at_stop, unstarted_stop_reason
            )
            # The end is stored under the lock that the rollouts were read under: a retry that came between the two
            # would queue rollouts again, and the evaluation would end with the scores from before the retry.
            activates = self.finisher.end(
                current, evaluation_id, request, result=result, error=end_error, stop_reason=end_reason
            )
        if activates:
            self.activations.activate(scenario, request)


def evaluation_end(
    request: ArtifactEvaluationRequest,
    seed: WorkItem | None,
    items: Sequence[WorkItem],
    cancelled: Sequence[WorkItem],
    missing_count: int,
    unstarted_at_stop: int,
    unstarted_stop_reason: str,
) -> tuple[PolicyEvaluation | None, str | None, str | None]:
    """Return the end of an evaluation whose rollout ``items`` in the queue all ended: its result, its error and its
    stop reason (``EVALUATION_STOP_REASONS``). Exactly one of the result and the error is None.

    ``seed`` is the first rollout item with its payload, or None when ``items`` hold their payloads. ``cancelled``
    are the rollouts that a cancel or a stop ended, and ``missing_count`` the count of rollouts that the queue does
    not hold. ``unstarted_at_stop`` is the count of unstarted rollouts that a retry of a stopped evaluation kept
    (``RETRY_STOP_METADATA``, or True from an older marker), or 0, and ``unstarted_stop_reason`` the reason of that
    stop.

    An evaluation with cancelled rollouts, or with unstarted rollouts that a stop kept, fails with an error that
    says again what ended it: a cancel, a decided stop, or the failure check. Any other evaluation finishes with
    the scores of its rollouts by task.
    """
    if cancelled:
        if any(item.error == CANCELLED_ERROR for item in cancelled):
            return None, CANCELLED_ERROR, "cancelled"
        if any(item.error == DECIDED_ERROR for item in cancelled):
            return (
                None,
                f"{DECIDED_STOP_PREFIX} {len(cancelled)} rollouts stopped and wait for a resume",
                "decided_stop",
            )
        return (
            None,
            f"{FAILURE_STOP_PREFIX} the stop ended {len(cancelled)} rollouts, which wait for a resume",
            "failure_stop",
        )
    if unstarted_at_stop:
        # An older marker was true and kept no count.
        count = missing_count if unstarted_at_stop is True else unstarted_at_stop
        if unstarted_stop_reason == "decided_stop":
            return None, f"{DECIDED_STOP_PREFIX} {count} unstarted rollouts wait for a resume", "decided_stop"
        return None, f"{FAILURE_STOP_PREFIX} {count} unstarted rollouts wait for a resume", "failure_stop"
    first = rollout_of(seed or items[0])
    if request.task_names:
        names = list(dict.fromkeys(request.task_names[item_position(item.id)[1]] for item in items))
    else:
        # An evaluation without accepted task names gets them from the retained rollout payloads.
        names = list(dict.fromkeys(rollout_of(item).task_name for item in items))
    scores = [rollout_result(item).score if item.state == "finished" else RolloutScore(None) for item in items]
    return PolicyEvaluation(rollout_harness(first), first.model, RolloutScores.by_task(names, scores)), None, None


__all__ = [
    "FAILURE_CHECK_ROLLOUTS",
    "EvaluationResults",
]

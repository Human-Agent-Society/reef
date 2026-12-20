"""How Reef ends the artifact evaluations of a scenario as their rollouts end.

The evaluation service's workers run each ``evaluation_rollout`` item of the ``evaluations`` work queue. The
functions here read the state of one rollout from its item (``rollout_result``, ``rollout_ended``) and the progress
of one evaluation from its rollouts (``evaluation_progress``), and make the items of a rollout (``rollout_work``)
and of a task template (``template_work``). ``EvaluationResults`` reads the queue's changes in a thread. It adds the
next rollouts of an evaluation under ``max_concurrent_rollouts``, stops an evaluation whose rollouts fail too often
(``max_failed_fraction``), and, when every rollout is final, stores the evaluation's ``PolicyEvaluation`` and gives
it to the scenario's activation rule. ``reef.control.operations.artifact_evaluations`` starts evaluations and holds
one ``EvaluationResults``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import cast

from reef.control.dispatcher import Dispatcher
from reef.control.recipe.interface import Activate, ArtifactEvaluated
from reef.control.scenario.scenario import Scenario
from reef.core.errors import CommitPendingError, InternalError, ReefError, ScenarioNotFoundError
from reef.core.evaluation import (
    OTHER_FAILURE_CAUSE,
    ROLLOUT_FAILURE_CAUSES,
    TRIAL_EXCEPTION_CAUSES,
    ArtifactEvaluationRequest,
    PolicyEvaluation,
    RolloutScore,
    RolloutScores,
    harness_item,
    mean_benchmark_score,
    mean_score,
)
from reef.core.messages import MessageError
from reef.core.work.evaluation import (
    CAPACITY_WAIT_ERROR,
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATION_ROLLOUT_KIND,
    EVALUATION_ROLLOUT_KIND_CONTRACT,
    EVALUATIONS_QUEUE,
    FAILURE_CAUSE_METADATA,
    RETRY_STOP_METADATA,
    RETRY_STOP_REASON_METADATA,
    RETRY_WAIT_METADATA,
    TASK_TEMPLATE_KIND,
    TASK_TEMPLATE_KIND_CONTRACT,
    EvaluationRollout,
    RolloutResult,
    item_position,
    preparation_id,
    rollout_item_id,
    rollout_of,
    template_item_id,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND_CONTRACT, SERVING_QUEUE
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.harnesses import rollout_harness
from reef.evaluation.service.worker import SERVE_POLL_S, SERVE_WAIT_S
from reef.storage.coordination.work_queue import JsonValue, NewWork, WorkItem
from reef.storage.scenario.evaluations import EvaluationStore, KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)

#: The error of an evaluation whose rollouts are no longer in the queue, so they never end.
STOPPED_ERROR = "the service that held this evaluation stopped before it ended"
#: The error of an evaluation that a client cancelled.
CANCELLED_ERROR = "cancelled by request"
#: The error of each rollout that was not final when its evaluation stopped for failed rollouts.
FAILURES_ERROR = "stopped: too many rollouts failed"
#: The error of each rollout that was not final when its activation outcome was already decided.
DECIDED_ERROR = "stopped: activation outcome decided"
#: The error of an evaluation, and of each of its rollouts that was not final, when the queue lost a rollout that the
#: evaluation added: a settle must not add it again and run it a second time.
ROLLOUTS_LOST_ERROR = "Reef no longer keeps its rollouts"
#: The start of the error of an evaluation that the failure check stopped.
FAILURE_STOP_PREFIX = "too many rollouts failed:"
#: The start of the error of an evaluation stopped because its activation outcome was mathematically decided.
DECIDED_STOP_PREFIX = "activation outcome decided:"
#: The rollouts that must end before Reef checks ``max_failed_fraction``; a smaller evaluation checks at its end.
FAILURE_CHECK_ROLLOUTS = 10
#: The ``trial_exception`` of a rollout whose agent ran out of the task's time (``RolloutResult``).
AGENT_TIMEOUT_EXCEPTION = "AgentTimeoutError"
#: The last seconds whose ended rollouts give the rate of an evaluation's time left.
ETA_WINDOW_SECONDS = 1200.0
#: How many of a scenario's newest evaluations ``fail_stopped`` reads.
MAX_STOPPED_EVALUATIONS = 1000
#: The seconds between two reads of the queue's changes when nothing changed.
RESULT_POLL_SECONDS = 0.2
#: The seconds after which a settle at the end of a rollout's capacity wait runs again when it failed.
DUE_SETTLE_RETRY_SECONDS = 5.0
#: How many tasks of an evaluation on e2b have template items before the evaluation adds their rollouts: from the task
#: of the next rollout to add. The templates of these tasks build while the evaluation's rollouts run.
TEMPLATE_TASKS_AHEAD = 32
#: How often Reef tries to activate an artifact that passed its evaluation while training results wait to commit,
#: and the seconds it waits after the first attempt, growing with each.
ACTIVATION_ATTEMPTS = 5
ACTIVATION_RETRY_SECONDS = 1.0


def rollout_result(item: WorkItem) -> RolloutResult:
    """The result of ``item``, a finished rollout. Raise ``MessageError`` for an item without a valid result."""
    result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item)
    if result is None:
        raise MessageError(f"rollout {item.id} has no result")
    return result


def rollout_failed(item: WorkItem) -> bool:
    """Whether ``item``, a final rollout, failed: its work item failed, or it finished with no score."""
    if item.state != "finished":
        return True
    return rollout_result(item).score.is_failed


def rollout_failure_cause(item: WorkItem) -> str | None:
    """Why ``item``, a final rollout, has no score: a name of ``ROLLOUT_FAILURE_CAUSES``, or None for a scored one.

    A rollout that finished with a failed score has the cause of the error that ended its trial
    (``TRIAL_EXCEPTION_CAUSES``). A rollout whose item failed has the cause that the change that failed its last
    attempt recorded (``FAILURE_CAUSE_METADATA``). Each other one has ``OTHER_FAILURE_CAUSE``: a result of an older
    Reef, a last attempt that failed with no record, such as one whose lease expired, a name outside the list, and a
    rollout that Control ended because the queue lost a rollout of its evaluation (``ROLLOUTS_LOST_ERROR``). That end
    does not change the attempt, so a record of an attempt that its worker failed and the queue let run again still
    names it. A caller does not ask for a rollout that a cancel or a stop ended (``rollout_cancelled``): its work did
    not fail.
    """
    if item.state == "finished":
        result = rollout_result(item)
        if not result.score.is_failed:
            return None
        return TRIAL_EXCEPTION_CAUSES.get(result.trial_exception or "", OTHER_FAILURE_CAUSE)
    record = item.metadata.get(FAILURE_CAUSE_METADATA)
    if (
        item.error == ROLLOUTS_LOST_ERROR
        or not isinstance(record, dict)
        or record.get("attempt") != item.attempt_count
    ):
        return OTHER_FAILURE_CAUSE
    cause = record.get("cause")
    return cause if cause in ROLLOUT_FAILURE_CAUSES else OTHER_FAILURE_CAUSE


def rollout_timed_out(item: WorkItem) -> bool:
    """Whether ``item``, a final rollout, finished with a score after its agent ran out of the task's time."""
    return item.state == "finished" and rollout_result(item).trial_exception == AGENT_TIMEOUT_EXCEPTION


def evaluation_stop_reason(stored: StoredEvaluation) -> str | None:
    """Why Reef stopped ``stored``: a name of ``EVALUATION_STOP_REASONS``, or None for an evaluation that has not
    failed or that failed for another reason.

    The stored reason decides. An evaluation that an older Reef failed has none, so its reason comes from its error
    text. This is the one place that reads a reason from a text.
    """
    if stored.state != "failed" or stored.stop_reason is not None:
        return stored.stop_reason
    error = stored.error or ""
    if error == CANCELLED_ERROR:
        return "cancelled"
    if error.startswith(FAILURE_STOP_PREFIX):
        return "failure_stop"
    if error.startswith(DECIDED_STOP_PREFIX):
        return "decided_stop"
    if error == STOPPED_ERROR:
        return "service_stopped"
    if error == ROLLOUTS_LOST_ERROR:
        return "rollouts_lost"
    return None


def rollout_cancelled(item: WorkItem) -> bool:
    """Whether a cancel or a stop of its evaluation ended ``item``, and not the rollout's own work. A rollout that the
    cancel or the stop found parked for want of capacity gets its error too (``clear_wait_marks``)."""
    return (
        rollout_ended(item)
        and item.state == "failed"
        and item.error in (CANCELLED_ERROR, FAILURES_ERROR, DECIDED_ERROR)
    )


def rollout_waits(item: WorkItem) -> bool:
    """Whether ``item`` is a final rollout that runs again once fewer than ``max_concurrent_rollouts`` rollouts of its
    evaluation are not final, and not before its ``available_at`` (``RETRY_WAIT_METADATA``): a retry or a resume chose
    it, or its worker parked it for want of capacity. Its evaluation runs, and the rollout counts as not ended."""
    return item.final and item.metadata.get(RETRY_WAIT_METADATA) is True


def rollout_parked(item: WorkItem) -> bool:
    """Whether ``item`` waits (``rollout_waits``) because its worker parked it for want of capacity
    (``EvaluationRolloutWorker.defer``): its error is ``CAPACITY_WAIT_ERROR`` and its deferral count is above 0. It
    waits also until its ``available_at``, and keeps its deferral count when it is queued again. A rollout that a
    retry or a resume chose after a cancel ended it parked has a deferral count of 0 again, so it is not parked."""
    return rollout_waits(item) and item.error == CAPACITY_WAIT_ERROR and item.deferred_attempt_count > 0


def settled_state(item: WorkItem) -> tuple[str, int, bool]:
    """The parts of the rollout item ``item`` that ``settle`` reads: its state, its attempt count and whether it waits
    for a retry (``rollout_waits``). A result or an error comes with a new state."""
    return item.state, item.attempt_count, rollout_waits(item)


def rollout_ended(item: WorkItem) -> bool:
    """Whether ``item`` is a final rollout that does not wait for a retry (``rollout_waits``)."""
    return item.final and not rollout_waits(item)


def evaluation_progress(stored: StoredEvaluation, items: Sequence[WorkItem], now: float) -> dict[str, JsonValue]:
    """The progress of ``stored`` from ``items``, its rollouts in the queue (RFC #1287): ``{total, ended, scored,
    failed, failed_by_cause, scored_share, cancelled, running, trial_end_known, timed_out, truncated, mean_score,
    eta_seconds, benchmarks}``.

    ``failed_by_cause`` counts the failed rollouts by their cause (``rollout_failure_cause``, RFC #1632): its counts
    add up to ``failed``. ``scored_share`` is ``scored / total``, the part of the evaluation that ``mean_score``
    covers, or None when ``total`` is 0.

    ``trial_end_known`` counts the scored rollouts whose result says how the trial ended: all but those that an older
    Reef stored (``RolloutResult.truncated_calls`` is None). ``timed_out`` and ``truncated`` count among those, so they
    say how much of ``mean_score`` a limit cut short: ``timed_out`` the ones whose agent ran out of the task's time
    (``AgentTimeoutError``), and ``truncated`` the ones with one or more agent replies that a token limit cut short
    (``RolloutResult.truncated_calls`` above 0). So ``timed_out <= trial_end_known <= scored``.

    ``ended`` counts the final rollouts that no cancel or stop ended. ``mean_score`` follows the request's weighting
    and includes only scores from those rollouts. ``eta_seconds`` divides the rollouts left by the rate in the last
    ``ETA_WINDOW_SECONDS``; it is None when none ended in that time, or when the evaluation ended.
    ``benchmarks`` has one entry for each benchmark of the request's collection, in its order: ``benchmark`` and
    the same counts and ``mean_score`` for the rollouts of the benchmark's tasks. A task in two benchmarks counts
    in both. It is empty without a collection.
    """
    request = stored.request

    def _counts(rollouts: Sequence[WorkItem], task_count: int) -> dict[str, JsonValue]:
        ended = [item for item in rollouts if rollout_ended(item) and not rollout_cancelled(item)]
        results = [rollout_result(item) for item in ended if item.state == "finished"]
        scores = [result.score for result in results]
        # The scored rollouts whose trial end is known: a result that an older Reef stored has no trial end.
        known = [result for result in results if not result.score.is_failed and result.truncated_calls is not None]
        numbers = [score.value for score in scores if score.value is not None]
        scored = len(numbers)
        full = sum(score >= 1 for score in numbers)
        part = sum(0 < score < 1 for score in numbers)
        cancelled = sum(rollout_cancelled(item) for item in rollouts)
        total = task_count * request.rollouts_per_task
        causes = [cause for cause in map(rollout_failure_cause, ended) if cause is not None]
        return {
            "score_levels": {
                "full": full,
                "part": part,
                "zero": scored - full - part,
                "failed": len(ended) - scored,
                "pending": total - len(ended) - cancelled,
            },
            "total": total,
            "ended": len(ended),
            "scored": scored,
            "failed": len(ended) - scored,
            "failed_by_cause": {cause: causes.count(cause) for cause in sorted(set(causes))},
            "scored_share": scored / total if total else None,
            "cancelled": cancelled,
            "running": sum(item.state in ("assigned", "running") for item in rollouts),
            "trial_end_known": len(known),
            "timed_out": sum(result.trial_exception == AGENT_TIMEOUT_EXCEPTION for result in known),
            "truncated": sum(result.truncated_calls is not None and result.truncated_calls > 0 for result in known),
            "mean_score": mean_score(scores),
        }

    window = min(ETA_WINDOW_SECONDS, now - stored.created_at)
    recent = sum(
        rollout_ended(item)
        and not rollout_cancelled(item)
        and item.ended_at is not None
        and item.ended_at >= now - window
        for item in items
    )
    counts = _counts(items, len(request.task_names))
    eta = None
    if stored.state in ("queued", "running") and recent and window > 0:
        eta = (cast(int, counts["total"]) - cast(int, counts["ended"])) * window / recent
    benchmarks: list[JsonValue] = []
    if request.collection is not None:
        # The ID gives the rollout's task: the items can come without their payload (``EvaluationResults.rollouts``).
        by_task: dict[str, list[WorkItem]] = {}
        for item in items:
            by_task.setdefault(request.task_names[item_position(item.id)[1]], []).append(item)
        benchmark_means: list[float | None] = []
        for benchmark, task_names in request.collection.benchmarks:
            rollouts = [item for name in task_names for item in by_task.get(name, ())]
            benchmark_counts = _counts(rollouts, len(task_names))
            benchmarks.append({"benchmark": benchmark, **benchmark_counts})
            benchmark_means.append(cast(float | None, benchmark_counts["mean_score"]))
        if request.collection.average == "benchmark":
            counts["mean_score"] = mean_benchmark_score(benchmark_means)
    return {**counts, "eta_seconds": eta, "benchmarks": benchmarks}


def planned_rollout(
    seed: EvaluationRollout, request: ArtifactEvaluationRequest, task_index: int, repeat: int
) -> EvaluationRollout:
    """The rollout at ``task_index`` and ``repeat`` with the accepted task and the seed's shared inputs."""
    return replace(
        seed,
        task_index=task_index,
        task_name=request.task_names[task_index],
        repeat=repeat,
        task_digest=request.task_digest(task_index),
    )


def rollout_work(rollout: EvaluationRollout) -> NewWork:
    """The work item of ``rollout`` in the evaluations queue."""
    return EVALUATION_ROLLOUT_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE, rollout.item_id(), rollout.scenario, EVALUATION_ROLLOUT_KIND, rollout
    )


def template_work(rollout: EvaluationRollout) -> NewWork:
    """The template item of the task of ``rollout`` in the evaluations queue. Its payload is the task's first
    rollout, so the item of a task is the same whichever rollout of the task makes it."""
    return TASK_TEMPLATE_KIND_CONTRACT.new_work(
        EVALUATIONS_QUEUE,
        template_item_id(rollout.evaluation_id, rollout.task_index),
        rollout.scenario,
        TASK_TEMPLATE_KIND,
        replace(rollout, repeat=0),
    )


class EvaluationResults:
    """Ends the artifact evaluations of a service's scenarios as their rollouts end.

    Values: ``dispatcher`` holds the scenarios and the activation of an evaluated artifact; ``queue`` is its work
    queue, which carries the rollouts. ``thread`` runs ``read_results`` between ``open`` and ``close``.

    Purpose: ``ArtifactEvaluations`` holds one: it lists an evaluation's rollouts (``rollouts``) and ends an
    evaluation whose rollouts ended before it was stored (``settle``). At ``open``, it fails the evaluations whose
    rollouts the queue lost (``fail_stopped``).
    """

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher
        self.queue = dispatcher.queue
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()
        #: The time from which each evaluation needs a settle that no change of its rollouts starts: the end of the
        #: capacity wait of a parked rollout (``settle``). By scenario and evaluation ID; ``read_results`` runs them.
        self.due_settles: dict[tuple[str, str], float] = {}
        #: The activations that found a training result waiting for its commit (``activate``): the request, the
        #: tries made, the time of the next try, the request order, and the artifact's commit number (or ``None``).
        #: By scenario, component and evaluated artifact ID; ``read_results`` runs them. ``due_settles_lock`` guards
        #: both dicts.
        self.due_activations: dict[
            tuple[str, str, str], tuple[ArtifactEvaluationRequest, int, float, int, int | None]
        ] = {}
        #: Evaluation IDs and finish times with durable pending-activation markers, keyed like ``due_activations``
        #: so ``activate`` keeps its existing signature. ``due_settles_lock`` guards this dict.
        self.pending_activation_evaluations: dict[tuple[str, str, str], list[tuple[str, float | None]]] = {}
        #: The count of activation requests made, and the order of the last activation of each scenario and component
        #: (used as the fallback check when an activation has no commit number).
        #: ``due_settles_lock`` guards these values.
        self.activation_count = 0
        self.activated_orders: dict[tuple[str, str], int] = {}
        #: Commit numbers for activations keyed like ``pending_activation_evaluations`` so ``activate`` keeps its
        #: existing signature. ``due_settles_lock`` guards this dict.
        self.activation_commit_numbers: dict[tuple[str, str, str], int] = {}
        self.due_settles_lock = threading.Lock()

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
                activations = {
                    activation_key: retry for activation_key, retry in self.due_activations.items() if retry[2] <= now
                }
                for activation_key in activations:
                    self.due_activations.pop(activation_key)
            for scenario, evaluation_id in due:
                if not self.settle_changed(scenario, evaluation_id):
                    self.settle_after(scenario, evaluation_id, now + DUE_SETTLE_RETRY_SECONDS)
            for activation_key, retry in activations.items():
                # A failed activation of a waiting request ends no evaluation: the reader goes on with the
                # other evaluations, and logs the failure as ``settle_changed`` logs a failed settle.
                try:
                    self.activate_due(activation_key, retry)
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
            stored = current.store.evaluations.read(evaluation_id)
            if stored is None or stored.state in ("finished", "failed"):
                return
            if self.waiting_for_server(scenario, current.store.evaluations, evaluation_id):
                return
            started = self.settle_rollout_prefix(scenario, stored)
            if started is not None:
                if stored.state == "queued" and started:
                    current.store.evaluations.begin(evaluation_id)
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
                self.queue.cancel_items(
                    EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], ROLLOUTS_LOST_ERROR
                )
                self.clear_wait_marks(scenario, evaluation_id, ROLLOUTS_LOST_ERROR)
                lost = current.store.evaluations.fail(
                    evaluation_id, error=ROLLOUTS_LOST_ERROR, finished_at=time.time(), stop_reason="rollouts_lost"
                )
                self.keep_progress(scenario, current.store.evaluations, lost)
                return
            cancelled = [item for item in items if rollout_cancelled(item)]
            unstarted_at_stop = next(
                (
                    cast(int, item.metadata[RETRY_STOP_METADATA])
                    for item in items
                    if item.metadata.get(RETRY_STOP_METADATA)
                ),
                0,
            )
            unstarted_stop_reason = next(
                (
                    cast(str, item.metadata[RETRY_STOP_REASON_METADATA])
                    for item in items
                    if item.metadata.get(RETRY_STOP_REASON_METADATA)
                ),
                "failure_stop",
            )
            waits_for_resume = bool(cancelled or unstarted_at_stop)
            ended = [item for item in items if rollout_ended(item) and not rollout_cancelled(item)]
            failed = sum(rollout_failed(item) for item in ended)
            total = len(request.task_names) * request.rollouts_per_task
            limit = request.max_failed_fraction
            if limit is not None and len(ended) >= min(FAILURE_CHECK_ROLLOUTS, total) and failed > limit * len(ended):
                error = (
                    f"{FAILURE_STOP_PREFIX} {failed} of {len(ended)} ended ({failed / len(ended):.0%}), "
                    f"over the limit of {limit:.0%}"
                )
                logger.warning("evaluation %s of %s stopped: %s", evaluation_id, scenario, error)
                # The rollouts end first, so that a reader that sees the failed evaluation counts them. Under this
                # lock, no settle adds a rollout to the evaluation meanwhile.
                self.queue.cancel_items(
                    EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], FAILURES_ERROR
                )
                self.clear_wait_marks(scenario, evaluation_id, FAILURES_ERROR)
                stopped = current.store.evaluations.fail(
                    evaluation_id, error=error, finished_at=time.time(), stop_reason="failure_stop"
                )
                self.keep_progress(scenario, current.store.evaluations, stopped)
                return
            decided_stop_bypassed = any(
                item.metadata.get(DECIDED_STOP_BYPASS_METADATA) for item in (*items, *templates.values())
            )
            if not decided_stop_bypassed and request.stop_when_decided and 0 < len(ended) < total:
                rule = current.activation_rule
                if type(rule) is EvaluatedActivation:
                    ended_scores = [
                        None if rollout_failed(item) else rollout_result(item).score.value for item in ended
                    ]
                    if rule.decided_outcome(total, ended_scores, score_bounds=None) == "fail":
                        error = (
                            f"{DECIDED_STOP_PREFIX} cannot reach activation threshold "
                            f"after {len(ended)} of {total} rollouts"
                        )
                        logger.info("evaluation %s of %s stopped early: %s", evaluation_id, scenario, error)
                        self.queue.cancel_items(
                            EVALUATIONS_QUEUE, [item.id for item in (*items, *templates.values())], DECIDED_ERROR
                        )
                        self.clear_wait_marks(scenario, evaluation_id, DECIDED_ERROR)
                        stopped = current.store.evaluations.fail(
                            evaluation_id, error=error, finished_at=time.time(), stop_reason="decided_stop"
                        )
                        self.keep_progress(scenario, current.store.evaluations, stopped)
                        return
            # Each rollout has a fixed ID, so two settles at once add it once. The rollouts to add are those that the
            # queue does not hold, in task and repeat order.
            held = {item_position(item.id)[1:] for item in items}
            missing = [position for position in range(total) if divmod(position, per_task) not in held]
            waiting = 0 if unstarted_at_stop else len(missing)
            retry_waiting = [item for item in items if rollout_waits(item)]
            if waiting > 0 or retry_waiting:
                if not items and not templates:
                    # The first task has no queue row yet. Recover it from the accepted plan, including
                    # its pinned task digest and the exact harness that the client selected.
                    work = self.queue.read(SERVING_QUEUE, preparation_id(evaluation_id))
                    if work is None:
                        raise MessageError("missing the initial work of the evaluation")
                    plan = SERVE_ARTIFACT_KIND_CONTRACT.payload_of(work).rollout_seed
                    if plan is None:
                        raise MessageError("missing the evaluation rollout seed")
                    first = EvaluationRollout.from_json(plan)
                else:
                    first = rollout_of(seed or (items[0] if items else next(iter(templates.values()))))
                # A rollout that requires prepared templates also waits for its task's template item, which a retry
                # or a resume queued again. A task whose item the queue no longer holds lets its rollouts go: the
                # worker then fails them, with that reason.
                building: set[int] = (
                    {index for index, template in templates.items() if not template.final}
                    if first.requires_prepared_templates
                    else set()
                )
                now = time.time()
                ready = [
                    item
                    for item in retry_waiting
                    if item_position(item.id)[1] not in building
                    and (not rollout_parked(item) or item.available_at <= now)
                ]
                capacity_waits = [
                    item.available_at for item in retry_waiting if rollout_parked(item) and item.available_at > now
                ]
                if capacity_waits:
                    self.settle_after(scenario, evaluation_id, min(capacity_waits))
                # A retry or a resume can remove the limit while rollouts wait: then each one goes to the queue.
                limit = request.max_concurrent_rollouts
                free = waiting + len(retry_waiting) if limit is None else limit - sum(not item.final for item in items)
                retried = ready[: max(free, 0)]
                for item in retried:
                    # One change takes the mark off and queues the rollout, so no reader sees it final and unmarked,
                    # and a worker that parks it again at once keeps its new mark. A parked rollout keeps its deferral
                    # count; a retry or a resume took that count off the rollouts that it chose.
                    self.queue.retry(
                        EVALUATIONS_QUEUE,
                        item.id,
                        keep_deferrals=rollout_parked(item),
                        metadata={RETRY_WAIT_METADATA: False},
                    )
                # A ready rollout that the limit holds back leaves no place, so the next settle queues it first. A
                # rollout whose template builds again keeps no place, so the ready tasks' rollouts can start.
                free -= len(retried)
                if request.sandbox == "e2b" and not waits_for_resume:
                    # A template that builds slowly holds one of these places only: the window moves on as the
                    # rollouts of the other tasks go to the queue.
                    tasks = list(dict.fromkeys(position // per_task for position in missing))
                    for index in tasks[:TEMPLATE_TASKS_AHEAD]:
                        template = templates.get(index)
                        if template is None:
                            task = planned_rollout(first, request, index, 0)
                            templates[index] = self.queue.append(template_work(task))
                        elif rollout_cancelled(template):
                            templates[index] = self.queue.retry(EVALUATIONS_QUEUE, template.id) or template
                # Only a resume starts the rollouts that a cancel or a stop held back.
                batch: list[NewWork] = []
                for position in [] if waits_for_resume else missing:
                    if len(batch) >= free:
                        break
                    index, repeat = divmod(position, per_task)
                    if request.sandbox == "e2b" and not (index in templates and templates[index].final):
                        continue
                    batch.append(rollout_work(planned_rollout(first, request, index, repeat)))
                if len(batch) == 1:
                    self.queue.append(batch[0])
                elif batch:
                    self.queue.append_many(batch)
            if (waiting > 0 and not cancelled) or retry_waiting or not all(item.final for item in items):
                started = any(item.state in ("assigned", "running") for item in (*items, *templates.values()))
                if stored.state == "queued" and started:
                    current.store.evaluations.begin(evaluation_id)
                return
            if cancelled:
                # The error says again what ended the evaluation: a cancel, a decided stop, or the failure check.
                if any(item.error == CANCELLED_ERROR for item in cancelled):
                    end_error: str | None = CANCELLED_ERROR
                    end_reason: str | None = "cancelled"
                elif any(item.error == DECIDED_ERROR for item in cancelled):
                    end_error = f"{DECIDED_STOP_PREFIX} {len(cancelled)} rollouts stopped and wait for a resume"
                    end_reason = "decided_stop"
                else:
                    end_error = (
                        f"{FAILURE_STOP_PREFIX} the stop ended {len(cancelled)} rollouts, which wait for a resume"
                    )
                    end_reason = "failure_stop"
                result = None
            elif unstarted_at_stop:
                # An older marker was true and kept no count.
                count = len(missing) if unstarted_at_stop is True else unstarted_at_stop
                if unstarted_stop_reason == "decided_stop":
                    end_error = f"{DECIDED_STOP_PREFIX} {count} unstarted rollouts wait for a resume"
                    end_reason = "decided_stop"
                else:
                    end_error = f"{FAILURE_STOP_PREFIX} {count} unstarted rollouts wait for a resume"
                    end_reason = "failure_stop"
                result = None
            else:
                first = rollout_of(seed or items[0])
                if request.task_names:
                    names = list(dict.fromkeys(request.task_names[item_position(item.id)[1]] for item in items))
                else:
                    # An evaluation without accepted task names gets them from the retained rollout payloads.
                    names = list(dict.fromkeys(rollout_of(item).task_name for item in items))
                scores = [
                    rollout_result(item).score if item.state == "finished" else RolloutScore(None) for item in items
                ]
                end_error = None
                end_reason = None
                result = PolicyEvaluation(rollout_harness(first), first.model, RolloutScores.by_task(names, scores))
            # The end is stored under the lock that the rollouts were read under: a retry that came between the two
            # would queue rollouts again, and the evaluation would end with the scores from before the retry.
            activates = self.end(
                current, evaluation_id, request, result=result, error=end_error, stop_reason=end_reason
            )
        if activates:
            self.activate(scenario, request)

    def end(
        self,
        current: Scenario,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        *,
        result: PolicyEvaluation | None,
        error: str | None,
        stop_reason: str | None = None,
    ) -> bool:
        """Store the end of an evaluation of ``current``: its ``result``, or its ``error`` when ``result`` is None,
        with ``stop_reason`` when Reef stopped it (``EVALUATION_STOP_REASONS``).
        Return whether the caller must activate the artifact (``activate``): a finished evaluation activates it
        when the scenario's activation rule says so (``activates_evaluated``).

        The caller holds the lock of ``current`` since it read the rollouts that gave ``result`` or ``error``, so
        the end belongs to those rollouts. It activates after it released the lock: an activation can wait for a
        commit, which needs the lock."""
        activates = False
        commit_number: int | None = None
        try:
            evaluations = current.store.evaluations
            current_state = evaluations.read(evaluation_id)
            if current_state is not None and current_state.state == "queued":
                evaluations.begin(evaluation_id)
            if result is not None:
                # A score with a harness from an item says nothing of the harness that the deployment serves.
                # A candidate's publishing commit keeps it out of automatic activation, even after a restart
                # or a change to the scenario's activation rule. Explicit evaluations still keep their scores.
                if harness_item(request.harness) is None and not current.isolated_artifact(request.artifact_id):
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
                        commit_number = current.artifact_commit_number(request.artifact_id, request.component)
                        active_commit = current.active_commit_number(request.component)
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
                    self.remember_activation_commit(current.name, request, commit_number)
                if activates and finished.finished_at is not None:
                    self.remember_pending_activation(current.name, request, evaluation_id, finished.finished_at)
                try:
                    self.keep_progress(current.name, evaluations, finished)
                except (ReefError, ValueError) as exc:
                    logger.warning("could not keep progress of evaluation %s: %s", evaluation_id, exc)
            else:
                failed = evaluations.fail(
                    evaluation_id,
                    error=error or "the evaluation failed",
                    finished_at=time.time(),
                    stop_reason=stop_reason,
                )
                self.keep_progress(current.name, evaluations, failed)
        except InternalError:
            raise
        except (ReefError, ValueError) as exc:
            # The evaluation ended already: nothing is left to record it in.
            logger.warning("could not store the end of evaluation %s: %s", evaluation_id, exc)
            return False
        return activates

    def remember_activation_commit(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        commit_number: int | None,
    ) -> None:
        """Record the artifact's creation commit number for ``activate`` without changing its signature."""
        activation_key = (scenario, request.component, request.artifact_id)
        with self.due_settles_lock:
            if commit_number is None:
                self.activation_commit_numbers.pop(activation_key, None)
            else:
                self.activation_commit_numbers[activation_key] = commit_number

    def current_active_commit(self, scenario: str, component: str | None) -> int | None:
        """Return the active artifact's creation commit number for ``component``, or ``None`` if unavailable."""
        try:
            with self.dispatcher.locked_scenario(scenario) as current:
                return current.active_commit_number(component)
        except (ReefError, ScenarioNotFoundError, ValueError) as exc:
            logger.warning("could not read active commit for %s/%s: %s", scenario, component, exc)
            return None

    def remember_pending_activation(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        evaluation_id: str,
        finished_at: float | None,
    ) -> None:
        """Track a durable pending-activation marker so ``activate`` can clear it without extra arguments."""
        activation_key = (scenario, request.component, request.artifact_id)
        entry = (evaluation_id, finished_at)
        with self.due_settles_lock:
            entries = self.pending_activation_evaluations.setdefault(activation_key, [])
            if entry not in entries:
                entries.append(entry)

    def clear_pending_activation(
        self, scenario: str, evaluation_id: str | None, finished_at: float | None = None
    ) -> None:
        """Clear a durable pending activation marker outside ``due_settles_lock``."""
        if evaluation_id is None:
            return
        try:
            with self.dispatcher.locked_scenario(scenario) as current:
                current.store.evaluations.clear_activation_pending(evaluation_id, finished_at)
        except InternalError:
            raise
        except (ReefError, ScenarioNotFoundError, ValueError) as exc:
            logger.warning(
                "could not clear pending activation of evaluation %s in %s: %s", evaluation_id, scenario, exc
            )

    def activate_due(
        self,
        activation_key: tuple[str, str, str],
        retry: tuple[ArtifactEvaluationRequest, int, float, int, int | None],
    ) -> None:
        """Run a queued activation retry after checking that its durable evaluation marker is still pending."""
        scenario = activation_key[0]
        component_key = (scenario, retry[0].component)
        commit_number = retry[4]
        with self.due_settles_lock:
            tracked = list(self.pending_activation_evaluations.get(activation_key, ()))
        if not tracked:
            with self.due_settles_lock:
                # A retry detached from its durable marker must not override a later activation or operator restore.
                if retry[3] < self.activated_orders.get(component_key, 0):
                    return
            if commit_number is not None:
                self.remember_activation_commit(scenario, retry[0], commit_number)
            self.activate(scenario, retry[0], tries=retry[1], order=retry[3])
            return
        if commit_number is not None:
            self.remember_activation_commit(scenario, retry[0], commit_number)
        validated = False
        try:
            with self.dispatcher.locked_scenario(scenario) as current:
                pending = {
                    (stored.evaluation_id, stored.finished_at)
                    for stored in current.store.evaluations.pending_activations()
                }
                still_tracked = [entry for entry in tracked if entry in pending]
                with self.due_settles_lock:
                    current_entries = self.pending_activation_evaluations.get(activation_key, [])
                    kept = [entry for entry in current_entries if entry in pending]
                    if kept:
                        self.pending_activation_evaluations[activation_key] = kept
                    else:
                        self.pending_activation_evaluations.pop(activation_key, None)
                if not still_tracked:
                    return
                validated = True
                self.activate(scenario, retry[0], tries=retry[1], order=retry[3])
        except ScenarioNotFoundError:
            with self.due_settles_lock:
                self.pending_activation_evaluations.pop(activation_key, None)
        except InternalError:
            raise
        except Exception:
            if not validated:
                # Requeue on a temporary marker-read failure so activation resumes without a Control restart.
                logger.exception("could not validate pending activation %s of %s", retry[0].artifact_id, scenario)
                component_key = (scenario, retry[0].component)
                with self.due_settles_lock:
                    # A known-commit retry may legitimately have an older completion order than an older commit that
                    # activated later; requeue it so the next attempt checks the live active commit.
                    not_superseded = commit_number is not None or retry[3] >= self.activated_orders.get(
                        component_key, 0
                    )
                    if activation_key not in self.due_activations and not_superseded:
                        self.due_activations[activation_key] = (
                            retry[0],
                            retry[1],
                            time.time() + ACTIVATION_RETRY_SECONDS,
                            retry[3],
                            commit_number,
                        )
                return
            raise

    def activate(
        self,
        scenario: str,
        request: ArtifactEvaluationRequest,
        *,
        tries: int = 0,
        order: int = 0,
    ) -> None:
        """Activate the evaluated artifact. While a training result waits for its commit, the activation is refused:
        ``read_results`` then tries again after ``ACTIVATION_RETRY_SECONDS`` times the tries made, up to
        ``ACTIVATION_ATTEMPTS`` tries in all. The caller does not wait for those tries, so the thread that ends
        evaluations goes on with the other evaluations meanwhile. ``tries`` is the number of tries made before,
        and ``order`` the completion order fallback when no commit number was recorded via
        ``remember_activation_commit``. A request superseded by a newer commit (or a later fallback request) of
        the same component does not activate.

        Durable pending-activation markers tracked in ``pending_activation_evaluations`` are cleared on success,
        supersession, or permanent failure. They stay stored when ``ACTIVATION_ATTEMPTS`` is exhausted so
        reconciliation retries them."""
        component_key = (scenario, request.component)
        activation_key = (scenario, request.component, request.artifact_id)
        superseded_entries: list[tuple[str, float | None]] = []
        superseded_now = False
        with self.due_settles_lock:
            commit_number = self.activation_commit_numbers.get(activation_key)
            if not order:
                self.activation_count += 1
                order = self.activation_count
            if commit_number is None and order < self.activated_orders.get(component_key, 0):
                self.due_activations.pop(activation_key, None)
                superseded_entries = self.pending_activation_evaluations.pop(activation_key, [])
                superseded_now = True
        if superseded_now:
            for ev_id, fin_at in superseded_entries:
                self.clear_pending_activation(scenario, ev_id, fin_at)
            return
        cleared_entries: list[tuple[str, float | None]] = []
        cleaned_under_lock = False
        try:
            if commit_number is None:
                self.dispatcher.serving.activate(scenario, request.artifact_id, request.component)
            else:
                # Hold the scenario lock across check, activate, and supersession cleanup so a concurrent restore
                # cannot let delayed cleanup drop a newly eligible intermediate commit.
                with self.dispatcher.locked_scenario(scenario) as current:
                    active_commit = current.active_commit_number(request.component)
                    if active_commit is not None and commit_number < active_commit:
                        with self.due_settles_lock:
                            self.due_activations.pop(activation_key, None)
                            self.activation_commit_numbers.pop(activation_key, None)
                            superseded_entries = self.pending_activation_evaluations.pop(activation_key, [])
                        superseded_now = True
                    else:
                        self.dispatcher.serving.activate(scenario, request.artifact_id, request.component)
                        with self.due_settles_lock:
                            self.activated_orders[component_key] = max(
                                order, self.activated_orders.get(component_key, 0)
                            )
                            superseded = [
                                key
                                for key, waiting in self.due_activations.items()
                                if key[0] == scenario
                                and key[1] == request.component
                                and (
                                    (waiting[4] is not None and waiting[4] <= commit_number)
                                    or (waiting[4] is None and waiting[3] <= order)
                                )
                            ]
                            for key in superseded:
                                self.due_activations.pop(key)
                                self.activation_commit_numbers.pop(key, None)
                                cleared_entries.extend(self.pending_activation_evaluations.pop(key, []))
                            self.activation_commit_numbers.pop(activation_key, None)
                            cleared_entries.extend(self.pending_activation_evaluations.pop(activation_key, []))
                        cleaned_under_lock = True
                        max_finished_at = max(
                            (fin_at for _, fin_at in cleared_entries if fin_at is not None), default=None
                        )
                        if max_finished_at is not None:
                            self.clear_older_pending_activations(
                                scenario, request.component, max_finished_at, commit_number=commit_number
                            )
        except CommitPendingError:
            tries += 1
            if tries < ACTIVATION_ATTEMPTS:
                due_at = time.time() + ACTIVATION_RETRY_SECONDS * tries
                active_commit = (
                    self.current_active_commit(scenario, request.component) if commit_number is not None else None
                )
                with self.due_settles_lock:
                    not_superseded = (
                        (active_commit is None or commit_number >= active_commit)
                        if commit_number is not None
                        else order >= self.activated_orders.get(component_key, 0)
                    )
                    if not_superseded:
                        self.due_activations[activation_key] = (
                            request,
                            tries,
                            due_at,
                            order,
                            commit_number,
                        )
            else:
                with self.due_settles_lock:
                    self.pending_activation_evaluations.pop(activation_key, None)
                    self.activation_commit_numbers.pop(activation_key, None)
                logger.warning(
                    "artifact %s of %s passed its evaluation but stayed inactive: training kept committing",
                    request.artifact_id,
                    scenario,
                )
        except InternalError:
            raise
        except (ReefError, ValueError) as exc:
            logger.warning("could not activate artifact %s of %s: %s", request.artifact_id, scenario, exc)
            with self.due_settles_lock:
                failed_entries = self.pending_activation_evaluations.pop(activation_key, [])
                self.activation_commit_numbers.pop(activation_key, None)
            for ev_id, fin_at in failed_entries:
                self.clear_pending_activation(scenario, ev_id, fin_at)
        else:
            if superseded_now:
                for ev_id, fin_at in superseded_entries:
                    self.clear_pending_activation(scenario, ev_id, fin_at)
                return
            if not cleaned_under_lock:
                with self.due_settles_lock:
                    # Always advance the fallback order so an older unknown-commit retry cannot replace this activation.
                    self.activated_orders[component_key] = max(order, self.activated_orders.get(component_key, 0))
                    # This activation is the later one for every waiting request of the component that it
                    # supersedes, and it ends the waiting of its own artifact.
                    superseded = [
                        key
                        for key, waiting in self.due_activations.items()
                        if key[0] == scenario and key[1] == request.component and waiting[3] <= order
                    ]
                    for key in superseded:
                        self.due_activations.pop(key)
                        self.activation_commit_numbers.pop(key, None)
                        cleared_entries.extend(self.pending_activation_evaluations.pop(key, []))
                    self.activation_commit_numbers.pop(activation_key, None)
                    cleared_entries.extend(self.pending_activation_evaluations.pop(activation_key, []))
                max_finished_at = max((fin_at for _, fin_at in cleared_entries if fin_at is not None), default=None)
                if max_finished_at is not None:
                    # Clear older markers before the winning marker (ascending finished_at) so a partial failure
                    # never leaves an older superseded artifact pending without the newer winner.
                    self.clear_older_pending_activations(
                        scenario, request.component, max_finished_at, commit_number=commit_number
                    )
            else:
                max_finished_at = max((fin_at for _, fin_at in cleared_entries if fin_at is not None), default=None)
            for ev_id, fin_at in dict.fromkeys(cleared_entries):
                if fin_at is None or max_finished_at is None or fin_at > max_finished_at:
                    self.clear_pending_activation(scenario, ev_id, fin_at)

    def clear_older_pending_activations(
        self,
        scenario: str,
        component: str,
        finished_at: float,
        *,
        commit_number: int | None = None,
    ) -> None:
        """Clear durable pending activations of ``component`` superseded by an activation."""
        try:
            with self.dispatcher.locked_scenario(scenario) as current:
                if commit_number is not None:
                    active_commit = current.active_commit_number(component)
                    if active_commit is not None and active_commit != commit_number:
                        return
                evaluations = current.store.evaluations
                for stored in evaluations.pending_activations():
                    if stored.request.component != component or stored.finished_at is None:
                        continue
                    stored_commit = (
                        current.artifact_commit_number(stored.request.artifact_id, component)
                        if commit_number is not None
                        else None
                    )
                    if commit_number is not None and stored_commit is not None:
                        superseded = stored_commit < commit_number or (
                            stored_commit == commit_number and stored.finished_at <= finished_at
                        )
                    else:
                        superseded = stored.finished_at <= finished_at
                    if superseded:
                        evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
        except InternalError:
            raise
        except (ReefError, ScenarioNotFoundError, ValueError) as exc:
            logger.warning("could not clear superseded pending activations of %s/%s: %s", scenario, component, exc)

    def reconcile_pending_activations(self) -> None:
        """Retry durable pending artifact activations across scenarios, newest commit first.

        Re-checks each pending marker and its ``finished_at`` under the scenario lock before invoking activation so
        a retried evaluation cannot be activated from a stale snapshot.
        """
        for row in self.dispatcher.list_scenarios():
            scenario = row["scenario"]
            to_activate: list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]] = []
            try:
                with self.dispatcher.locked_scenario(scenario) as current:
                    evaluations = current.store.evaluations
                    for stored in evaluations.pending_activations():
                        if current.isolated_artifact(stored.request.artifact_id) or (
                            harness_item(stored.request.harness) is not None
                        ):
                            evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
                            continue
                        commit_number = current.artifact_commit_number(
                            stored.request.artifact_id, stored.request.component
                        )
                        active_commit = current.active_commit_number(stored.request.component)
                        if commit_number is not None and active_commit is not None and commit_number < active_commit:
                            evaluations.clear_activation_pending(stored.evaluation_id, stored.finished_at)
                            continue
                        to_activate.append((commit_number, stored.finished_at, stored.evaluation_id, stored.request))
            except Exception:
                logger.exception("could not read pending activations of %s", scenario)
                continue
            by_component: dict[str, list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]]] = {}
            for entry in to_activate:
                by_component.setdefault(entry[3].component, []).append(entry)
            ordered: list[tuple[int | None, float | None, str, ArtifactEvaluationRequest]] = []
            for entries in by_component.values():
                if all(entry[0] is not None for entry in entries):
                    entries.sort(key=lambda entry: (entry[0] or 0, entry[1] or 0.0), reverse=True)
                else:
                    # Mixed known and unknown commit numbers cannot be compared: preserve oldest-finished-first order.
                    entries.sort(key=lambda entry: entry[1] or 0.0)
                ordered.extend(entries)
            for commit_number, finished_at, evaluation_id, request in ordered:
                try:
                    with self.dispatcher.locked_scenario(scenario) as current:
                        still_pending = any(
                            stored.evaluation_id == evaluation_id and stored.finished_at == finished_at
                            for stored in current.store.evaluations.pending_activations()
                        )
                        if not still_pending:
                            continue
                        self.remember_pending_activation(scenario, request, evaluation_id, finished_at)
                        self.remember_activation_commit(scenario, request, commit_number)
                        self.activate(scenario, request)
                except Exception:
                    logger.exception(
                        "could not reconcile pending activation of evaluation %s in %s", evaluation_id, scenario
                    )

    def fail_stopped(self) -> None:
        """Fail each queued or running evaluation whose rollouts are not in the queue, with ``STOPPED_ERROR``.

        Complete each pending keyed start first. An evaluation without initial work after this step lost its queue.
        Load each known scenario once.
        """
        for row in self.dispatcher.list_scenarios():
            scenario = row["scenario"]
            try:
                with self.dispatcher.locked_scenario(scenario) as current:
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
        self.reconcile_pending_activations()

    def start_work_expired(self, stored: StoredEvaluation) -> bool:
        """Return whether the queue could already have removed the initial work for this start."""
        return time.time() - stored.created_at >= self.dispatcher.work_retention_seconds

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


__all__ = [
    "ACTIVATION_ATTEMPTS",
    "CANCELLED_ERROR",
    "DECIDED_ERROR",
    "DECIDED_STOP_PREFIX",
    "FAILURES_ERROR",
    "FAILURE_CHECK_ROLLOUTS",
    "ROLLOUTS_LOST_ERROR",
    "STOPPED_ERROR",
    "TEMPLATE_TASKS_AHEAD",
    "EvaluationResults",
    "evaluation_progress",
    "evaluation_stop_reason",
    "rollout_cancelled",
    "rollout_ended",
    "rollout_failed",
    "rollout_parked",
    "rollout_result",
    "rollout_timed_out",
    "rollout_waits",
    "rollout_work",
    "settled_state",
    "template_work",
]

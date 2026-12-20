"""Evaluation stop, waiting rollout queueing, finalization, and startup recovery for ``EvaluationResults``."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence

from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_activations import EvaluationActivations
from reef.control.operations.evaluation_progress import (
    STOPPED_ERROR,
    evaluation_stop_reason,
    planned_rollout,
    rollout_cancelled,
    rollout_parked,
    rollout_work,
    template_work,
)
from reef.control.recipe.interface import Activate, ArtifactEvaluated
from reef.control.scenario.scenario import Scenario
from reef.core.errors import InternalError
from reef.core.evaluation import ArtifactEvaluationRequest, PolicyEvaluation, harness_item
from reef.core.work.evaluation import (
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    EvaluationRollout,
    item_position,
    preparation_id,
    rollout_of,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND_CONTRACT, SERVING_QUEUE
from reef.core.work.queue import NewWork, WorkItem
from reef.protocol.base import MessageError, ReefError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import EvaluationStore, KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)

#: How many of a scenario's newest evaluations ``fail_stopped`` reads.
MAX_STOPPED_EVALUATIONS = 1000
#: How many tasks of an evaluation on e2b have template items before the evaluation adds their rollouts: from the task
#: of the next rollout to add. The templates of these tasks build while the evaluation's rollouts run.
TEMPLATE_TASKS_AHEAD = 32


class EvaluationResultsFinisherHost(ABC):
    """Attributes and hooks that ``EvaluationResultsFinisher`` uses on its ``EvaluationResults`` host.

    Values: ``dispatcher`` holds the scenarios and activation. ``queue`` is the work queue carrying evaluation
    rollouts. ``activations`` records and executes pending artifact activations.

    Purpose: decouple ``EvaluationResultsFinisher`` from ``EvaluationResults`` without mixin inheritance.
    """

    dispatcher: Dispatcher
    queue: WorkQueue
    activations: EvaluationActivations

    @abstractmethod
    def clear_wait_marks(self, scenario: str, evaluation_id: str, error: str) -> None:
        """Clear retry-wait marks on rollouts of ``evaluation_id``."""

    @abstractmethod
    def keep_progress(self, scenario: str, store: EvaluationStore, ended: StoredEvaluation) -> None:
        """Record final progress for ``ended``."""

    @abstractmethod
    def preparation(self, evaluation_id: str) -> WorkItem | None:
        """Return the serving preparation work item for ``evaluation_id``, or None."""

    @abstractmethod
    def rollouts(
        self,
        evaluation_id: str,
        scenario: str,
        *,
        payload: bool = True,
        states: Collection[str] | None = None,
    ) -> tuple[WorkItem, ...]:
        """Return the rollout items of ``evaluation_id``."""

    @abstractmethod
    def settle_after(self, scenario: str, evaluation_id: str, due_at: float) -> None:
        """Schedule a settle pass for ``evaluation_id`` at or after ``due_at``."""

    @abstractmethod
    def templates(self, evaluation_id: str, scenario: str, *, payload: bool = True) -> dict[int, WorkItem]:
        """Return template items of ``evaluation_id`` by task index."""


class EvaluationResultsFinisher:
    """Stops evaluations, queues waiting rollouts, stores final results, and recovers stopped starts.

    Values: ``host`` is the ``EvaluationResultsFinisherHost`` supplying queue access, scenario locks, rollout
    queries, progress persistence, and activation tracking.

    Purpose: ``EvaluationResults.finisher``.
    """

    def __init__(self, host: EvaluationResultsFinisherHost) -> None:
        self.host = host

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
        self.host.queue.cancel_items(EVALUATIONS_QUEUE, [item.id for item in items], item_error)
        self.host.clear_wait_marks(scenario, evaluation_id, item_error)
        stopped = store.fail(evaluation_id, error=error, finished_at=time.time(), stop_reason=stop_reason)
        self.host.keep_progress(scenario, store, stopped)

    def queue_waiting_rollouts(
        self,
        scenario: str,
        stored: StoredEvaluation,
        seed: WorkItem | None,
        items: Sequence[WorkItem],
        templates: dict[int, WorkItem],
        missing: Sequence[int],
        retry_waiting: Sequence[WorkItem],
        *,
        new_rollout_count: int,
        waits_for_resume: bool,
    ) -> None:
        """Queue the rollouts of the evaluation ``stored`` of ``scenario`` that wait, while fewer than
        ``max_concurrent_rollouts`` of its rollouts are not final.

        ``seed`` is the first rollout or template item with its payload, or None when ``items`` and ``templates``
        hold their payloads. ``items`` are the rollout items, and ``templates`` the template items by task index.
        ``missing`` lists the positions of the rollouts that the queue does not hold, and ``new_rollout_count`` how
        many of them wait for their first run. ``retry_waiting`` are the rollouts that wait to run again
        (``rollout_waits``).

        First, the ready rollouts of ``retry_waiting`` go to the queue. A rollout is not ready while its task's
        template item builds and the rollouts require prepared templates, or while its capacity wait lasts; a
        settle at the end of that wait follows (``settle_after``). Then, unless ``waits_for_resume``, the
        evaluation on e2b adds or queues again the template items of the next ``TEMPLATE_TASKS_AHEAD`` tasks, and
        ``templates`` gets them. Last, unless ``waits_for_resume``, the missing rollouts go to the queue in order,
        on e2b only those of tasks whose template item is final.

        Raise ``MessageError`` when the evaluation has no item and the serving work holds no rollout seed.
        """
        evaluation_id = stored.evaluation_id
        request = stored.request
        per_task = request.rollouts_per_task
        if not items and not templates:
            # The first task has no queue row yet. Recover it from the accepted plan, including
            # its pinned task digest and the exact harness that the client selected.
            work = self.host.queue.read(SERVING_QUEUE, preparation_id(evaluation_id))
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
            if item_position(item.id)[1] not in building and (not rollout_parked(item) or item.available_at <= now)
        ]
        capacity_waits = [
            item.available_at for item in retry_waiting if rollout_parked(item) and item.available_at > now
        ]
        if capacity_waits:
            self.host.settle_after(scenario, evaluation_id, min(capacity_waits))
        # A retry or a resume can remove the limit while rollouts wait: then each one goes to the queue.
        limit = request.max_concurrent_rollouts
        free = (
            new_rollout_count + len(retry_waiting) if limit is None else limit - sum(not item.final for item in items)
        )
        retried = ready[: max(free, 0)]
        for item in retried:
            # One change takes the mark off and queues the rollout, so no reader sees it final and unmarked,
            # and a worker that parks it again at once keeps its new mark. A parked rollout keeps its deferral
            # count; a retry or a resume took that count off the rollouts that it chose.
            self.host.queue.retry(
                EVALUATIONS_QUEUE,
                item.id,
                keep_deferrals=rollout_parked(item),
                metadata={RETRY_WAIT_METADATA: False},
            )
        # A ready rollout that the limit holds back leaves no place, so the next settle queues it first. A
        # rollout whose template builds again keeps no place, so the ready tasks' rollouts can start.
        free -= len(retried)
        # Only a resume starts the rollouts that a cancel or a stop held back.
        if waits_for_resume:
            return
        if request.sandbox == "e2b":
            # A template that builds slowly holds one of these places only: the window moves on as the
            # rollouts of the other tasks go to the queue.
            tasks = list(dict.fromkeys(position // per_task for position in missing))
            for index in tasks[:TEMPLATE_TASKS_AHEAD]:
                template = templates.get(index)
                if template is None:
                    task = planned_rollout(first, request, index, 0)
                    templates[index] = self.host.queue.append(template_work(task))
                elif rollout_cancelled(template):
                    templates[index] = self.host.queue.retry(EVALUATIONS_QUEUE, template.id) or template
        batch: list[NewWork] = []
        for position in missing:
            if len(batch) >= free:
                break
            index, repeat = divmod(position, per_task)
            if request.sandbox == "e2b" and not (index in templates and templates[index].final):
                continue
            batch.append(rollout_work(planned_rollout(first, request, index, repeat)))
        if len(batch) == 1:
            self.host.queue.append(batch[0])
        elif batch:
            self.host.queue.append_many(batch)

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
                    self.host.activations.remember_activation_commit(current.name, request, commit_number)
                if activates and finished.finished_at is not None:
                    self.host.activations.remember_pending_activation(
                        current.name, request, evaluation_id, finished.finished_at
                    )
                try:
                    self.host.keep_progress(current.name, evaluations, finished)
                except (ReefError, ValueError) as exc:
                    logger.warning("could not keep progress of evaluation %s: %s", evaluation_id, exc)
            else:
                failed = evaluations.fail(
                    evaluation_id,
                    error=error or "the evaluation failed",
                    finished_at=time.time(),
                    stop_reason=stop_reason,
                )
                self.host.keep_progress(current.name, evaluations, failed)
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
        for row in self.host.dispatcher.list_scenarios():
            scenario = row["scenario"]
            try:
                with self.host.dispatcher.locked_scenario(scenario) as current:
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
                            and not self.host.rollouts(stored.evaluation_id, scenario, payload=False)
                            and not self.host.templates(stored.evaluation_id, scenario, payload=False)
                        ):
                            if self.host.preparation(stored.evaluation_id) is not None:
                                self.host.settle_after(scenario, stored.evaluation_id, time.time())
                                continue
                            evaluations.fail(
                                stored.evaluation_id,
                                error=STOPPED_ERROR,
                                finished_at=time.time(),
                                stop_reason="service_stopped",
                            )
            except Exception:
                logger.exception("could not fail the stopped evaluations of %s", scenario)
        self.host.activations.reconcile_pending_activations()

    def start_work_expired(self, stored: StoredEvaluation) -> bool:
        """Return whether the queue could already have removed the initial work for this start."""
        return time.time() - stored.created_at >= self.host.dispatcher.work_retention_seconds

    def publish_start(
        self, evaluations: KeyedEvaluationStore, stored: StoredEvaluation, first_work_json: str
    ) -> StoredEvaluation:
        """Publish the pending work under the scenario lock, or fail if the queue could have removed it."""
        work = NewWork(**json.loads(first_work_json))
        if self.host.queue.read(work.queue, work.id) is None:
            if self.start_work_expired(stored):
                stored = evaluations.fail(
                    stored.evaluation_id, error=STOPPED_ERROR, finished_at=time.time(), stop_reason="service_stopped"
                )
            else:
                self.host.queue.append(work)
        evaluations.complete_start(stored.evaluation_id)
        return stored


__all__ = [
    "MAX_STOPPED_EVALUATIONS",
    "TEMPLATE_TASKS_AHEAD",
    "EvaluationResultsFinisher",
    "EvaluationResultsFinisherHost",
]

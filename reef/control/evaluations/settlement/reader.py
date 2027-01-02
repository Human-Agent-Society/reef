"""The thread that follows the ``evaluations`` queue and settles each evaluation whose rollouts changed."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod

from sqlalchemy.exc import SQLAlchemyError

from reef.control.evaluations.activation.activations import EvaluationActivations
from reef.control.evaluations.settlement import polling
from reef.control.evaluations.settlement.polling import SettlementCursor, SettlementSchedule
from reef.core.work.evaluation import EVALUATIONS_QUEUE, PREPARATION_PREFIX
from reef.core.work.inference import SERVING_QUEUE
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)


class SettlementSteps(ABC):
    """The two steps of settlement that ``ResultReader`` runs on its thread."""

    @abstractmethod
    def settle_changed(self, scenario: str, evaluation_id: str) -> bool:
        """Settle one evaluation, and return whether that ended without a failure."""

    @abstractmethod
    def fail_stopped(self, scenarios: tuple[str, ...] | None = None) -> tuple[str, ...]:
        """Fail the evaluations of ``scenarios``, by default of all, whose rollouts the queue lost. Return the
        scenarios that need another scan."""


class ResultReader:
    """Own one polling thread and its stop event.

    The queue, timer schedule and activation retries outlive each thread. ``open`` gets the settlement
    that the thread runs.
    """

    def __init__(self, queue: WorkQueue, schedule: SettlementSchedule, activations: EvaluationActivations) -> None:
        self.queue = queue
        self.schedule = schedule
        self.activations = activations
        self.thread: threading.Thread | None = None
        self.stopped = threading.Event()

    def open(self, steps: SettlementSteps) -> None:
        """Start the thread that ends evaluations; a second call does nothing."""
        if self.thread is not None:
            return
        self.stopped.clear()
        self.thread = threading.Thread(
            target=self.read_results, args=(steps,), name="reef-evaluation-results", daemon=True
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

    def read_results(self, steps: SettlementSteps) -> None:
        """Fail the evaluations whose rollouts the queue lost (``fail_stopped``), then settle each evaluation whose
        rollouts changed, and each one whose due settle time came (``schedule``), until ``close``. A first read of
        the changes reads every item, so a new thread settles each evaluation, and finds the due times again."""
        queue = self.queue
        reconcile_at: float | None = 0.0
        retry_scenarios: tuple[str, ...] | None = None
        cursor = SettlementCursor()
        replay_preparations_at: float | None = 0.0
        while not self.stopped.is_set():
            if reconcile_at is not None and time.time() >= reconcile_at:
                try:
                    retry_scenarios = steps.fail_stopped(retry_scenarios)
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
                    starts = queue.items(
                        SERVING_QUEUE, id_prefix=PREPARATION_PREFIX, states=("failed", "finished"), payload=False
                    )
                except Exception:
                    logger.exception("could not read evaluation server starts")
                    replay_preparations_at = time.time() + polling.DUE_SETTLE_RETRY_SECONDS
                else:
                    for start in starts:
                        self.schedule.settle_after(
                            start.scenario, start.id.removeprefix(PREPARATION_PREFIX), queue.current_time()
                        )
                    replay_preparations_at = None
            try:
                changes = queue.read_changes(EVALUATIONS_QUEUE, cursor.sequence, payload=False)
            except Exception:
                # The store can fail for a moment; the thread reads again after its poll time.
                logger.exception("could not read the evaluations queue")
                self.stopped.wait(polling.RESULT_POLL_SECONDS)
                continue
            cursor.apply(changes, steps.settle_changed, self.schedule, queue, polling.DUE_SETTLE_RETRY_SECONDS)
            activations = self.schedule.apply_due(
                queue.current_time(), self.activations, steps.settle_changed, polling.DUE_SETTLE_RETRY_SECONDS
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

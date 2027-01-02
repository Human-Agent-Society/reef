"""Cancellation and progress preservation for stopped and completed evaluations."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from reef.control.evaluations.progress import (
    CANCELLED_ERROR,
    evaluation_progress,
    evaluation_stop_reason,
    rollout_ended,
    stop_metadata,
)
from reef.control.evaluations.settlement import polling
from reef.control.evaluations.settlement.polling import SettlementSchedule
from reef.control.evaluations.work import EvaluationWork
from reef.core.work.evaluation import (
    CAPACITY_WAIT_ERROR,
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    preparation_id,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import WorkItem
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import EvaluationStopReason, EvaluationStore, StoredEvaluation

SERVER_FAILURE = "inference could not serve the evaluation: "


@dataclass
class EvaluationCleanup:
    """The caller holds the scenario lock. Keep the last complete progress across queue retention.

    Manual cancellations, automatic supersession and early stops all use this queue and schedule.
    The retention interval determines when missing rows could be due to a sweep.
    """

    work: EvaluationWork
    schedule: SettlementSchedule
    work_retention_seconds: float
    queue: WorkQueue = field(init=False)

    def __post_init__(self) -> None:
        self.queue = self.work.queue

    def cancel_stored(self, scenario: str, store: EvaluationStore, stored: StoredEvaluation) -> StoredEvaluation:
        """Finish an earlier cancellation or cancel work that is still active."""
        evaluation_id = stored.evaluation_id
        if stored.state in ("queued", "running"):
            return self.cancel_active(scenario, store, evaluation_id)
        if evaluation_stop_reason(stored) == "cancelled":
            preparation = self.work.preparation(evaluation_id)
            if preparation is not None and not preparation.final:
                self.queue.cancel(SERVING_QUEUE, preparation.id, CANCELLED_ERROR)
            self.cancel_rollouts(scenario, store, stored)
        return stored

    def cancel_active(self, scenario: str, store: EvaluationStore, evaluation_id: str) -> StoredEvaluation:
        """Cancel an active evaluation under the scenario lock, before another rollout can start."""
        self.queue.cancel(SERVING_QUEUE, preparation_id(evaluation_id), CANCELLED_ERROR)
        cancelled = store.fail(evaluation_id, error=CANCELLED_ERROR, finished_at=time.time(), stop_reason="cancelled")
        try:
            self.cancel_rollouts(scenario, store, cancelled)
        except Exception:
            # The next settle cancels the rollouts that are still open (``repair_progress``).
            self.schedule.settle_after(
                scenario, evaluation_id, self.queue.current_time() + polling.DUE_SETTLE_RETRY_SECONDS
            )
            raise
        return cancelled

    def cancel_rollouts(self, scenario: str, store: EvaluationStore, cancelled: StoredEvaluation) -> None:
        """Finish cancellation under the scenario lock, including retries after a partial queue failure."""
        evaluation_id = cancelled.evaluation_id
        items = self.work.rollouts(evaluation_id, scenario, payload=False)
        templates = self.work.templates(evaluation_id, scenario, payload=False)
        item_ids = [item.id for item in (*items, *templates.values())]
        if item_ids:
            self.queue.cancel_items(
                EVALUATIONS_QUEUE, item_ids, CANCELLED_ERROR, metadata=stop_metadata("cancelled", CANCELLED_ERROR)
            )
        updated_items = self.clear_wait_marks(scenario, evaluation_id, CANCELLED_ERROR, "cancelled")
        if not self.complete_ended_items(cancelled, updated_items, time.time()):
            return
        # Preserve progress already saved for this end, even if retention pruned some or all items.
        self.keep_progress(scenario, store, cancelled, items=updated_items, only_if_missing=True)

    def repair_progress(self, scenario: str, store: EvaluationStore, stored: StoredEvaluation) -> None:
        """Repair an interrupted end without repeating activation or replacing a concurrent settlement. A cancel stores
        the end before it cancels the rollouts, so the work that an interrupted one left open is cancelled here."""
        evaluation_id = stored.evaluation_id
        if stored.finished_at is None or evaluation_id in store.ended_progress([evaluation_id]):
            return
        items = self.work.rollouts(evaluation_id, scenario, payload=False)
        if evaluation_stop_reason(stored) == "cancelled":
            templates = self.work.templates(evaluation_id, scenario, payload=False)
            if not all(map(rollout_ended, items)) or not all(template.final for template in templates.values()):
                self.cancel_rollouts(scenario, store, stored)
                return
        now = time.time()
        failed_start = False
        if not items:
            # A cancellation can race with readiness. Require a final start and protect against a sweep,
            # unless the start itself failed before any rollout could be published.
            start = self.work.preparation(evaluation_id)
            if start is None or not start.final:
                return
            failed_start = start.state == "failed" and stored.error == f"{SERVER_FAILURE}{start.error}"
        if failed_start or self.complete_ended_items(stored, items, now):
            progress = evaluation_progress(stored, items, now)
            store.keep_ended_progress(evaluation_id, stored.finished_at, progress, only_if_missing=True)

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

    def clear_wait_marks(
        self, scenario: str, evaluation_id: str, error: str, stop_reason: EvaluationStopReason | None
    ) -> tuple[WorkItem, ...]:
        """Take ``RETRY_WAIT_METADATA`` off each rollout of an evaluation whose items a cancel or a stop just ended
        with ``error`` (``WorkQueue.cancel_items``), so that none of them waits. A rollout that a retry or a resume
        chose keeps the error of its last attempt. A rollout parked for want of capacity (``CAPACITY_WAIT_ERROR``)
        gets ``error`` and the record of ``stop_reason`` in the same change (``WorkQueue.relabel_failed``), as if the
        cancel had ended it queued, so that ``rollout_cancelled`` and the evaluation's error say what ended it. The
        rollouts are read after the cancel: a worker parks only a rollout that it holds
        (``EvaluationRolloutWorker.defer``), and a cancelled one is final, so this read finds every rollout that a
        worker parked before the cancel."""
        items = self.work.rollouts(evaluation_id, scenario, payload=False)
        relabelled = {} if stop_reason is None else stop_metadata(stop_reason, error)
        updated: list[WorkItem] = []
        for item in items:
            if item.metadata.get(RETRY_WAIT_METADATA) is not True:
                updated.append(item)
                continue
            if item.error == CAPACITY_WAIT_ERROR:
                changed = self.queue.relabel_failed(
                    EVALUATIONS_QUEUE, item.id, error, {RETRY_WAIT_METADATA: False, **relabelled}
                )
            else:
                changed = self.queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, False)
            if changed is not None:
                updated.append(replace(changed, payload={}))
        return tuple(updated)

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
                self.work.rollouts(ended.evaluation_id, scenario, payload=False) if items is None else items
            )
            if ended.finished_at is not None and all(rollout_ended(item) for item in current_items):
                progress = self.work.progress(ended, current_items, time.time())
                store.keep_ended_progress(
                    ended.evaluation_id, ended.finished_at, progress, only_if_missing=only_if_missing
                )
        except (ReefError, OSError, ValueError):
            self.schedule.settle_after(
                scenario, ended.evaluation_id, self.queue.current_time() + polling.DUE_SETTLE_RETRY_SECONDS
            )
            raise

    def stop(
        self,
        scenario: str,
        store: EvaluationStore,
        evaluation_id: str,
        items: Sequence[WorkItem],
        *,
        item_error: str,
        error: str,
        stop_reason: EvaluationStopReason,
    ) -> None:
        """Stop the evaluation ``evaluation_id`` of ``scenario``: end each of its queue ``items`` that is not final
        with ``item_error``, take the wait marks off its rollouts, fail it in ``store`` with ``error`` and
        ``stop_reason``, and keep its progress.

        The rollouts end first, so that a reader that sees the failed evaluation counts them. The caller holds the
        scenario's lock, so no settle adds a rollout to the evaluation meanwhile.
        """
        self.queue.cancel_items(
            EVALUATIONS_QUEUE, [item.id for item in items], item_error, metadata=stop_metadata(stop_reason, item_error)
        )
        updated_items = self.clear_wait_marks(scenario, evaluation_id, item_error, stop_reason)
        stopped = store.fail(evaluation_id, error=error, finished_at=time.time(), stop_reason=stop_reason)
        self.keep_progress(scenario, store, stopped, items=updated_items)

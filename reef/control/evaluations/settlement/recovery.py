"""Reconcile incomplete evaluation starts and reruns without loading idle scenarios."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from contextlib import closing

from reef.control.evaluations.activation.activations import StorageEvaluationSource
from reef.control.evaluations.progress import (
    STOPPED_ERROR,
    evaluation_stop_reason,
)
from reef.control.evaluations.reruns.reruns import PENDING_RERUNS
from reef.control.evaluations.settlement.polling import SettlementSchedule
from reef.control.evaluations.work import EvaluationWork
from reef.control.scenario.access import ScenarioAccess
from reef.storage.scenario.evaluations import KeyedEvaluationStore, StoredEvaluation

logger = logging.getLogger(__name__)


def reconcile_scenario(
    scenario: str,
    access: ScenarioAccess,
    work: EvaluationWork,
    schedule: SettlementSchedule,
    startup_source: StorageEvaluationSource | None,
    *,
    retry: bool,
    publish_start: Callable[[KeyedEvaluationStore, StoredEvaluation, str], StoredEvaluation],
) -> None:
    """Recover one scenario's journaled work before checking for lost rollouts."""
    if startup_source is not None:
        # Inspect storage directly so idle scenarios are not loaded into ScenarioRegistry.
        # The lock waits for an admission that stored its start and did not yet queue its first item.
        with access.registry.lock_for(scenario):
            if retry and not access.registry.directory.has(scenario):
                return
            with closing(startup_source.storage.open(scenario)) as session:
                evaluations = session.evaluations
                has_reruns = bool(session.states.open(PENDING_RERUNS).state_document_keys())
                has_pending = isinstance(evaluations, KeyedEvaluationStore) and bool(evaluations.pending_starts())
                has_active = bool(evaluations.active())
        if not has_pending and not has_active and not has_reruns:
            return
    with access.locked(scenario) as current:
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
                schedule.settle_after(scenario, evaluation_id, work.queue.current_time())
        if isinstance(evaluations, KeyedEvaluationStore):
            for evaluation_id, first_work_json in evaluations.pending_starts():
                if evaluation_id in pending:
                    continue
                started = evaluations.read(evaluation_id)
                if started is not None and started.state in ("queued", "running"):
                    publish_start(evaluations, started, first_work_json)
                # A cancelled start can still need its first work item when the client resumes it.
                elif started is None or evaluation_stop_reason(started) != "cancelled":
                    evaluations.complete_start(evaluation_id)
        for stored in evaluations.active():
            if stored.evaluation_id in pending:
                continue
            if not work.rollouts(stored.evaluation_id, scenario, payload=False) and not work.templates(
                stored.evaluation_id, scenario, payload=False
            ):
                if work.preparation(stored.evaluation_id) is not None:
                    schedule.settle_after(scenario, stored.evaluation_id, work.queue.current_time())
                    continue
                evaluations.fail(
                    stored.evaluation_id,
                    error=STOPPED_ERROR,
                    finished_at=time.time(),
                    stop_reason="service_stopped",
                )

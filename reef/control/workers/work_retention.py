"""Control's sweep of ended work items: the queues keep each ended item for a retention time, then lose it."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict

from reef.artifact.repository import RepositoryBackendFactory
from reef.control.scenario.access import ScenarioAccess
from reef.control.workers.scenario_deletes import DeletedScenarioCleanup
from reef.core.errors import ScenarioNotFoundError
from reef.evaluation.service.messages import (
    EVALUATION_ROLLOUT_KIND,
    PREPARATION_PREFIX,
    TASK_TEMPLATE_KIND,
    item_position,
)
from reef.evaluation.service.worker import EVALUATIONS_QUEUE
from reef.execution.workers import ServiceWorker
from reef.protocol.training.queues import JOBS_QUEUE
from reef.storage.coordination.served_models import SERVING_QUEUE
from reef.storage.coordination.work_queue import WorkQueue
from reef.train.service.worker import discard_ended_content

logger = logging.getLogger(__name__)

#: The seconds between two sweeps.
SWEEP_INTERVAL_SECONDS = 3600.0


class EndedWorkSweeper(ServiceWorker):
    """Deletes the final work items that changed last more than ``retention_seconds`` ago, every
    ``interval_seconds``.

    Values: ``queue`` holds the items; ``backends`` opens the artifact store of a scenario; ``deletions`` cleans up
    the deleted scenarios, or is None for a sweep of ended items only; ``retention_seconds`` and
    ``interval_seconds`` are positive. A failed sweep is logged, and the next one runs after ``interval_seconds``,
    or at once after ``wake``. A sweep first cleans up the deleted scenarios (``DeletedScenarioCleanup.clean_up``),
    so their jobs end and their content goes before the rest of the sweep. Before a sweep deletes the items, it discards the stored content of the checkpoints
    of the training jobs among them (``reef.train.service.worker.discard_ended_content``), so the artifact store keeps
    no checkpoint that no commit took for longer than its job's item. A job item whose content could not be
    discarded stays for the next sweep, for at most one more retention time: then the sweep gives the content up.
    The rollout and template items of an evaluation stay while the evaluation has not ended, and for
    ``retention_seconds`` after its end, as ``scenarios`` reads the evaluations; without ``scenarios``, they get no
    such hold. A settle of a running evaluation reads its items, so a deleted one would run again.
    After the items, the sweep frees the storage that discarded content still holds
    (``RepositoryBackendFactory.reclaim_discarded``): a discard only deletes the content's name, so its files stay
    until the next sweep.

    Purpose: the dispatcher of a control instance runs one, so that the queues hold the items that a producer may
    still read (a job's trainer, an evaluation's results) and no item forever, and so that nothing of a deleted
    scenario stays. A delete wakes it.
    """

    def __init__(
        self,
        queue: WorkQueue,
        backends: RepositoryBackendFactory,
        *,
        retention_seconds: float,
        interval_seconds: float = SWEEP_INTERVAL_SECONDS,
        deletions: DeletedScenarioCleanup | None = None,
        scenarios: ScenarioAccess | None = None,
    ) -> None:
        if retention_seconds <= 0 or interval_seconds <= 0:
            raise ValueError("retention_seconds and interval_seconds are positive")
        self.queue = queue
        self.backends = backends
        self.retention_seconds = retention_seconds
        self.interval_seconds = interval_seconds
        self.deletions = deletions
        self.scenarios = scenarios
        self.stopped = threading.Event()
        #: Set by ``wake`` and ``stop``: the thread sweeps at once, or ends.
        self.woken = threading.Event()
        #: Held for one whole sweep, so a sweep that a caller runs waits for the one that the thread runs.
        self.sweep_lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.stopped.clear()
        self.thread = threading.Thread(target=self.run, name="reef-ended-work-sweep", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.woken.set()
        if self.deletions is not None:
            self.deletions.stop()
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def run(self) -> None:
        while not self.stopped.is_set():
            self.sweep()
            self.woken.wait(self.interval_seconds)
            self.woken.clear()

    def wake(self) -> None:
        """Let the thread sweep now, not at the end of its interval."""
        self.woken.set()

    def sweep(self) -> int:
        """Clean up the deleted scenarios, delete the items that ended before the retention, then free the storage
        of discarded content; return how many items went, 0 when the store failed."""
        with self.sweep_lock:
            return self.sweep_once()

    def sweep_once(self) -> int:
        """One sweep, as ``sweep`` describes it; the caller holds ``sweep_lock``."""
        if self.deletions is not None:
            try:
                self.deletions.clean_up()
            except Exception:
                logger.exception("could not clean up the deleted scenarios")
        try:
            ended_before = time.time() - self.retention_seconds
            kept = discard_ended_content(
                self.queue,
                self.backends,
                ended_before=ended_before,
                give_up_before=ended_before - self.retention_seconds,
            )
            keep = {JOBS_QUEUE: kept, **self.kept_evaluation_items(ended_before)}
            deleted = self.queue.delete_final(finished_before=ended_before, keep=keep)
        except Exception:
            logger.exception("could not delete the ended work items")
            deleted = 0
        try:
            self.backends.reclaim_discarded()
        except Exception:
            logger.exception("could not free the storage of discarded content")
        return deleted

    def kept_evaluation_items(self, ended_before: float) -> dict[str, list[str]]:
        """The rollout, template and dedicated serving items that must stay, by queue: those of each evaluation that has an item that
        ended before ``ended_before`` and that is queued or running, or that ended at or after ``ended_before``.

        The items of an evaluation that its scenario no longer holds, or of a deleted scenario, go. An evaluation
        whose scenario cannot be read keeps its items for the next sweep."""
        if self.scenarios is None:
            return {}
        # The items of each evaluation, by scenario, and the evaluations that have an item to delete.
        evaluation_items: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        expired: set[tuple[str, str]] = set()
        for item in self.queue.items(EVALUATIONS_QUEUE, payload=False):
            if item.kind not in (EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND):
                continue
            evaluation_id = item_position(item.id)[0]
            evaluation_items[item.scenario][evaluation_id].append(item.id)
            if item.final and item.ended_at is not None and item.ended_at < ended_before:
                expired.add((item.scenario, evaluation_id))
        # A ready endpoint can outlive the retention window while its evaluation still needs it.
        for item in self.queue.items(SERVING_QUEUE, id_prefix=PREPARATION_PREFIX, payload=False):
            if item.final and item.ended_at is not None and item.ended_at < ended_before:
                evaluation_id = item.id.removeprefix(PREPARATION_PREFIX)
                evaluation_items[item.scenario][evaluation_id].append(item.id)
                expired.add((item.scenario, evaluation_id))
        kept: list[str] = []
        for scenario, items_by_evaluation in evaluation_items.items():
            evaluation_ids = [
                evaluation_id for evaluation_id in items_by_evaluation if (scenario, evaluation_id) in expired
            ]
            if not evaluation_ids:
                continue
            try:
                with self.scenarios.locked(scenario, wait_for_newest_commit=False) as current:
                    stored = [current.store.evaluations.read(evaluation_id) for evaluation_id in evaluation_ids]
            except ScenarioNotFoundError:
                continue
            except Exception:
                logger.exception("could not read the evaluations of %s; their work items stay", scenario)
                kept.extend(
                    item_id for evaluation_id in evaluation_ids for item_id in items_by_evaluation[evaluation_id]
                )
                continue
            for evaluation in stored:
                if evaluation is not None and (
                    evaluation.finished_at is None or evaluation.finished_at >= ended_before
                ):
                    kept.extend(items_by_evaluation[evaluation.evaluation_id])
        return {
            EVALUATIONS_QUEUE: [item_id for item_id in kept if not item_id.startswith(PREPARATION_PREFIX)],
            SERVING_QUEUE: [item_id for item_id in kept if item_id.startswith(PREPARATION_PREFIX)],
        }


__all__ = ["SWEEP_INTERVAL_SECONDS", "EndedWorkSweeper"]

"""Control's sweep of ended work items: the queues keep each ended item for a retention time, then lose it."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict

from reef.artifact.backend import ArtifactBackend
from reef.control.scenario.access import ScenarioAccess
from reef.control.workers.scenario_deletes import DeletedScenarioCleanup
from reef.core.errors import ScenarioNotFoundError
from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    PREPARATION_PREFIX,
    TASK_TEMPLATE_KIND,
    item_position,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import FINAL_STATES
from reef.core.work.samples import SAMPLES_QUEUE
from reef.core.work.training import JOB_KIND_CONTRACT, JOBS_QUEUE
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.execution.workers import IntervalWorker
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkQueue
from reef.train.service.worker import discard_ended_content

logger = logging.getLogger(__name__)

#: The seconds between two sweeps.
SWEEP_INTERVAL_SECONDS = 3600.0


class EndedWorkSweeper(IntervalWorker):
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
    An ended job stays with its content until its trainer committed its end (``held_jobs``).
    The rollout and template items of an evaluation stay while the evaluation has not ended, and for
    ``retention_seconds`` after its end, as ``scenarios`` reads the evaluations; without ``scenarios``, they get no
    such hold. A settle of a running evaluation reads its items, so a deleted one would run again.
    An item of the samples queue that nothing ran for ``retention_seconds`` is cancelled: an earlier Reef left it, and
    no service takes it (``end_samples_items``).
    After the items, the sweep frees the storage that discarded content still holds
    (``ArtifactBackend.reclaim_discarded``): a discard only deletes the content's name, so its files stay
    until the next sweep.

    Purpose: the dispatcher of a control instance runs one, so that the queues hold the items that a producer may
    still read (a job's trainer, an evaluation's results) and no item forever, and so that nothing of a deleted
    scenario stays. A delete wakes it.
    """

    def __init__(
        self,
        queue: WorkQueue,
        backends: ArtifactBackend,
        *,
        retention_seconds: float,
        interval_seconds: float = SWEEP_INTERVAL_SECONDS,
        deletions: DeletedScenarioCleanup | None = None,
        scenarios: ScenarioAccess | None = None,
    ) -> None:
        if retention_seconds <= 0:
            raise ValueError("retention_seconds is positive")
        super().__init__(
            thread_name="reef-ended-work-sweep",
            interval_seconds=interval_seconds,
            round_error="could not sweep the ended work items",
        )
        self.queue = queue
        self.backends = backends
        self.retention_seconds = retention_seconds
        self.deletions = deletions
        self.scenarios = scenarios
        #: Held for one whole sweep, so a sweep that a caller runs waits for the one that the thread runs.
        self.sweep_lock = threading.Lock()

    def begin_stop(self) -> None:
        """Let the thread end after its current sweep, and end the wait of a running cleanup of deleted scenarios."""
        super().begin_stop()
        if self.deletions is not None:
            self.deletions.stop()

    def stop(self) -> None:
        """End the wait of a running cleanup, then end the thread and wait for it."""
        self.begin_stop()
        super().stop()

    def run_round(self) -> None:
        """One round of the thread: one ``sweep``."""
        self.sweep()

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
            ended_before = self.queue.current_time() - self.retention_seconds
            self.end_samples_items(ended_before)
            held = self.held_jobs(ended_before)
            kept = discard_ended_content(
                self.queue,
                self.backends,
                ended_before=ended_before,
                give_up_before=ended_before - self.retention_seconds,
                held=held,
            )
            keep = {JOBS_QUEUE: held.union(kept), **self.kept_evaluation_items(ended_before)}
            deleted = self.queue.maintenance.delete_final(finished_before=ended_before, keep=keep)
        except Exception:
            logger.exception("could not delete the ended work items")
            deleted = 0
        try:
            self.backends.reclaim_discarded()
        except Exception:
            logger.exception("could not free the storage of discarded content")
        return deleted

    def end_samples_items(self, waiting_before: float) -> None:
        """Cancel each item of the samples queue that waits, or whose worker is gone, since before ``waiting_before``
        (time of the queue).

        An earlier Reef that still runs beside this one would have taken the item in that time. When it runs control
        again, it asks for a new item in place of a cancelled one."""
        waiting = [
            item.id
            for item in self.queue.items(SAMPLES_QUEUE, payload=False)
            if not item.final and max(item.available_at, item.lease_expires_at or 0.0) < waiting_before
        ]
        self.queue.cancel_items(SAMPLES_QUEUE, waiting, "no service of this Reef runs the samples queue")

    def held_jobs(self, ended_before: float) -> frozenset[str]:
        """The IDs of the jobs that ended before ``ended_before`` and whose end a trainer can still commit: each job
        that the stored state of a trainer names as running, and each job of a training request that no commit consumed
        yet, which control can still record.

        The requests are read before the states. The commit that records a job stores the state first, and only then
        does its request count as consumed. So a job whose request is consumed here is in the state that is read
        after it, or its end is committed. In the other order, a commit between the two reads would hide the job from
        both.

        A scenario that does not exist, such as a deleted one, holds nothing. Without ``scenarios``, only the requests
        hold jobs. A scenario whose state cannot be read holds all its jobs until the next sweep. An
        error of the database itself, which holds every scenario, propagates, and the sweep then deletes no item."""
        ended: dict[str, list[str]] = defaultdict(list)
        for item in self.queue.items(JOBS_QUEUE, states=FINAL_STATES, payload=False):
            if item.ended_at is not None and item.ended_at < ended_before:
                ended[item.scenario].append(item.id)
        if not ended:
            return frozenset()
        pending: dict[str, set[str]] = defaultdict(set)
        for item in self.queue.items(TRAINING_REQUESTS_QUEUE, payload=False):
            if not item.final:
                pending[item.scenario].add(item.id)
        held: set[str] = set()
        for scenario, job_ids in ended.items():
            try:
                if self.scenarios is not None:
                    registry = self.scenarios.registry
                    if not registry.directory.has(scenario):
                        continue
                    held.update(*registry.factory.running_jobs(scenario).values())
            except (ReefError, OSError, ValueError):
                logger.exception("could not read the running jobs of %s; its ended jobs stay", scenario)
                held.update(job_ids)
                continue
            if scenario not in pending:
                continue
            for item in self.queue.items(JOBS_QUEUE, scenario=scenario, states=FINAL_STATES):
                try:
                    request = JOB_KIND_CONTRACT.payload_of(item).request
                except ValueError:
                    # Another release wrote it: no trainer can record it.
                    continue
                if request is not None and request.id in pending[scenario]:
                    held.add(item.id)
        return frozenset(held)

    def kept_evaluation_items(self, ended_before: float) -> dict[str, list[str]]:
        """The rollout, template and dedicated serving items that must stay, by queue: those of each evaluation that has an item that
        ended before ``ended_before`` (time of the queue) and that is queued or running, or that ended within the
        retention. This process's clock, which gives an evaluation its ``finished_at``, decides the last one.

        The items of an evaluation that its scenario no longer holds, or of a deleted scenario, go. An evaluation
        whose scenario cannot be read keeps its items for the next sweep."""
        if self.scenarios is None:
            return {}
        evaluation_ended_before = time.time() - self.retention_seconds
        # The items of each evaluation, by scenario, and the evaluations that have an item to delete.
        evaluation_items: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        expired: set[tuple[str, str]] = set()
        for item in self.queue.items(EVALUATIONS_QUEUE, states=FINAL_STATES, payload=False):
            if item.kind not in (EVALUATION_ROLLOUT_KIND, TASK_TEMPLATE_KIND):
                continue
            evaluation_id = item_position(item.id)[0]
            evaluation_items[item.scenario][evaluation_id].append(item.id)
            if item.ended_at is not None and item.ended_at < ended_before:
                expired.add((item.scenario, evaluation_id))
        # A ready endpoint can outlive the retention window while its evaluation still needs it.
        for item in self.queue.items(SERVING_QUEUE, id_prefix=PREPARATION_PREFIX, states=FINAL_STATES, payload=False):
            if item.ended_at is not None and item.ended_at < ended_before:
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
                    evaluation.finished_at is None or evaluation.finished_at >= evaluation_ended_before
                ):
                    kept.extend(items_by_evaluation[evaluation.evaluation_id])
        return {
            EVALUATIONS_QUEUE: [item_id for item_id in kept if not item_id.startswith(PREPARATION_PREFIX)],
            SERVING_QUEUE: [item_id for item_id in kept if item_id.startswith(PREPARATION_PREFIX)],
        }


__all__ = ["SWEEP_INTERVAL_SECONDS", "EndedWorkSweeper"]

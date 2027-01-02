"""Control's watcher of the shared store: job progress and requests that other processes add.

In the split layout, the training service runs jobs in other processes. Control learns of them from the store alone:
each round, ``StoreChangesWatcher`` reads the changed items of the jobs, training request, serving, job checks and
recipe rounds queues. A new training request wakes the scenario's local workers, which build its job; an answered job
check, or a job that saved a checkpoint or ended, wakes them too, so they submit or commit it without waiting for
their next poll. A recipe round's trial that ran to its end wakes the round loop, which decides the round. In the
one-process layout the same events, except the answer of a check and the end of a trial, also arrive in process; a
second wake changes nothing.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from threading import Lock

from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.work.evaluation import round_result_of
from reef.core.work.inference import SERVE_KIND_CONTRACT, SERVING_KIND, SERVING_QUEUE
from reef.core.work.recipe_rounds import RECIPE_ROUNDS_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE, CheckMetadata
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.execution.workers import IntervalWorker, QueueWorkerStop
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.artifact_items import request_artifact_copy
from reef.storage.data.store import DataStore
from reef.storage.scenario.store import ScenarioSettings

logger = logging.getLogger(__name__)

#: The recipe rounds that one round of the watcher reads at most. The item of a round holds the files that it carries,
#: up to 2 MiB, and the first rounds of a control process read every round that the queue still holds.
ROUNDS_PER_READ = 20

#: Check loaded scenarios in bounded groups without polling every trainer.
DATA_SWEEP_SECONDS = 5.0
DATA_WAKES_PER_ROUND = 64


class StoreChanges(ABC):
    """What control does when the shared store changes.

    ScenarioWork implements these operations for one control instance. Changes to
    training requests, jobs and serving routes wake training by name only if the scenario is still loaded.
    """

    @abstractmethod
    def retry_owner_copies(self) -> None:
        """Retry incomplete owner copies for scenarios that are still loaded."""

    def reconcile_data(self) -> None:
        """Recover missed data syncs when this control has a data store."""
        return

    @abstractmethod
    def wake_training(self, scenario: str) -> None:
        """Wake the local workers of a loaded scenario to handle new input, job progress or published routes."""


class ScenarioWork(StoreChanges):
    """Schedule work for scenarios in one deployment.

    DispatcherLifecycle supplies ScenarioAccess (access) and LocalTrainingWorkers (local_workers).
    They must share a registry, so ``access.registry is local_workers.registry``.
    The deployment's WorkQueue (queue) carries, when data_store is a DataStore instead of None, artifact
    copies. Store notifications only wake workers for loaded scenarios.
    copy_retries holds scenario names until a copy is queued or the scenario unloads. retry_lock protects the set.
    Stored settings own the pending step across restarts.
    """

    def __init__(
        self,
        access: ScenarioAccess,
        queue: WorkQueue,
        local_workers: LocalTrainingWorkers,
        data_store: DataStore | None,
    ) -> None:
        if access.registry is not local_workers.registry:
            raise ValueError("access and local training workers must use the same scenario registry")
        self.access = access
        self.queue = queue
        self.local_workers = local_workers
        self.data_store = data_store
        self.copy_retries: set[str] = set()
        self.retry_lock = Lock()
        # Only this control's watcher uses these. A restarted control checks all loaded scenarios again.
        self.next_data_sweep = 0.0
        self.data_wakes: deque[tuple[str, str]] = deque()
        self.delivered: dict[tuple[str, str], str] = {}
        self.failed_wakes: dict[tuple[str, str], int] = {}

    def reconcile_data(self) -> None:
        """Recover a missing sync even if the writer stopped before enqueue or a different control took the item.

        Read only tokens for loaded scopes. A failed read or wake must not delay the regular queue checks.
        Each sweep forgets unloaded scenarios. Loading already reads current data.
        """
        if self.data_store is None:
            return
        registry = self.access.registry
        now = time.monotonic()
        if not self.data_wakes and now >= self.next_data_sweep:
            scopes = {(current.data_owner, current.name) for current in registry.loaded_scenarios()}
            self.delivered = {key: value for key, value in self.delivered.items() if key in scopes}
            self.failed_wakes = {key: value for key, value in self.failed_wakes.items() if key in scopes}
            self.data_wakes.extend(sorted(scopes))
            self.next_data_sweep = now + DATA_SWEEP_SECONDS
        if not self.data_wakes:
            return
        batch = [self.data_wakes.popleft() for _ in range(min(DATA_WAKES_PER_ROUND, len(self.data_wakes)))]
        try:
            revisions = self.data_store.uses.sync_revisions(batch)
        except (OSError, ReefError):
            logger.exception("could not read data sync revisions, will retry next sweep")
            return
        for scope in batch:
            pending = revisions.get(scope)
            if pending is None or self.delivered.get(scope) == pending[0]:
                continue
            revision, changed_at = pending
            owner, name = scope
            current = registry.get_optional(name)
            if current is None or current.data_owner != owner:
                continue
            age = max(0.0, time.time() - changed_at)
            retries = self.failed_wakes.get(scope, 0)
            try:
                self.local_workers.wake(current)
            except (RuntimeError, OSError, ReefError):
                self.failed_wakes[scope] = retries + 1
                logger.exception("scenario %r: data wake failed, age %.1fs, retries %d", name, age, retries)
                continue
            # Mark only the token we read. A change during wake remains visible on the next sweep.
            self.delivered[scope] = revision
            self.failed_wakes.pop(scope, None)
            logger.debug("scenario %r: data wake delivered, age %.1fs, retries %d", name, age, retries)

    def copy_for_owner(self, scenario: str, *, just_loaded: bool) -> None:
        """Request artifact items under the scenario lock. A queue outage must not prevent loading."""
        try:
            self.finish_owner_copy(scenario, just_loaded=just_loaded)
        except Exception:
            logger.exception("scenario %r: will retry the artifact copy on the next store check", scenario)

    def retry_owner_copies(self) -> None:
        """Retry by name so a reload inherits the work. An unloaded scenario retries on its next load."""
        registry = self.access.registry
        with self.retry_lock:
            pending = self.copy_retries.copy()
        for name in pending:
            with registry.lock_for(name, blocking=False) as acquired:
                if not acquired:
                    continue
                with self.retry_lock:
                    if name not in self.copy_retries:
                        continue
                    self.copy_retries.remove(name)
                if registry.get_loaded(name) is not None:
                    self.copy_for_owner(name, just_loaded=False)

    def finish_owner_copy(self, scenario: str, *, just_loaded: bool, settings: ScenarioSettings | None = None) -> None:
        """Under the scenario lock, request a copy for the loaded owner and retire its pending step.

        Only a fresh load is known to use the stored owner. A queued retry may refer to an older instance
        left in place when an owner change failed to reload it.
        A restart between enqueue and the final write can repeat the copy. The data service skips existing items.
        """
        registry = self.access.registry
        storage = registry.storage
        # The caller holds the scenario lock. The watcher can retry only after this attempt returns.
        with self.retry_lock:
            self.copy_retries.add(scenario)
        if settings is None:
            settings = storage.read_settings(scenario)
        if settings.owner_change_step == "reload" and not just_loaded:
            registry.reload(scenario)
            settings = storage.read_settings(scenario)
        if settings.owner_change_step == "reload":
            settings = storage.advance_owner_change(scenario, settings)
        self.request_artifact_copy(scenario)
        if settings is not None and settings.owner_change_step == "copy":
            storage.advance_owner_change(scenario, settings)
        with self.retry_lock:
            self.copy_retries.discard(scenario)

    def request_artifact_copy(self, scenario: str, *, artifact_ids: Sequence[str] | None = None) -> None:
        """Ask the data service to copy artifacts of ``scenario`` to artifact items, when there is a data store."""
        if self.data_store is not None:
            request_artifact_copy(self.queue, scenario, artifact_ids=artifact_ids)

    def wake_training(self, scenario: str) -> None:
        """Wake local training workers for a store change without loading an idle scenario."""
        current = self.access.registry.get_loaded(scenario)
        if current is not None:
            self.local_workers.wake(current)


#: The queues whose changes wake training.
TRAINING_WAKE_QUEUES = (JOBS_QUEUE, CHECKS_QUEUE, TRAINING_REQUESTS_QUEUE, SERVING_QUEUE)


class StoreChangesWatcher(IntervalWorker):
    """Reads the work queues for the changes that the workers of this and of other processes make.

    Values: ``registry`` holds the loaded scenarios; ``queue`` is the work queue; ``changes`` is called for each
    change; ``round_loop`` is the worker that decides recipe rounds, which a trial's result wakes; ``interval_seconds``
    is the time between rounds of the watcher. ``jobs_sequence`` holds the newest ``changed_sequence`` read from the
    jobs queue, ``checks_sequence`` from the job checks queue, ``rounds_sequence`` from the recipe rounds queue, and
    ``request_sequence`` from the training request queue.
    ``serving_sequence`` tracks startup completions that snapshot training's wait.

    Purpose: the dispatcher of a control instance runs it.
    """

    def __init__(
        self,
        registry: ScenarioRegistry,
        queue: WorkQueue,
        changes: StoreChanges,
        round_loop: IntervalWorker,
        *,
        interval_seconds: float = 1.0,
    ) -> None:
        super().__init__(
            thread_name="reef-store-changes",
            interval_seconds=interval_seconds,
            round_error="could not read the changes of the shared store",
        )
        self.registry = registry
        self.queue = queue
        self.changes = changes
        self.round_loop = round_loop
        # A wake or a stop also ends the wait for an announcement.
        self.woken = QueueWorkerStop(queue, JOBS_QUEUE)
        self.seen: dict[str, int] = {}
        self.jobs_sequence = 0
        self.checks_sequence = 0
        self.rounds_sequence = 0
        self.request_sequence = 0
        self.serving_sequence = 0

    def wait_for_round(self) -> None:
        """Wait for a change that a worker of this process announced since the last round began. The interval finds the
        changes of other processes."""
        if not self.woken.is_set():
            self.queue.arrivals.wait_beyond(self.seen, self.interval_seconds)

    def run_round(self) -> None:
        """One round: report the scenarios whose jobs saved a checkpoint or ended, then those with new training
        requests or published routes, then those whose job checks have an answer. Last, wake the round loop when a
        recipe round's trial ran to its end. A round reads all the changes of the other queues, and one page of the
        job checks and one of the recipe rounds.

        A sequence advances only after its report returns, so a report that raises comes again next round.
        """
        self.seen = self.queue.arrivals.counts(TRAINING_WAKE_QUEUES)
        self.changes.reconcile_data()
        self.changes.retry_owner_copies()
        while changed := self.queue.read_changes(JOBS_QUEUE, self.jobs_sequence):
            for scenario in sorted({item.scenario for item in changed if item.final or item.progress}):
                self.changes.wake_training(scenario)
            self.jobs_sequence = changed[-1].changed_sequence
        while changed := self.queue.read_changes(TRAINING_REQUESTS_QUEUE, self.request_sequence):
            for scenario in sorted({item.scenario for item in changed if item.state == "queued"}):
                self.changes.wake_training(scenario)
            self.request_sequence = changed[-1].changed_sequence
        while changed := self.queue.read_changes(SERVING_QUEUE, self.serving_sequence):
            # A finished serve item that published routes changed what the scenario serves.
            for scenario in sorted(
                {
                    item.scenario
                    for item in changed
                    if item.kind == SERVING_KIND
                    and item.state == "finished"
                    and (served := SERVE_KIND_CONTRACT.result_of(item)) is not None
                    and served.routes
                }
            ):
                self.changes.wake_training(scenario)
            self.serving_sequence = changed[-1].changed_sequence
        # The job checks and the recipe rounds come last, and a round reads one page of each. The workers that wait for
        # them also poll, but an idle trainer waits for a training request or a published route: a long history of
        # these two queues, or a read of them that raises, must not hold back those wakes or the stop of the watcher.
        if changed := self.queue.read_changes(CHECKS_QUEUE, self.checks_sequence):
            # Control changes the item each time it asks, and marks an answer that it read. Only an unread answer
            # wakes it, so that its own changes do not.
            for scenario in sorted(
                {item.scenario for item in changed if item.final and not CheckMetadata.of(item).answer_read}
            ):
                self.changes.wake_training(scenario)
            self.checks_sequence = changed[-1].changed_sequence
        if changed := self.queue.read_changes(
            RECIPE_ROUNDS_QUEUE, self.rounds_sequence, limit=ROUNDS_PER_READ, payload=False
        ):
            for item in changed:
                trial_result = round_result_of(item)
                # A failed trial wakes nothing: the next attempt waits for the loop's interval, so that a short outage
                # of the sandboxes does not use up every attempt of the round.
                if trial_result is not None and trial_result.error is None:
                    self.round_loop.wake()
            self.rounds_sequence = changed[-1].changed_sequence


__all__ = ["StoreChanges", "StoreChangesWatcher"]

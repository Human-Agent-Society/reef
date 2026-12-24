"""Control's watcher of the shared store: records, samples, job progress and requests that other processes add.

In the split layout, the inference service appends records, the samples service makes samples and the training
service runs jobs in other processes. Control learns of them from the store alone: each round,
``StoreChangesWatcher`` reads the newest record sequence of each loaded scenario and the changed items of the
samples, jobs, job checks and training request queues. New records make control queue a record selection; a finished
selection, or a new training request, wakes the scenario's local workers, which build the next job from the
sample store; an answered job check, or a job that saved a checkpoint or ended, wakes them too, so they submit or
commit it without waiting for their next poll. A recipe round's trial that ran to its end wakes the round loop, which
decides the round. In the one-process layout the same events, except the answer of a check and the end of a trial, also
arrive in process; a second request or wake changes nothing.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from threading import Lock

from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.inference import SERVE_KIND_CONTRACT, SERVING_KIND, SERVING_QUEUE
from reef.core.work.recipe_rounds import RECIPE_ROUNDS_QUEUE
from reef.core.work.samples import RECORD_SELECTION_KIND, RECORD_SELECTION_KIND_CONTRACT, SAMPLES_QUEUE
from reef.core.work.training import CHECKS_QUEUE, JOBS_QUEUE, CheckMetadata
from reef.core.work.training_requests import TRAINING_REQUESTS_QUEUE
from reef.execution.workers import IntervalWorker
from reef.samples.service.worker import request_selection
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.artifact_items import request_artifact_copy
from reef.storage.data.store import DataStore
from reef.storage.scenario.store import ScenarioSettings


logger = logging.getLogger(__name__)

#: The recipe rounds that one round of the watcher reads at most. The item of a round holds the files that it carries,
#: up to 2 MiB, and the first rounds of a control process read every round that the queue still holds.
ROUNDS_PER_READ = 20


class StoreChanges(ABC):
    """What control does when the shared store changes.

    ScenarioWork implements these operations for one control instance. The watcher
    reports records on a loaded scenario for selection. Changes to samples, training requests,
    jobs and serving routes wake training by name only if the scenario is still loaded.
    """

    @abstractmethod
    def retry_owner_copies(self) -> None:
        """Retry incomplete owner copies for scenarios that are still loaded."""

    @abstractmethod
    def records_added(self, current: Scenario) -> None:
        """``current``'s record store holds records that this process did not accept."""

    @abstractmethod
    def wake_training(self, scenario: str) -> None:
        """Wake the local workers of a loaded scenario to handle new input, job progress or published routes."""


class ScenarioWork(StoreChanges):
    """Schedule work for scenarios in one deployment.

    DispatcherLifecycle supplies ScenarioAccess (access) and LocalTrainingWorkers (local_workers).
    They must share a registry, so ``access.registry is local_workers.registry``.
    The deployment's WorkQueue (queue) carries sample selections and, when data_store is a DataStore
    instead of None, artifact copies. Store notifications only wake workers for loaded scenarios.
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

    def records_added(self, current: Scenario) -> None:
        """Another process appended records to ``current``: ask for their samples."""
        self.request_samples(current, "records")

    def wake_training(self, scenario: str) -> None:
        """Wake local training workers for a store change without loading an idle scenario."""
        current = self.access.registry.get_loaded(scenario)
        if current is not None:
            self.local_workers.wake(current)

    def request_samples(self, current: Scenario, trigger: str) -> None:
        """Queue a record selection of the new records of each trainer of ``current`` that trains,
        because of ``trigger`` (``reef.core.work.samples.TRIGGERS``)."""
        for component_trainer in current.trainers:
            if component_trainer.trainer.trains:
                request_selection(self.queue, current.name, component_trainer.component, trigger=trigger)

    def consume_new_records(self, current: Scenario, trigger: str) -> None:
        """Start the consumption of new durable records of ``current`` by each of its trainers, because of ``trigger``.

        Every component's trainer sees the records. A trainer that trains gets a record selection
        (``request_samples``), and its local worker wakes to build jobs from the samples. A trainer that trains
        nothing only advances its record cursor, here.
        """
        self.request_samples(current, trigger)
        self.local_workers.wake(current)
        for component_trainer in current.trainers:
            if not component_trainer.trainer.trains:
                component_trainer.trainer.data.read_new_records()


class StoreChangesWatcher(IntervalWorker):
    """Reads the record store and the samples queue for changes that other processes make.

    Values: ``registry`` holds the loaded scenarios; ``queue`` is the work queue; ``changes`` is called for each
    change; ``round_loop`` is the worker that decides recipe rounds, which a trial's result wakes; ``interval_seconds``
    is the time between rounds of the watcher. ``record_sequences`` holds the newest record sequence
    seen for each loaded scenario, ``queue_sequence`` the newest ``changed_sequence`` read from the samples queue,
    ``jobs_sequence`` the newest one read from the jobs queue, ``checks_sequence`` from the job checks queue,
    ``rounds_sequence`` from the recipe rounds queue, and ``request_sequence`` from the training request queue.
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
        self.record_sequences: dict[str, int] = {}
        self.queue_sequence = 0
        self.jobs_sequence = 0
        self.checks_sequence = 0
        self.rounds_sequence = 0
        self.request_sequence = 0
        self.serving_sequence = 0

    def run_round(self) -> None:
        """One round: report the scenarios with new records, then those with new samples, then those whose jobs
        saved a checkpoint or ended, then those with new training requests or published routes, then those whose
        job checks have an answer. Last, wake the round loop when a recipe round's trial ran to its end. A round
        reads all the changes of the other queues, and one page of the job checks and one of the recipe rounds.

        A sequence advances only after its report returns, so a report that raises comes again next round.
        """
        self.changes.retry_owner_copies()
        loaded = {current.name: current for current in self.registry.loaded_scenarios()}
        for name in set(self.record_sequences) - set(loaded):
            self.record_sequences.pop(name)
        for name, current in loaded.items():
            newest = current.records.last_sequence(name)
            seen = self.record_sequences.get(name, 0)
            # Records can arrive after the load's selection and before this watcher's first observation.
            if newest > seen:
                self.changes.records_added(current)
            self.record_sequences[name] = newest
        while changed := self.queue.read_changes(SAMPLES_QUEUE, self.queue_sequence):
            # A selection that brought no new input gives the trainer's worker nothing to build.
            finished = sorted(
                {
                    item.scenario
                    for item in changed
                    if item.kind == RECORD_SELECTION_KIND
                    and item.state == "finished"
                    and (result := RECORD_SELECTION_KIND_CONTRACT.result_of(item)) is not None
                    and result.changed
                }
            )
            for scenario in finished:
                self.changes.wake_training(scenario)
            self.queue_sequence = changed[-1].changed_sequence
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
        if changed := self.queue.read_changes(RECIPE_ROUNDS_QUEUE, self.rounds_sequence, limit=ROUNDS_PER_READ):
            for item in changed:
                trial_result = RECIPE_ROUND_KIND_CONTRACT.result_of(item)
                # A failed trial wakes nothing: the next attempt waits for the loop's interval, so that a short outage
                # of the sandboxes does not use up every attempt of the round.
                if trial_result is not None and trial_result.error is None:
                    self.round_loop.wake()
            self.rounds_sequence = changed[-1].changed_sequence


__all__ = ["StoreChanges", "StoreChangesWatcher"]

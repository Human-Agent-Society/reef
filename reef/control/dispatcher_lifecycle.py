"""Scenario lifecycle, deletion, idle unload, archive pruning, and preload collaborator for ``Dispatcher``."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import AbstractContextManager
from threading import Lock
from typing import Any

from reef.control.candidates import ScenarioCandidates
from reef.control.recipe.round_store import scenario_recipe_runs
from reef.control.scenario.factory import ModelStart
from reef.control.scenario.registry import ScenarioLifecycle, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.training_errors import TrainingErrors
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.served_models import ServedModelsPublisher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import ScenarioCapacityFullError, ScenarioNotFoundError
from reef.execution.workers import ServiceSet
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordRetention

logger = logging.getLogger(__name__)

#: The seconds between two tries to preload the scenarios that found no free load slot.
PRELOAD_RETRY_SECONDS = 30.0


class DispatcherLifecycleHost(ABC):
    """Dispatcher attributes and hooks that ``DispatcherLifecycle`` requires.

    ``Dispatcher`` supplies every concrete attribute and hook below. Purpose: ``Dispatcher`` implements this contract for its collaborator.
    """

    registry: ScenarioRegistry
    services: ServiceSet
    queue: WorkQueue
    data_store: DataStore | None
    record_retention_lock: Lock
    candidates: ScenarioCandidates
    errors: TrainingErrors
    local_workers: LocalTrainingWorkers
    publisher: ServedModelsPublisher | None
    sweeper: EndedWorkSweeper | None
    idle_unload_check_seconds: float

    @abstractmethod
    def get_or_create_scenario(
        self, scenario: str, start: ModelStart | None = None, *, allow_implicit_creation: bool | None = None
    ) -> Scenario | None:
        raise NotImplementedError

    @abstractmethod
    def locked_scenario(
        self, scenario: str, *, wait_for_newest_commit: bool = True
    ) -> AbstractContextManager[Scenario]:
        raise NotImplementedError

    @abstractmethod
    def request_artifact_copy(self, scenario: str, *, artifact_ids: Sequence[str] | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def request_samples(self, current: Scenario, trigger: str) -> None:
        raise NotImplementedError


class DispatcherLifecycle(ScenarioLifecycle):
    """Scenario deletion, record archive pruning, lifecycle callbacks, idle unload, and preload."""

    def __init__(self, dispatcher: DispatcherLifecycleHost) -> None:
        self.dispatcher = dispatcher

    def prune_record_archives(self, retention: RecordRetention) -> int:
        """Apply deployment-wide retention to the record items of the data store (``RecordRetentionStore.prune``)
        without racing scenario file moves; return the number of record items that it deleted. One call is one
        sweep, and the dispatcher runs none itself."""
        with self.dispatcher.record_retention_lock:
            return (
                0
                if self.dispatcher.data_store is None
                else self.dispatcher.data_store.record_retention.prune(retention.max_bytes)
            )

    def delete_scenario(self, scenario: str) -> dict[str, Any]:
        """Mark a scenario deleted, drop it from this process, and leave the removal of its state to control's sweep.

        The method holds the scenario's lock, so no accept, load or commit runs meanwhile. An unknown scenario
        raises ``ScenarioNotFoundError``, and a repository backend that cannot archive a registration raises
        ``NotImplementedError``; both change nothing. Then it does these steps:

        - It adds the scenario's cleanup item to the ``scenario_deletes`` queue (``request_cleanup``).
        - It archives the scenario's registration in the artifact store. This is the mark: from it on, the scenario
          does not exist for any process. Its ID is never used again
          (``ArtifactBackend.has_archived_registration``), nothing loads it, and a training worker
          that takes one of its jobs, or stores for one, cancels the job and discards what it stored.
        - It adds the cleanup item again, unless a queued one covers it. A sweep of another control instance, at a
          lease takeover, can have ended the first item before the mark (``{"deleted": false}``); this one is not
          final, so every mark has a cleanup item.
        - In a control process, its ``served_models`` rows go, so the inference service answers it 404.
        - The loaded instance leaves the registry and closes, and the workers of this process drop the scenario.
        - It wakes control's sweep, which removes the rest: its jobs, its stored content, its storage, and the
          training service's directories (``DeletedScenarioCleanup``). A step that fails is tried again by the
          next sweep.

        The item goes before the mark, so a stop between them leaves a whole scenario, whose item the sweep ends.
        A stop after the mark leaves a deleted scenario whose item the sweep finishes. Return ``{"scenario",
        "archived"}``, where ``archived`` names the archive of the registration.
        """
        if "/" in scenario or scenario in ("", ".", ".."):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        with self.dispatcher.registry.lock_for(scenario):
            if not self.dispatcher.registry.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            self.dispatcher.registry.require_archivable()
            request_cleanup(self.dispatcher.queue, scenario)
            archived = self.dispatcher.registry.archive_registration(scenario)
            # A sweep of another control instance can have ended the first item, finding no mark yet: the mark
            # always gets a cleanup item that is not final.
            request_cleanup(self.dispatcher.queue, scenario)
            if self.dispatcher.publisher is not None:
                try:
                    # The inference service answers the scenario 404 at once; the sweep withdraws it again.
                    self.dispatcher.publisher.withdraw(scenario)
                except ControlLeaseConflictError:
                    logger.warning(
                        "scenario %r: this instance lost the control lease; the sweep withdraws it", scenario
                    )
            dropped = self.dispatcher.registry.remove(scenario)
            self.dispatcher.candidates.forget(scenario)
            self.dispatcher.local_workers.remove(scenario)
            self.dispatcher.errors.forget(scenario)
            if dropped is not None:
                dropped.close()
            self.dispatcher.local_workers.close_replaced_instances(scenario)
        self.dispatcher.registry.forget_lock(scenario)
        if self.dispatcher.sweeper is not None:
            self.dispatcher.sweeper.wake()
        return {"scenario": scenario, "archived": list(archived)}

    def scenario_loaded(self, instance: Scenario) -> None:
        """The registry calls this when it loads a scenario: its weight trainers resume their jobs and records.

        The scenario's items can wait untrained when it opens, and no record wakes a worker for them, so the
        workers wake when a trainer holds untrained samples.
        """
        if not self.dispatcher.services.runs_control:
            # Another process runs control: this one loaded the scenario only to make its samples.
            return
        self.scenario_committed(instance)
        self.dispatcher.local_workers.resume(instance)
        if any(component_trainer.trainer.holds_untrained_records() for component_trainer in instance.trainers):
            self.dispatcher.local_workers.wake(instance)

    def scenario_committed(self, instance: Scenario) -> None:
        """Write what ``instance`` serves now to ``served_models``, in the step of the commit that changed it, ask
        the data service to copy the scenario's artifacts to artifact items, queue a record selection that reads the
        commit, and finish the items of the requests that the commit consumed.

        The commit is durable already, so a failed write does not undo it: the publisher's next round writes the rows
        again, and the next commit asks again. The record selection reads job ends and train counts from the commits,
        and a stage can act on them without a new record, such as the next round of generated tasks.
        """
        try:
            if self.dispatcher.publisher is not None:
                self.dispatcher.publisher.publish(instance)
            self.dispatcher.request_artifact_copy(instance.name)
        except Exception:
            logger.exception(
                "scenario %r: the commit is durable, but its served models were not written", instance.name
            )
        try:
            self.dispatcher.request_samples(instance, "commit")
            instance.refresh_requests()
        except Exception:
            logger.exception(
                "scenario %r: the commit is durable, but no record selection was queued, or the requests of the "
                "commit were not finished",
                instance.name,
            )

    def at_newest_commit(self, current: Scenario) -> Scenario:
        """``current`` in a process that runs control. In any other process, the loaded instance of its scenario at
        its newest commit (``locked_scenario``), which can be a new instance. Call it without the scenario's lock."""
        if self.dispatcher.services.runs_control:
            return current
        with self.dispatcher.locked_scenario(current.name) as newest:
            return newest

    def scenario_reloaded(self, instance: Scenario) -> None:
        """A failure rebuilt ``instance``: queue a record selection again for the records after its progress. Its
        workers keep the failure until the samples come and the next cycle runs."""
        if self.dispatcher.services.runs_control:
            self.dispatcher.request_samples(instance, "reload")

    def close_replaced(self, instance: Scenario) -> None:
        """Close a reloaded scenario's old instance once no local cycle runs on it."""
        self.dispatcher.local_workers.close_replaced(instance)

    def scenario_is_idle(self, current: Scenario) -> bool:
        """Whether Reef can unload ``current`` with no loss of data and no stop of work.

        A scenario is idle when all of these are true:

        - Its storage is durable.
        - No request runs on it.
        - No trainer has records that it would still train on.
        - No trainer has a training job that runs.
        - No reload or close of an instance waits.
        - The round loop has no step to take on it (``ScenarioRecipeRuns.need_steps``): it steps loaded scenarios
          alone.

        A weight-training scenario is never idle, because only a delete
        releases its training component binding. The caller holds the lock and the
        cycle lock of the scenario, so no record or cycle starts meanwhile.
        """
        if current.training_component is not None or not current.store.durable:
            return False
        if current.operations.active_count() > 0:
            return False
        if self.dispatcher.local_workers.instance_change_pending(current.name):
            return False
        if scenario_recipe_runs(current).need_steps():
            return False
        return not any(
            component_trainer.trainer.job_running or component_trainer.trainer.holds_untrained_records()
            for component_trainer in current.trainers
        )

    def unload_if_idle(self, scenario: str) -> bool:
        """Unload ``scenario`` if it is idle, and return whether it was unloaded.

        Unload closes the loaded instance and stops its local workers. It is
        a delete without the archive: the storage, the repository
        registration and the settings stay, and the next request loads the
        scenario again. Counters in memory start again from zero. If another
        thread holds the lock or the cycle lock of the scenario, the scenario
        is busy, so this method never waits for them.
        """
        with self.dispatcher.registry.lock_for(scenario, blocking=False) as acquired:
            if not acquired:
                return False
            cycle_lock = self.dispatcher.local_workers.cycle_lock(scenario)
            if not cycle_lock.acquire(blocking=False):
                return False
            try:
                current = self.dispatcher.registry.get_optional(scenario)
                if current is None or not self.scenario_is_idle(current):
                    return False
                self.dispatcher.registry.unload(scenario)
                self.dispatcher.local_workers.remove(scenario)
                current.close()
            finally:
                cycle_lock.release()
            self.dispatcher.local_workers.close_replaced_instances(scenario)
        logger.info("unloaded idle scenario %r; its next request loads it again", scenario)
        return True

    def run_idle_unload(self, idle_seconds: float) -> None:
        """Until the dispatcher closes, unload each scenario that has no use for ``idle_seconds`` and is idle."""
        while not self.dispatcher.local_workers.closed.wait(
            min(idle_seconds, self.dispatcher.idle_unload_check_seconds)
        ):
            for name in self.dispatcher.registry.unused_since(time.monotonic() - idle_seconds):
                self.unload_if_idle(name)

    def preload_scenarios(self, scenarios: tuple[str, ...]) -> None:
        """Load each of ``scenarios`` and wake its workers, on the preload thread of a control process.

        A scenario that finds no free load slot, because every loaded scenario has work, is tried again every
        ``PRELOAD_RETRY_SECONDS`` until it loads, is deleted, or the dispatcher closes: its work, such as a recipe
        run, goes on without a request. At the limit, a load unloads only an idle scenario, so a retry stops no work.
        Any other failure is logged and stored as the scenario's preload error
        (``ScenarioRegistry.record_preload_error``). The training status shows it in its own field, because a
        scenario that does not load at start is a different failure from a training step that does not commit.
        """
        pending = scenarios
        retry = False
        while pending:
            deferred: list[str] = []
            for scenario in pending:
                try:
                    # A retry loads a scenario that still exists; it never creates one that a person deleted since.
                    current = self.dispatcher.get_or_create_scenario(
                        scenario, allow_implicit_creation=False if retry else None
                    )
                    if current is not None:
                        # Rows that the last run did not read train now, before the next record arrives.
                        self.dispatcher.local_workers.wake(current)
                except ScenarioCapacityFullError:
                    if not retry:
                        logger.info(
                            "scenario %r is not preloaded yet: the service holds its limit of loaded scenarios",
                            scenario,
                        )
                    deferred.append(scenario)
                except Exception as exc:
                    logger.exception("failed to preload scenario %r", scenario)
                    self.dispatcher.registry.record_preload_error(scenario, f"{type(exc).__name__}: {exc}")
            if not deferred or self.dispatcher.local_workers.closed.wait(PRELOAD_RETRY_SECONDS):
                return
            pending = tuple(deferred)
            retry = True

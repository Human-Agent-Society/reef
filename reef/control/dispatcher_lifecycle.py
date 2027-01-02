"""Scenario lifecycle, deletion, idle unload, archive pruning, and preload collaborator for ``Dispatcher``."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from threading import Event, Lock
from typing import Any

from reef.control.candidates import ScenarioCandidates
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.admission import ScenarioAdmission
from reef.control.scenario.factory import ScenarioFactory
from reef.control.scenario.registration import ItemStart, ModelStart
from reef.control.scenario.registry import ScenarioLifecycle, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.training_errors import TrainingErrors
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher
from reef.control.workers.store_changes import ScenarioWork
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.errors import ScenarioCapacityFullError, ScenarioNotFoundError
from reef.storage.coordination.served_models import ControlLeaseConflictError, ServedModels
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordRetention

logger = logging.getLogger(__name__)

#: The seconds between two tries to preload the scenarios that found no free load slot.
PRELOAD_RETRY_SECONDS = 30.0


@contextmanager
def maintenance_step(scenario: str, failure: str) -> Iterator[None]:
    """Isolate failures of independently retried work from other scenarios and completed commits."""
    try:
        yield
    except Exception:
        logger.exception("scenario %r: %s", scenario, failure)


class DispatcherLifecycle(ScenarioLifecycle, ControlInstance):
    """Own scenario loading, replacement, deletion and training workers for one process.

    Service assembly builds this service as the lifecycle listener of its ScenarioRegistry (registry).
    The registry uses the supplied scenario factory, admission policy, implicit creation setting, deployment queue
    and work retention.
    ScenarioAccess (access) and LocalTrainingWorkers (local_workers) use this registry. The workers
    start held and report to TrainingErrors (errors). ScenarioCandidates (candidates) and ScenarioWork (work) share
    access and the optional data store. Candidates also read the routes in served_models. Work also uses local_workers and the deployment queue.

    The record_retention_lock serializes archive pruning with deletion. The ServedModelsPublisher
    (publisher) and EndedWorkSweeper (sweeper) start as None. Assembly assigns each available
    service when assembling control. A control process also holds its round_loop. Loss of the control lease
    sets lease_lost permanently and stops the local workers and any round loop.
    """

    def __init__(
        self,
        factory: ScenarioFactory,
        *,
        queue: WorkQueue,
        served_models: ServedModels,
        data_store: DataStore | None,
        admission: ScenarioAdmission | None,
        allow_implicit_creation: bool,
        work_retention_seconds: float,
        runs_control: bool,
    ) -> None:
        self.registry = ScenarioRegistry(
            factory,
            lifecycle=self,
            queue=queue,
            work_retention_seconds=work_retention_seconds,
            allow_implicit_creation=allow_implicit_creation,
            admission=admission,
        )
        self.access = ScenarioAccess(self.registry, runs_control=runs_control)
        self.candidates = ScenarioCandidates(self.access, data_store, served_models)
        self.errors = TrainingErrors()
        self.local_workers = LocalTrainingWorkers(self.registry, self.errors, held=True)
        self.work = ScenarioWork(self.access, queue, self.local_workers, data_store)
        self.record_retention_lock = Lock()
        self.publisher: ServedModelsPublisher | None = None
        self.sweeper: EndedWorkSweeper | None = None

        self.lease_lost = Event()
        self.round_loop: RoundLoop | None = None
        self.preload_lock = Lock()
        self.preload_pending: deque[str] = deque()
        self.preload_pending_set: set[str] = set()
        self.preload_deferred_set: set[str] = set()
        self.preload_priority: deque[str] = deque()
        self.preload_priority_set: set[str] = set()
        self.preload_in_flight: str | None = None

    def control_lease_lost(self) -> None:
        """Another control instance took the lease: no local cycle of this instance runs or commits any more, and
        ``lease_lost`` is set for the process that owns the dispatcher."""
        self.lease_lost.set()
        self.local_workers.stop()
        if self.round_loop is not None:
            self.round_loop.begin_stop()

    def prune_record_archives(self, retention: RecordRetention) -> int:
        """Apply deployment-wide retention to the record items of the data store (``RecordRetentionStore.prune``)
        without racing scenario file moves; return the number of record items that it deleted. One call is one
        sweep, and the dispatcher runs none itself."""
        with self.record_retention_lock:
            return (
                0 if self.work.data_store is None else self.work.data_store.record_retention.prune(retention.max_bytes)
            )

    def create_scenario(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None = None,
        *,
        serves: bool = True,
        owner: str | None = None,
        activation: Mapping[str, object] | None = None,
    ) -> tuple[Scenario, bool]:
        """The scenario ``scenario``, and True exactly when this call created it.

        A new scenario's root snapshot holds the artifact item ``start``, or the default start, of the model
        of a ``ModelStart``, when ``start`` is no item (``ScenarioFactory.load_or_create``); an existing scenario
        ignores ``start``. A new
        scenario serves its start when ``serves`` is true, and nothing when it is false, until ``ScenarioServing.set_served``
        changes that; an existing scenario ignores ``serves``. A new scenario
        has the owner ``owner``, checked under the lock (``ScenarioRegistry.check_owner_change``), and the activation
        rule ``activation``, which the caller checks first (``DispatcherSettings.creation_activation``). The check
        and the creation hold the scenario's lock, so of several calls for one new name only one gets True. Raise as
        ``ScenarioRegistry.get_or_create`` does when the creation is refused, and ``ValueError`` when the item's layout or
        admission check refuses it; no scenario is registered then.
        """
        with self.registry.lock_for(scenario):
            created = not self.registry.directory.has(scenario)
            current = self.registry.get_or_create(
                scenario,
                start,
                allow_implicit_creation=True,
                serves=serves,
                owner=owner,
                activation=activation,
            )
        if current is None:
            raise RuntimeError("scenario creation returned no scenario")
        return current, created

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
        - It wakes control's sweep, which removes the rest: its jobs and trials, its stored content, its storage, and the
          training service's directories (``DeletedScenarioCleanup``). A step that fails is tried again by the
          next sweep.

        The item goes before the mark, so a stop between them leaves a whole scenario, whose item the sweep ends.
        Every process also relies on that order to learn of the mark (``ScenarioRegistry.was_deleted``).
        A stop after the mark leaves a deleted scenario whose item the sweep finishes. Return ``{"scenario",
        "archived"}``, where ``archived`` names the archive of the registration.
        """
        if "/" in scenario or scenario in ("", ".", ".."):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        with ExitStack() as after_unlock, self.registry.lock_for(scenario):
            if not self.registry.directory.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            self.registry.require_archivable()
            request_cleanup(self.work.queue, scenario)
            archived = self.registry.archive_registration(scenario)
            # Once archived, local cleanup must also run if the queue or publisher fails.
            if self.sweeper is not None:
                after_unlock.callback(self.sweeper.wake)
            after_unlock.callback(self.registry.forget_lock, scenario)
            try:
                # A sweep of another control instance can have ended the first item, finding no mark yet: the mark
                # always gets a cleanup item that is not final.
                request_cleanup(self.work.queue, scenario)
                if self.publisher is not None:
                    try:
                        # The inference service answers the scenario 404 at once; the sweep withdraws it again.
                        self.publisher.withdraw(scenario)
                    except ControlLeaseConflictError:
                        logger.warning(
                            "scenario %r: this instance lost the control lease; the sweep withdraws it", scenario
                        )
            finally:
                dropped = self.registry.remove(scenario)
                self.candidates.forget(scenario)
                self.local_workers.remove(scenario)
                self.errors.forget(scenario)
                if dropped is not None:
                    dropped.close()
                self.local_workers.close_replaced_instances(scenario)
        return {"scenario": scenario, "archived": list(archived)}

    def scenario_loaded(self, instance: Scenario) -> None:
        """Wake trainers for unfinished jobs and waiting requests when control loads a scenario."""
        if not self.access.runs_control:
            return
        self.publish_routes(instance)
        self.work.copy_for_owner(instance.name, just_loaded=True)
        self.local_workers.wake(instance)

    def scenario_committed(self, instance: Scenario, *, publish_served: bool = True) -> None:
        """Write what ``instance`` serves now to ``served_models`` when ``publish_served`` is true, ask the data
        service to copy the scenario's artifacts to artifact items, and finish the items of the requests that the
        commit consumed.

        Pass ``publish_served=False`` when the caller already published the serving request under the same scenario lock.
        The commit is durable already, so a failed write does not undo it: the publisher's next round writes the rows
        again, and the next commit asks again.
        """
        self.publish_routes(instance, publish_served=publish_served)
        with maintenance_step(instance.name, "could not request the committed artifacts"):
            self.work.request_artifact_copy(instance.name)

    def publish_routes(self, instance: Scenario, *, publish_served: bool = True) -> None:
        """Publish routes when ``publish_served`` is true, and refresh the training requests of ``instance``."""
        if publish_served and self.publisher is not None:
            with maintenance_step(instance.name, "the commit is durable, but its served models were not written"):
                self.publisher.publish(instance)
        with maintenance_step(
            instance.name, "the commit is durable, but the requests of the commit were not finished"
        ):
            instance.refresh_requests()

    def close_replaced(self, instance: Scenario) -> None:
        """Close a reloaded scenario's old instance once no local cycle runs on it."""
        self.local_workers.close_replaced(instance)

    def scenario_is_idle(self, current: Scenario) -> bool:
        """Whether Reef can unload ``current`` with no loss of data and no stop of work.

        A scenario is idle when all of these are true:

        - Its storage is durable.
        - No request runs on it.
        - No trainer has a training request or a commit that waits.
        - No trainer has a training job that runs.
        - The training request queue holds no request that a trainer of it must still take
          (``Scenario.pending_requests``). A worker moves a request from the queue to its trainer some time after the
          client got its answer, and the wake of an unloaded scenario does nothing.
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
        if self.local_workers.instance_change_pending(current.name):
            return False
        if scenario_recipe_runs(current).need_steps():
            return False
        trainers = [component_trainer.trainer for component_trainer in current.trainers]
        if any(trainer.job_running or trainer.holds_waiting_work() for trainer in trainers):
            return False
        # Without a trainer that trains, nothing takes a queued request, so it holds no scenario.
        return not (any(trainer.trains for trainer in trainers) and current.pending_requests())

    def unload_if_idle(self, scenario: str) -> bool:
        """Unload ``scenario`` if it is idle, and return whether it was unloaded.

        Unload closes the loaded instance and stops its local workers. It is
        a delete without the archive: the storage, the repository
        registration and the settings stay, and the next request loads the
        scenario again. Counters in memory start again from zero. If another
        thread holds the lock or the cycle lock of the scenario, the scenario
        is busy, so this method never waits for them.
        """
        with self.registry.lock_for(scenario, blocking=False) as acquired:
            if not acquired:
                return False
            cycle_lock = self.local_workers.cycle_lock(scenario)
            if not cycle_lock.acquire(blocking=False):
                return False
            try:
                current = self.registry.get_optional(scenario)
                if current is None or not self.scenario_is_idle(current):
                    return False
                self.registry.unload(scenario)
                self.local_workers.remove(scenario)
                current.close()
            finally:
                cycle_lock.release()
            self.local_workers.close_replaced_instances(scenario)
        logger.info("unloaded idle scenario %r; its next request loads it again", scenario)
        return True

    def run_idle_unload(self, idle_seconds: float, check_seconds: float) -> None:
        """Until the dispatcher closes, unload each scenario that has no use for ``idle_seconds`` and is idle."""
        while not self.local_workers.closed.wait(min(idle_seconds, check_seconds)):
            for name in self.registry.unused_since(time.monotonic() - idle_seconds):
                with maintenance_step(name, "could not unload idle scenario"):
                    self.unload_if_idle(name)

    def prioritize_preload(self, scenario: str) -> None:
        """Move ``scenario`` ahead of remaining queued preload entries when it has not finished loading yet."""
        with self.preload_lock:
            if (
                scenario in self.preload_pending_set
                or scenario in self.preload_deferred_set
                or scenario == self.preload_in_flight
            ) and scenario not in self.preload_priority_set:
                self.preload_priority.append(scenario)
                self.preload_priority_set.add(scenario)

    def next_preload_scenario(self) -> str | None:
        """Pop the next scenario to preload, preferring scenarios requested while startup is in flight."""
        with self.preload_lock:
            kept_priority: deque[str] = deque()
            while self.preload_priority:
                scenario = self.preload_priority.popleft()
                if scenario in self.preload_pending_set:
                    self.preload_priority_set.discard(scenario)
                    self.preload_pending_set.discard(scenario)
                    self.preload_priority.extendleft(reversed(kept_priority))
                    self.preload_in_flight = scenario
                    return scenario
                if scenario in self.preload_deferred_set:
                    kept_priority.append(scenario)
                else:
                    self.preload_priority_set.discard(scenario)
            self.preload_priority = kept_priority
            while self.preload_pending:
                scenario = self.preload_pending.popleft()
                if scenario in self.preload_pending_set:
                    self.preload_pending_set.discard(scenario)
                    self.preload_in_flight = scenario
                    return scenario
            self.preload_in_flight = None
            return None

    def preload_scenarios(self, scenarios: tuple[str, ...]) -> None:
        """Load each of ``scenarios`` and wake its workers, on the preload thread of a control process.

        Scenarios requested through ``prioritize_preload`` while preload is running or waiting to retry move ahead
        of the remaining background queue. Loading stops promptly once ``local_workers.closed`` is set. A scenario
        that does not load is tried again every ``PRELOAD_RETRY_SECONDS`` until it loads, is deleted, or the
        dispatcher closes: its work, such as a queued training request or a recipe run, goes on without a request of
        a client. A scenario that finds no free load slot waits for one: at the limit, a load unloads only an idle
        scenario, so a retry stops no work.
        Any other failure, such as a lost database connection, is stored as the scenario's preload error until the
        scenario loads (``ScenarioRegistry.record_preload_error``), and logged when it changes. The training status
        shows it in its own field, because a scenario that does not load at start is a different failure from a
        training step that does not commit.
        """
        pending = tuple(dict.fromkeys(scenarios))
        retry = False
        try:
            while pending:
                if self.local_workers.closed.is_set():
                    return
                with self.preload_lock:
                    self.preload_pending = deque(pending)
                    self.preload_pending_set = set(pending)
                    self.preload_deferred_set.clear()
                    kept_priority = [name for name in self.preload_priority if name in self.preload_pending_set]
                    self.preload_priority = deque(kept_priority)
                    self.preload_priority_set = set(kept_priority)
                deferred: list[str] = []
                while not self.local_workers.closed.is_set():
                    scenario = self.next_preload_scenario()
                    if scenario is None:
                        break
                    deferred_current = False
                    try:
                        # A retry loads a scenario that still exists; it never creates one that a person deleted since.
                        current = self.registry.get_or_create(
                            scenario, allow_implicit_creation=False if retry else None
                        )
                        if current is not None:
                            # The requests that the last run did not finish train now.
                            self.local_workers.wake(current)
                        self.registry.forget_preload_error(scenario)
                    except ScenarioCapacityFullError:
                        deferred_current = True
                        if not retry:
                            logger.info(
                                "scenario %r is not preloaded yet: the service holds its limit of loaded scenarios",
                                scenario,
                            )
                    except Exception as exc:
                        deferred_current = True
                        if self.registry.record_preload_error(scenario, f"{type(exc).__name__}: {exc}"):
                            logger.exception(
                                "failed to preload scenario %r, next try in %s s", scenario, PRELOAD_RETRY_SECONDS
                            )
                    finally:
                        with self.preload_lock:
                            if self.preload_in_flight == scenario:
                                self.preload_in_flight = None
                            if deferred_current:
                                deferred.append(scenario)
                                self.preload_deferred_set.add(scenario)
                            elif scenario in self.preload_priority_set:
                                self.preload_priority_set.discard(scenario)
                                self.preload_priority = deque(
                                    name for name in self.preload_priority if name != scenario
                                )
                if not deferred:
                    return
                with self.preload_lock:
                    self.preload_pending = deque(deferred)
                    self.preload_pending_set = set(deferred)
                    self.preload_deferred_set.clear()
                    kept_priority = [name for name in self.preload_priority if name in self.preload_pending_set]
                    self.preload_priority = deque(kept_priority)
                    self.preload_priority_set = set(kept_priority)
                if self.local_workers.closed.wait(PRELOAD_RETRY_SECONDS):
                    return
                pending = tuple(deferred)
                retry = True
        finally:
            with self.preload_lock:
                self.preload_pending.clear()
                self.preload_pending_set.clear()
                self.preload_deferred_set.clear()
                self.preload_priority.clear()
                self.preload_priority_set.clear()
                self.preload_in_flight = None

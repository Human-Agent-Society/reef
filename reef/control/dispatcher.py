"""The dispatcher: the process-wide owner of every scenario and its training workers."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.repository import EnumerableRepositoryBackendFactory, RepositoryBackendFactory
from reef.artifact.sources import SourceFiles
from reef.control import ingest
from reef.control.scenario.admission import ScenarioAdmission
from reef.control.scenario.committer import ComponentArtifact
from reef.control.scenario.factory import ItemStart
from reef.control.scenario.live_objects import LiveObjects, RecipeChecks, check_recipe_objects, close_runtimes
from reef.control.scenario.registry import CommitFollower, InstanceState, ScenarioLifecycle, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.status import TrainingStatus
from reef.control.training_errors import TrainingErrors
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.samples import LocalSampleProducers
from reef.control.workers.scenario_deletes import DeletedScenarioCleanup, DeletedScenarioFollower, request_cleanup
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher, take_control_lease
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.artifact_selection import ArtifactSelection
from reef.core.errors import ReefError, ScenarioCapacityFullError, ScenarioNotFoundError
from reef.core.evaluation import EvaluationCall, EvaluationTrajectory
from reef.core.job_data import SAMPLE_KINDS, TaskSample
from reef.core.records_types import AgentRecord, RequestType
from reef.core.served_models import CACHE_SECONDS
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import ItemIdentity
from reef.core.trajectory.atif import has_image_content
from reef.core.values import deep_merge
from reef.evaluation.service.artifact_endpoint import CandidateArtifacts
from reef.execution.workers import SERVICE_NAMES, ServiceSet, ServiceWorkers
from reef.inference.interfaces import InferenceRuntime
from reef.observability import ExperimentTracker, NullExperimentTracker
from reef.recipe.base import Recipe
from reef.recipe.deployment import refuses_images
from reef.samples.service import SamplesWorker, request_selection
from reef.storage.coordination.control_lease import ControlLeaseState
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.artifact_items import request_artifact_copy
from reef.storage.data.store import DataStore, MemoryDataStore, ScenarioArchivedError, check_owner
from reef.storage.data.sync import ScenarioUses
from reef.storage.data.tasks import LocalTaskFileStore
from reef.storage.scenario.record_items import evaluation_call_item, evaluation_trajectory_item
from reef.storage.scenario.records import RecordRetention
from reef.storage.scenario.samples import ListedSample, StoredSample
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage
from reef.train.manager import (
    MANAGER_REQUEST_PREFIX,
    MANAGER_SESSION,
    Cancel,
    ManagedJob,
    ManagerAction,
    ManagerView,
    Train,
    TrainFrom,
    TrainingManager,
)
from reef.train.service.messages import JobRequestSummary
from reef.train.service.worker import (
    JobExperimentRecorder,
    JobQueueComponent,
    TrainingCheckWorker,
    TrainingJobWorker,
    cancel_request_jobs,
    cancel_scenario_job,
    unended_jobs,
)
from reef.train.training_requests import RequestCancel, TrainingRequestQueue

logger = logging.getLogger(__name__)


@dataclass
class BackgroundThreads:
    """The dispatcher's own threads besides the local workers."""

    preload_thread: Thread | None = None
    metrics_thread: Thread | None = None
    idle_unload_thread: Thread | None = None


def managed_request(request: JobRequestSummary | None) -> bool:
    """Whether ``request``, the request of a job or None, is one that a training manager filed."""
    return request is not None and request.id.startswith(MANAGER_REQUEST_PREFIX)


class Dispatcher(
    ScenarioLifecycle, StoreChanges, ControlInstance, ItemSync, CandidateArtifacts, ScenarioUses, ManagedTraining
):
    """Coordinate scenario creation, inference state, training, and model commits.

    A process trains the weights of one scenario on the deployment's
    training component. It trains more than one only when the serving
    runtime serves each scenario its own weights
    (``shared_by_training_scenarios``). :class:`ScenarioRegistry` refuses any
    other weight-training scenario. Each trainer that trains runs on its own
    worker thread (:class:`LocalTrainingWorkers`).
    The dispatcher owns the runtime and the job components of its ``live`` objects and closes them after all
    scenarios.
    It unloads an idle scenario (see :meth:`scenario_is_idle`) after
    ``scenario_idle_unload_seconds``. It also unloads one when scenario
    admission needs a load slot.
    """

    operational_metrics_interval_seconds: float = 10.0
    # The longest time between two checks for scenarios that are idle for long enough to unload.
    idle_unload_check_seconds: float = 30.0

    def __init__(
        self,
        recipe: Recipe,
        backend_factory: RepositoryBackendFactory,
        *,
        live: LiveObjects | None = None,
        local_artifact_dir: Path | None = None,
        allow_implicit_creation: bool = True,
        experiment_tracker: ExperimentTracker | None = None,
        scenario_storage: ScenarioStorage,
        record_storage: ScenarioStorage | None = None,
        hold_local_cycles: bool = False,
        scenario_idle_unload_seconds: float | None = None,
        scenario_admission: ScenarioAdmission | None = None,
        coordination: Coordination,
        control_lease: ControlLeaseState | None = None,
        workers: ServiceWorkers | None = None,
        components: frozenset[str] = frozenset(SERVICE_NAMES),
        work_retention_seconds: float = 7 * 24 * 3600.0,
        training_max_jobs: int = 1,
        training_manager: TrainingManager | None = None,
    ) -> None:
        """``live``: the runtime, the job components, the data store and the served endpoint that this process
        built for ``recipe`` (``LiveObjects``); None is a process with none of them, which fits a recipe that only
        reads records. The dispatcher owns them. Raise ``RecipeConfigError`` when ``recipe`` needs an object that
        ``live`` does not have (``check_recipe_objects``).

        ``hold_local_cycles``: run no local cycle until :meth:`open_local_cycles`.
        Use it when the recipe calls this same service. The service does not
        answer while the dispatcher starts.

        ``scenario_idle_unload_seconds``: unload a scenario that is idle for
        this time. With ``None``, every scenario stays loaded.

        ``scenario_admission``: decides whether a scenario is created or
        loaded. The default admits all scenarios.

        ``record_storage``: the scenario storage that the work outside a loaded scenario uses, such as the inference
        path that appends records and the data service that copies them. It is ``scenario_storage`` without what a
        scenario's session does when it opens (the data sync); None means ``scenario_storage``.

        ``control_lease``: the control lease of this instance, when it runs control. A standby waits for it before
        it builds the dispatcher (``wait_for_control_lease``); None takes the lease now, and raises ``ReefError``
        when another instance holds it. When another instance takes the lease, the local cycles stop and
        ``lease_lost`` is set: the process that owns the dispatcher ends, so that its supervisor starts it again as a
        standby.

        ``coordination`` and ``workers``: the coordination store and the background workers of the services
        that this process runs. A process that runs every service and keeps no state across restarts, such as an
        embedded dispatcher, gives it ``reef.storage.sql.coordination.store.memory_coordination()``.

        The data store keeps the data directory of each training job (``reef.storage.data.job_data``): control writes
        it, and the training service opens it. Without a data store, a ``MemoryDataStore`` keeps them.
        The constructor starts the workers; ``close`` stops them first and closes the store last. Control deletes
        the work items that ended more than ``work_retention_seconds`` ago, and cleans up the deleted scenarios
        (``EndedWorkSweeper``).

        Each training backend whose facts ``live`` holds gets its jobs through the jobs queue: the dispatcher gives
        the trainers a ``JobQueueComponent`` of the facts. ``live`` holds a backend's component only in a process
        that runs ``training``; the dispatcher then runs a ``TrainingJobWorker`` and a ``TrainingCheckWorker`` on
        it, and nothing else reads the component. ``self.live`` is the value that the trainers see: the jobs
        queue's views, and the store of the job data directories. A process that runs every service takes the same
        path as control of a split deployment.

        ``components``: the services that this process runs (``SERVICE_NAMES``). With ``control``, the
        constructor first waits for the control lease, while another control instance holds it; then the
        dispatcher queues serving requests, watches the shared store, and runs the trainers' local workers, which
        add the training jobs. With ``samples``, it runs the samples worker; without ``control``, that worker loads
        each scenario on demand and leaves the jobs to control.

        ``live.data_store``: the deployment's data store (RFC #1028). Each scenario's records are record items in it
        (``ItemRecordStore``). Control runs the ``data_sync`` items that the data service adds after its writes
        (``DataSyncWorker``). The dispatcher closes it before the scenario storage,
        which owns the task file store that the data store shares.
        """
        if scenario_idle_unload_seconds is not None and scenario_idle_unload_seconds <= 0:
            raise ValueError("scenario_idle_unload_seconds must be positive")
        #: The deployment's coordination store: ``served_models``, the work queues and the control lease.
        self.coordination = coordination
        #: The background workers of the services that this process runs; the dispatcher stops them first.
        self.workers = workers if workers is not None else ServiceWorkers()
        #: The services that this process runs. Control runs the trainers' local workers, ``served_models`` and
        #: the store watcher.
        self.services = ServiceSet.of(components)
        #: The work queue of the samples, jobs and evaluations queues.
        self.queue = coordination.work_queue
        self.work_retention_seconds = work_retention_seconds
        # Every job component's jobs go through the jobs queue: the weight trainer's and a harness's alike. The
        # training service runs one worker for each of them.
        #: The store of the job data directories of the training jobs.
        live = LiveObjects() if live is None else live
        check_recipe_objects(recipe, live)
        data_store = live.data_store
        self.job_directory_store: DataStore = (
            MemoryDataStore(LocalTaskFileStore()) if data_store is None else data_store
        )
        #: The components that the process built. Its training workers run their jobs and close them; a process
        #: that runs no training service should hold none, and the dispatcher closes those that it holds.
        self.job_components = live.job_components()
        if self.services.runs_training:
            for component in self.job_components:
                self.workers.add(
                    TrainingJobWorker(
                        component,
                        self.queue,
                        self.job_directory_store,
                        backend_factory,
                        checks=RecipeChecks(recipe),
                        worker_id=instance_id(f"training-{component.name}"),
                        local_artifact_dir=local_artifact_dir,
                        slots=training_max_jobs,
                    )
                )
                self.workers.add(
                    TrainingCheckWorker(
                        component,
                        self.queue,
                        self.job_directory_store,
                        backend_factory,
                        worker_id=instance_id(f"training-check-{component.name}"),
                        local_artifact_dir=local_artifact_dir,
                    )
                )
        #: The deployment's recipe: configuration only.
        self.recipe = recipe
        #: The live objects as the trainers see them: each component is the jobs queue's view of the backend whose
        #: facts the process holds, and the data store is the store of the job data directories.
        self.live = replace(
            live,
            training_component=(
                None if live.training_facts is None else JobQueueComponent(live.training_facts, self.queue)
            ),
            harness_component=(
                None if live.harness_facts is None else JobQueueComponent(live.harness_facts, self.queue)
            ),
            data_store=self.job_directory_store,
        )
        self.storage = scenario_storage
        self.record_storage = scenario_storage if record_storage is None else record_storage
        self.data_store = data_store
        self.record_retention_lock = Lock()
        #: The data store, owner and generation of each scenario with a set owner whose evaluation data this process
        #: keeps (``evaluation_data``); an archive of the scenario, or a create that its generation refused, drops it.
        self.evaluation_data_known: dict[str, tuple[DataStore, str, str]] = {}
        self.evaluation_data_lock = Lock()
        tracker = experiment_tracker if experiment_tracker is not None else NullExperimentTracker()
        if self.live.job_components() and not isinstance(tracker, NullExperimentTracker):
            # Control's tracker also writes each training job's run into the job's item, for the job listing.
            tracker = JobExperimentRecorder(tracker, self.queue)
        self.experiment_tracker = tracker
        #: Opens the artifact store of a scenario.
        self.backend_factory = backend_factory
        self.registry = ScenarioRegistry(
            recipe,
            backend_factory,
            live=self.live,
            local_artifact_dir=local_artifact_dir,
            scenario_storage=scenario_storage,
            allow_implicit_creation=allow_implicit_creation,
            experiment_tracker=self.experiment_tracker,
            admission=scenario_admission,
            lifecycle=self,
            served_models=coordination.served_models,
            training_requests=TrainingRequestQueue(self.queue),
        )
        #: The loads of newer scenario instances, in a process that does not run control (``locked_scenario``).
        self.commit_follower = CommitFollower(self.registry)
        self.errors = TrainingErrors()
        self.background_threads = BackgroundThreads()
        # With a training manager, a trainer in ``auto`` mode starts no job by Reef's own rule.
        self.local_workers = LocalTrainingWorkers(
            self.registry, self.errors, held=hold_local_cycles, automatic_jobs=training_manager is None
        )
        #: The writer of serving requests, when this process runs control.
        self.publisher: ServedModelsPublisher | None = None
        #: The sweep of ended work and deleted scenarios, when this process runs control.
        self.sweeper: EndedWorkSweeper | None = None
        #: Set when another control instance took the lease (``control_lease_lost``).
        self.lease_lost = Event()
        if self.services.runs_control:
            lease = (
                take_control_lease(coordination.control_lease, instance_id("control"))
                if control_lease is None
                else control_lease
            )
            runtime = self.live.runtime
            request_timeout_seconds = 300.0 if runtime is None else runtime.inference_timeout_s
            publisher = ServedModelsPublisher(
                self.registry,
                coordination,
                self,
                lease,
                instance_id=lease.instance_id,
                stop_delay_seconds=CACHE_SECONDS + request_timeout_seconds,
            )
            self.workers.add(publisher)
            self.publisher = publisher
            # The publisher extends the lease; it starts now, so a slow start-up does not let the lease expire.
            publisher.start()
            self.workers.add(StoreChangesWatcher(self.registry, coordination.work_queue, self))
            # Control runs each scenario's recipe: its samples worker makes the samples of the record selections.
            self.workers.add(
                SamplesWorker(
                    self.queue,
                    LocalSampleProducers(self.registry, self.local_workers),
                    worker_id=instance_id("samples"),
                )
            )
            deletions = DeletedScenarioCleanup(
                coordination.work_queue,
                self.registry,
                backend_factory,
                publisher=publisher,
                job_components=self.live.job_components(),
                record_retention_lock=self.record_retention_lock,
                worker_id=instance_id("scenario-cleanup"),
            )
            self.sweeper = EndedWorkSweeper(
                coordination.work_queue,
                backend_factory,
                retention_seconds=work_retention_seconds,
                deletions=deletions,
            )
            self.workers.add(self.sweeper)
            if training_manager is not None:
                self.workers.add(TrainingManagerWorker(training_manager, self))
            if data_store is not None:
                self.workers.add(DataSyncWorker(coordination.work_queue, self, worker_id=instance_id("data-sync")))
        else:
            # Another process runs control: this one drops what it keeps of each scenario that a delete marked.
            self.workers.add(DeletedScenarioFollower(coordination.work_queue, self.registry))
        if self.services.runs_inference and self.live.runtime is not None and self.live.runtime.serves_requests:
            self.workers.add(
                ServingWorker(
                    recipe,
                    self.live,
                    backend_factory,
                    coordination,
                    worker_id=instance_id("inference-startup"),
                    local_artifact_dir=local_artifact_dir,
                )
            )
        self.training_status = TrainingStatus(recipe, self.live, self.registry, self.errors)
        if self.services.runs_control and isinstance(backend_factory, EnumerableRepositoryBackendFactory):
            self.background_threads.preload_thread = Thread(
                target=self.preload_scenarios,
                args=(backend_factory.list_registrations(),),
                name="reef-preload",
                daemon=True,
            )
            self.background_threads.preload_thread.start()
        if self.experiment_tracker.operational_metrics_enabled:
            self.background_threads.metrics_thread = Thread(
                target=self.run_operational_metrics,
                name="reef-operational-metrics",
                daemon=True,
            )
            self.background_threads.metrics_thread.start()
        if scenario_idle_unload_seconds is not None:
            self.background_threads.idle_unload_thread = Thread(
                target=self.run_idle_unload,
                args=(scenario_idle_unload_seconds,),
                name="reef-idle-unload",
                daemon=True,
            )
            self.background_threads.idle_unload_thread.start()
        self.workers.start()

    # -- Scenario API (delegates to registry) ----------------------------

    def has_scenario(self, scenario: str) -> bool:
        return self.registry.has(scenario)

    def get_or_create_scenario(self, scenario: str, *, allow_implicit_creation: bool | None = None) -> Scenario | None:
        return self.registry.get_or_create(scenario, allow_implicit_creation=allow_implicit_creation)

    def create_scenario(
        self, scenario: str, start: ItemStart | None = None, *, serves: bool = True
    ) -> tuple[Scenario, bool]:
        """The scenario ``scenario``, and True exactly when this call created it.

        A new scenario's root snapshot holds the artifact item ``start``, or the recipe's default start when
        ``start`` is ``None`` (``ScenarioFactory.load_or_create``); an existing scenario ignores ``start``. A new
        scenario serves its start when ``serves`` is true, and nothing when it is false, until ``set_served``
        changes that; an existing scenario ignores ``serves``. The check
        and the creation hold the scenario's lock, so of several calls for one new name only one gets True. Raise as
        ``get_or_create_scenario`` does when the creation is refused, and ``ValueError`` when the item's layout or
        admission check refuses it; no scenario is registered then.
        """
        with self.registry.lock_for(scenario):
            created = not self.registry.has(scenario)
            current = self.registry.get_or_create(scenario, start, allow_implicit_creation=True, serves=serves)
        if current is None:
            raise RuntimeError("scenario creation returned no scenario")
        return current, created

    def set_training_mode(self, scenario: str, training_mode: str) -> dict[str, Any]:
        with self.registry.lock_for(scenario):
            current = self.registry.set_training_mode(scenario, training_mode)
            self.local_workers.wake(current)
            return {"scenario": scenario, "training_mode": current.training_mode}

    def list_scenarios(self) -> tuple[dict[str, Any], ...]:
        return self.registry.list()

    def prune_record_archives(self, retention: RecordRetention) -> int:
        """Apply deployment-wide retention to the record items of the data store (``DataStore.prune_records``)
        without racing scenario file moves; return the number of record items that it deleted. One call is one
        sweep, and the dispatcher runs none itself."""
        with self.record_retention_lock:
            return 0 if self.data_store is None else self.data_store.prune_records(retention.max_bytes)

    def delete_scenario(self, scenario: str) -> dict[str, Any]:
        """Mark a scenario deleted, drop it from this process, and leave the removal of its state to control's sweep.

        The method holds the scenario's lock, so no accept, load or commit runs meanwhile. An unknown scenario
        raises ``ScenarioNotFoundError``, and a repository backend that cannot archive a registration raises
        ``NotImplementedError``; both change nothing. Then it does these steps:

        - It adds the scenario's cleanup item to the ``scenario_deletes`` queue (``request_cleanup``).
        - It archives the scenario's registration in the artifact store. This is the mark: from it on, the scenario
          does not exist for any process. Its ID is never used again
          (``CachedRepositoryBackendFactory.has_archived_registration``), nothing loads it, and a training worker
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
        with self.registry.lock_for(scenario):
            if not self.registry.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            self.registry.require_archivable()
            request_cleanup(self.queue, scenario)
            archived = self.registry.archive_registration(scenario)
            # A sweep of another control instance can have ended the first item, finding no mark yet: the mark
            # always gets a cleanup item that is not final.
            request_cleanup(self.queue, scenario)
            if self.publisher is not None:
                try:
                    # The inference service answers the scenario 404 at once; the sweep withdraws it again.
                    self.publisher.withdraw(scenario)
                except ControlLeaseConflictError:
                    logger.warning(
                        "scenario %r: this instance lost the control lease; the sweep withdraws it", scenario
                    )
            dropped = self.registry.remove(scenario)
            with self.evaluation_data_lock:
                self.evaluation_data_known.pop(scenario, None)
            self.local_workers.remove(scenario)
            self.errors.forget(scenario)
            if dropped is not None:
                dropped.close()
            self.local_workers.close_replaced_instances(scenario)
        self.registry.forget_lock(scenario)
        if self.sweeper is not None:
            self.sweeper.wake()
        return {"scenario": scenario, "archived": list(archived)}

    def scenario_loaded(self, instance: Scenario) -> None:
        """The registry calls this when it loads a scenario: its weight trainers resume their jobs and records.

        The scenario's items can wait untrained when it opens, and no record wakes a worker for them, so the
        workers wake when a trainer holds untrained samples.
        """
        if not self.services.runs_control:
            # Another process runs control: this one loaded the scenario only to make its samples.
            return
        self.scenario_committed(instance)
        self.local_workers.resume(instance)
        if any(component_trainer.trainer.holds_untrained_records() for component_trainer in instance.trainers):
            self.local_workers.wake(instance)

    def scenario_committed(self, instance: Scenario) -> None:
        """Write what ``instance`` serves now to ``served_models``, in the step of the commit that changed it, ask
        the data service to copy the scenario's artifacts to artifact items, ask control's samples worker to read the
        commit, and finish the items of the requests that the commit consumed.

        The commit is durable already, so a failed write does not undo it: the publisher's next round writes the rows
        again, and the next commit asks again. Control's samples worker reads job ends and train counts from the commits,
        and a stage can act on them without a new record, such as the next round of generated tasks.
        """
        try:
            if self.publisher is not None:
                self.publisher.publish(instance)
            self.request_artifact_copy(instance.name)
        except Exception:
            logger.exception(
                "scenario %r: the commit is durable, but its served models were not written", instance.name
            )
        try:
            self.request_samples(instance, "commit")
            instance.refresh_requests()
        except Exception:
            logger.exception(
                "scenario %r: the commit is durable, but control's samples worker was not asked, or the requests of the "
                "commit were not finished",
                instance.name,
            )

    def at_newest_commit(self, current: Scenario) -> Scenario:
        """``current`` in a process that runs control. In any other process, the loaded instance of its scenario at
        its newest commit (``locked_scenario``), which can be a new instance. Call it without the scenario's lock."""
        if self.services.runs_control:
            return current
        with self.locked_scenario(current.name) as newest:
            return newest

    def scenario_reloaded(self, instance: Scenario) -> None:
        """A failure rebuilt ``instance``: ask control's samples worker again for the records after its progress. Its
        workers keep the failure until the samples come and the next cycle runs."""
        if self.services.runs_control:
            self.request_samples(instance, "reload")

    def close_replaced(self, instance: Scenario) -> None:
        """Close a reloaded scenario's old instance once no local cycle runs on it."""
        self.local_workers.close_replaced(instance)

    def scenario_is_idle(self, current: Scenario) -> bool:
        """Whether Reef can unload ``current`` with no loss of data and no stop of work.

        A scenario is idle when all of these are true:

        - Its storage is durable.
        - No request runs on it.
        - No trainer has records that it would still train on.
        - No trainer has a training job that runs.
        - No reload or close of an instance waits.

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

    def run_idle_unload(self, idle_seconds: float) -> None:
        """Until the dispatcher closes, unload each scenario that has no use for ``idle_seconds`` and is idle."""
        while not self.local_workers.closed.wait(min(idle_seconds, self.idle_unload_check_seconds)):
            for name in self.registry.unused_since(time.monotonic() - idle_seconds):
                self.unload_if_idle(name)

    def list_artifacts(self, scenario: str) -> tuple[dict[str, Any], ...]:
        """Each component's artifacts of ``scenario``, newest first, with each component's active one marked."""
        with self.locked_scenario(scenario) as current:
            return current.artifacts()

    def read_records(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 50, request_type: RequestType | None = None
    ) -> dict[str, Any]:
        """Read retained summaries, optionally of one request type, without changing the training queue."""
        from reef.control.scenario.history import read_records

        with self.registry.lock_for(scenario):
            return read_records(
                self.registry.require(scenario),
                after_sequence=after_sequence,
                limit=limit,
                request_type=request_type,
            )

    def read_record(self, scenario: str, record_id: str) -> dict[str, Any] | None:
        """Read a retained trace within its scenario, including consumed records."""
        from reef.control.scenario.history import read_record

        with self.registry.lock_for(scenario):
            return read_record(self.registry.require(scenario), record_id)

    def read_commits(
        self, scenario: str, *, after_commit_number: int = 0, limit: int = 50, record_ids: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        from reef.control.scenario.history import read_commits

        with self.registry.lock_for(scenario):
            return read_commits(
                self.registry.require(scenario),
                after_commit_number=after_commit_number,
                limit=limit,
                record_ids=record_ids,
            )

    def scenario_contract(self, scenario: str) -> dict[str, Any]:
        """What ``scenario`` accepts. ``parameters_schema`` is the JSON Schema of a training job's parameters, by the
        kind of its samples: only the kinds whose schema the training component declares
        (``TrainingComponent.parameters_schema``). ``report_schema`` is the JSON Schema of a report body
        (``Report.json_schema``) of the scenario's report type, or ``None`` when the recipe declares none."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            pipeline = current.trainer.pipeline
            component = current.training_component
            schemas = {kind: None if component is None else component.parameters_schema(kind) for kind in SAMPLE_KINDS}
            return {
                "scenario": scenario,
                # The class name of the recipe's jobs class.
                "jobs": type(pipeline.sample2job).__name__,
                "training_mode": current.trainer.pipeline.training_mode,
                "status": dict(current.trainer.pipeline_status()),
                "required_request_types": sorted(rt.value for rt in pipeline.required_request_types),
                "parameters_schema": {kind: schema for kind, schema in schemas.items() if schema is not None},
                "report_schema": None if current.report_type is None else current.report_type.json_schema(),
            }

    def activate(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` the active artifact of ``component`` in ``scenario``; no training start moves."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            changed = current.activate(artifact_id, component)
            if self.publisher is not None:
                self.publisher.publish(current, retry_failed=True)
            self.scenario_committed(current)
            return changed

    def redeploy(self, scenario: str) -> None:
        """Deploy the engines of what ``scenario`` serves again, also when they run its current settings (RFC #1299):
        a new serving request replaces the current one, and stops its work. A scenario that serves nothing, or a
        dispatcher without serving, changes nothing."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            if self.publisher is not None:
                self.publisher.publish(current, redeploy=True)

    def set_served(self, scenario: str, served: Mapping[str, int], component: str | None = None) -> dict[str, Any]:
        """Make ``served`` what ``scenario`` serves of ``component``, and return the mapping (RFC #1325).

        ``served`` maps the artifact IDs of one component to traffic weights: integers from 0 to 100 that sum to
        100, or it is empty.

        An empty ``served`` makes the scenario serve nothing, of every component, so ``component`` must be None.
        The scenario stops serving the artifacts beside its active selection, its traffic split goes, and control
        withdraws its routes: no artifact answers its inference requests. The active selection and every training
        start stay, and the scenario still trains. The result is ``{"served": {}}``.

        With one or more artifacts, the scenario serves again if it served nothing, and it serves exactly these
        artifacts of the component; the other components serve the artifacts of the active selection. The artifact with
        the largest weight, the first in sorted order among equals, is the active one: it answers every request
        that names no artifact and gets no bucket. With more than one weight above 0, the weights are the traffic
        split, and an artifact whose route does not exist yet leaves its requests to the active artifact. An
        artifact with weight 0 answers only the requests that name it. ``component`` may be left out when the
        scenario has one component.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, the errors of ``Scenario.resolve_artifact`` for an
        artifact that is not one of the component, and ``ValueError`` when this service does not run control or when
        an empty ``served`` comes with a ``component``. Raise ``ReefError`` when ``served`` names more artifacts than
        the runtime keeps loaded at once (``require_served_capacity``); that check precedes every change, so the
        scenario then serves what it served, or still serves nothing, with the same commit history, routes and
        traffic split.
        """
        if self.publisher is None:
            raise ValueError("this service does not run control, so it cannot change what a scenario serves")
        if not served:
            if component is not None:
                raise ValueError("an empty served mapping stops the whole scenario: leave component out")
            with self.registry.lock_for(scenario):
                current = self.registry.require(scenario)
                for artifact_id in sorted(current.served_beside()):
                    current.stop_serving(artifact_id)
                self.registry.set_serves(scenario, False)
                self.publisher.publish(current)
                self.publisher.write_traffic_weights(scenario, {})
                self.scenario_committed(current)
                return {"served": {}}
        active_id = min(served, key=lambda artifact_id: (-served[artifact_id], artifact_id))
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            name = current.artifact_snapshot(active_id, component)[0]
            for artifact_id in served:
                current.artifact_snapshot(artifact_id, name)
            self.require_served_capacity(current, name, sorted(served))
            beside = {artifact_id for artifact_id, entry in current.served_beside().items() if entry.component == name}
            others = set(served) - {active_id}
            # The artifact that is active now keeps its route while the new one starts.
            for artifact_id in sorted(others - beside):
                current.serve(artifact_id, name)
            current.activate(active_id, name)
            for artifact_id in sorted(beside - others):
                current.stop_serving(artifact_id)
            split = dict(served) if sum(weight > 0 for weight in served.values()) > 1 else {}
            self.registry.set_serves(scenario, True)
            self.publisher.publish(current, retry_failed=True)
            self.publisher.write_traffic_weights(scenario, split)
            self.scenario_committed(current)
            return {"served": self.served_mapping(current)[name]}

    def require_served_capacity(self, current: Scenario, component: str, artifact_ids: Sequence[str]) -> None:
        """Raise ``ReefError`` when the runtime of ``current`` cannot keep ``artifact_ids`` loaded at once.

        ``artifact_ids`` are all the artifacts of ``component`` that the scenario shall serve, in sorted order: one
        or more. They are more than the runtime keeps loaded when ``component`` is the one that the runtime loads
        (``ScenarioComponents.loaded_component``) and their count exceeds
        ``InferenceRuntime.served_artifact_capacity``. An artifact of any other component loads nothing: the active
        weights answer for it. The same holds for every artifact of a scenario without a runtime or without a loaded
        component.

        The count is that of the mapping alone. An artifact that the mapping stops takes no part in it, though it
        can hold its engine for a while after the change; the runtime refuses a load that finds no free engine.
        """
        runtime = current.runtime
        if runtime is None or component != current.components.loaded_component:
            return
        capacity = runtime.served_artifact_capacity
        if capacity is None or len(artifact_ids) <= capacity:
            return
        limit = (
            "answers only from the snapshot it has loaded"
            if capacity == 1
            else f"keeps at most {capacity} artifacts of component {component!r} loaded at once"
        )
        raise ReefError(
            f"scenario {current.name!r}'s runtime {limit}, so it cannot serve the {len(artifact_ids)} artifacts "
            f"that the mapping names: {', '.join(artifact_ids)}"
        )

    def served_mapping(self, current: Scenario) -> dict[str, dict[str, int]]:
        """What ``current`` serves, by component: each served artifact of the component with its traffic weight.

        The served artifacts are the active one and those that the scenario serves beside it. Without a traffic
        split the active artifact has 100 and the others 0. With a split, each has its weight, and the active
        artifact also has the weights of the artifacts that the scenario does not serve, since it answers their
        requests. A scenario that serves nothing (``ScenarioSettings.serves`` is false) has an empty mapping for
        each component.
        """
        if not self.registry.stored_settings(current.name).serves:
            return {name: {} for name, status in current.artifact_status().items() if status["active"] is not None}
        weights = dict(self.coordination.served_models.read_traffic_weights(current.name))
        beside = current.served_beside()
        mapping: dict[str, dict[str, int]] = {}
        for name, status in current.artifact_status().items():
            active_id = status["active"]
            if active_id is None:
                continue
            served = {active_id, *(artifact_id for artifact_id, entry in beside.items() if entry.component == name)}
            if set(weights) & served:
                unserved = sum(weight for artifact_id, weight in weights.items() if artifact_id not in served)
                mapping[name] = {artifact_id: weights.get(artifact_id, 0) for artifact_id in sorted(served)}
                mapping[name][active_id] += unserved
            else:
                mapping[name] = {artifact_id: 100 if artifact_id == active_id else 0 for artifact_id in sorted(served)}
        return mapping

    def restore(self, scenario: str, commit_number: int) -> Mapping[str, str]:
        """Restore the complete selection at a recorded commit number and queue its serving startup."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            selection = current.restore(commit_number)
            if self.publisher is not None:
                self.publisher.publish(current, retry_failed=True)
            self.scenario_committed(current)
            return selection

    def train_from(self, scenario: str, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer of ``scenario`` from ``artifact_id``; what serves stays."""
        with self.registry.lock_for(scenario):
            return self.registry.require(scenario).train_from(artifact_id, component)

    def manager_views(self) -> tuple[ManagerView, ...]:
        """One view for each trainer that trains, of each loaded scenario in ``auto`` mode (``ManagedTraining``)."""
        views: list[ManagerView] = []
        for loaded in self.registry.loaded_scenarios():
            with self.registry.lock_instance(loaded) as state:
                if state is not InstanceState.CURRENT or loaded.training_mode != "auto":
                    continue
                queued = () if loaded.training_requests is None else loaded.training_requests.queued()
                jobs = tuple(
                    ManagedJob(
                        item.id,
                        "queued" if item.state == "queued" else "running",
                        payload.train_from_artifact_id,
                        managed_request(payload.request),
                    )
                    for item, payload in unended_jobs(self.queue, loaded.name)
                )
                artifacts, starts = loaded.artifacts(), loaded.artifact_status()
                for component_trainer in loaded.trainers:
                    trainer, component = component_trainer.trainer, component_trainer.component
                    if not trainer.trains or trainer.job_samples is None:
                        continue
                    listing = loaded.next_job_listing(component)
                    views.append(
                        ManagerView(
                            scenario=loaded.name,
                            component=component,
                            training_start=starts[component]["training_start"],
                            selection_serves=loaded.selection_serves(),
                            untrained_samples=tuple(sample["sample_id"] for sample in listing["samples"]),
                            job_samples=trainer.job_samples,
                            waiting_requests=len(queued) - len(trainer.consumed_among(r.id for r in queued)),
                            jobs=jobs,
                            artifacts=tuple(row for row in artifacts if row["component"] == component),
                        )
                    )
        return tuple(views)

    def run_manager_action(self, view: ManagerView, action: ManagerAction, *, job_limit: int) -> None:
        """Run ``action`` for the trainer of ``view`` (``ManagedTraining``): a ``Train`` action files a request with
        an ID that starts with ``MANAGER_REQUEST_PREFIX``, a ``TrainFrom`` action sets the training start, and a ``Cancel`` action
        cancels the job."""
        if isinstance(action, TrainFrom):
            self.train_from(view.scenario, action.artifact_id, view.component)
        elif isinstance(action, Cancel):
            cancel_scenario_job(self.queue, view.scenario, action.job_id)
        else:
            self.file_manager_request(view, action, job_limit)

    def file_manager_request(self, view: ManagerView, action: Train, job_limit: int) -> None:
        """File the request of ``action``, unless the scenario has ``job_limit`` manager requests whose jobs wait or
        run, or that wait for a job. The count is read now, since ``view`` can be old."""
        with self.locked_scenario(view.scenario) as current:
            queued = () if current.training_requests is None else current.training_requests.queued()
            waiting = sum(request.id.startswith(MANAGER_REQUEST_PREFIX) for request in queued)
        running = sum(managed_request(payload.request) for item, payload in unended_jobs(self.queue, view.scenario))
        if waiting + running >= job_limit:
            logger.info(
                "scenario %r: the training manager's request is dropped: %d of its jobs wait or run",
                view.scenario,
                waiting + running,
            )
            return
        payload: dict[str, Any] = {
            "text": action.reason,
            "session": MANAGER_SESSION,
            "artifact_id": view.training_start or "",
            "samples": list(action.samples),
        }
        if action.parameters:
            payload["parameters"] = dict(action.parameters)
        if action.train_from is not None:
            payload["train_from"] = action.train_from
        self.accept_request(view.scenario, payload, request_id=f"{MANAGER_REQUEST_PREFIX}{uuid.uuid4().hex}")

    def import_target(self, scenario: str, component: str | None) -> str:
        """The component of ``scenario`` an import into ``component`` lands in; raise as ``import_artifact`` does.

        Raise ``ScenarioNotFoundError`` for an unknown scenario, and ``ValueError`` for an unknown component or one
        that takes no import. An unknown scenario is refused before its lock is made, so a request for any name adds
        none.
        """
        if not self.registry.has(scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        with self.registry.lock_for(scenario):
            return self.registry.require(scenario).import_target(component)

    def import_artifact(
        self,
        scenario: str,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files`` as an artifact of ``component`` in ``scenario``, stored in the empty ``directory``.

        Nothing serves or trains it yet; see :meth:`ScenarioCommitter.import_artifact`.
        """
        with self.registry.lock_for(scenario):
            imported = self.registry.require(scenario).import_artifact(
                files, component, source=source, directory=directory, item=item
            )
        self.request_artifact_copy(scenario)
        return imported

    def sync_artifact(
        self,
        scenario: str,
        artifact: Artifact,
        *,
        component: str,
        expected_selection: ArtifactSelection,
        metrics: Mapping[str, Any],
    ) -> ComponentArtifact:
        """Make a person's merged ``component`` tree ``scenario``'s active selection and training start, under the
        scenario's lock, and write what the scenario serves now; see :meth:`ScenarioCommitter.sync_artifact`."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            published = current.sync_artifact(
                artifact, component=component, expected_selection=expected_selection, metrics=metrics
            )
            self.scenario_committed(current)
            return published

    def current_artifact(self, scenario: str) -> Artifact:
        current = self.get_or_create_scenario(scenario)
        if current is None:
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        return Artifact(current.repository.require_current_artifact(), current.repository)

    # -- Record acceptance -----------------------------------------------

    def accept_record(self, item: AgentRecord) -> AgentRecord:
        self.check_record_images((item,))
        with self.registry.lock_for(item.scenario):
            current = self.get_or_create_scenario(item.scenario)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {item.scenario!r}")
            stored, inserted = ingest.append_record(current, item)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def accept_request(
        self,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> WorkItem:
        """Queue a training request of ``scenario`` (``ingest.file_request``) and wake its workers.

        The scenario must exist. ``request_id`` makes the request retry-safe; without it the request gets a new
        ID. Return the request's queue item.
        """
        with self.registry.lock_for(scenario):
            current = self.get_or_create_scenario(scenario, allow_implicit_creation=False)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            item = ingest.file_request(current, request_id or uuid.uuid4().hex, payload)
            self.local_workers.wake(current)
            return item

    def cancel_request(self, scenario: str, request_id: str) -> RequestCancel | None:
        """Cancel the training request ``request_id`` of ``scenario``, so that it trains no job, or no further.

        A queued request fails with ``REQUEST_CANCELLED_ERROR`` (``ScenarioTrainingRequests.cancel``), and the
        scenario's workers wake to consume it with a skip row. Each job of the request that has not ended is
        cancelled (``cancel_request_jobs``). Return None when the scenario has no such request. The scenario must
        exist.
        """
        with self.locked_scenario(scenario) as current:
            item = None if current.training_requests is None else current.training_requests.cancel(request_id)
            if item is None:
                return None
            self.local_workers.wake(current)
            return RequestCancel(not item.final, cancel_request_jobs(self.queue, scenario, request_id))

    def check_record_images(self, items: Sequence[AgentRecord]) -> None:
        """Raise ``ValueError`` for an inference record that holds an image (``has_image_content``) when the
        deployment refuses image content (``reef.recipe.deployment.refuses_images``), before any record is stored."""
        if not refuses_images(self.recipe):
            return
        for item in items:
            if item.request_type is RequestType.INFERENCE and has_image_content(item.payload):
                raise ValueError(
                    f"record {item.agent_record_id!r} holds an image, and the deployment's recipe does not train on images"
                )

    def accept_records(self, items: Sequence[AgentRecord]) -> tuple[AgentRecord, ...]:
        """Validate an ordered import batch, commit it, then wake its consumer."""
        if not items:
            raise ValueError("a record batch must not be empty")
        scenario = items[0].scenario
        if any(item.scenario != scenario for item in items):
            raise ValueError("a record batch must contain records from one scenario")
        self.check_record_images(items)
        with self.registry.lock_for(scenario):
            current = self.get_or_create_scenario(scenario)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            stored, inserted = ingest.append_records(current, items)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def scenario_owner(self, scenario: str) -> str | None:
        """The owner of ``scenario`` in the data store, or None when the scenario does not exist.

        A scenario that the data sync has not opened yet has the owner with its own name.
        """
        if not self.has_scenario(scenario):
            return None
        return self.storage.read_settings(scenario).owner or scenario

    def set_scenario_owner(self, scenario: str, owner: str) -> None:
        """Give ``scenario`` the owner ``owner``, and load it again, so that it reads the items of that owner.

        A scenario gets its owner when it is created, so only a scenario that still has the default owner (its
        own name) and uses none of its trajectory or task items can take another. The data service then copies the
        scenario's artifacts and records to items of ``owner``. Raise ``ValueError`` otherwise, and
        ``ScenarioNotFoundError`` for a scenario that does not exist.
        """
        check_owner(owner)
        with self.locked_scenario(scenario) as current:
            settings = self.storage.read_settings(scenario)
            if settings.owner == owner:
                return
            samples = self.storage.sample_store(scenario, current.store)
            if settings.owner != scenario or (samples is not None and samples.page(limit=1)):
                raise ValueError(f"scenario {scenario!r} has the owner {settings.owner!r}; it is set at creation")
            self.storage.write_settings(scenario, replace(settings, owner=owner))
        self.registry.reload(scenario)
        # A copy that ran before, such as the one that the creation commit asked for, filled the default owner's
        # store; the new owner's store gets the scenario's artifacts too.
        self.request_artifact_copy(scenario)

    def check_use(self, scenario: str, trajectories: bool, train_tasks: bool) -> None:
        """Raise ``ValueError`` unless ``scenario`` can train on the items that it is to use (``ingest.check_use``)."""
        with self.locked_scenario(scenario) as current:
            ingest.check_use(current, trajectories, train_tasks)

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        """Sync each loaded scenario of ``owner`` among ``scenarios`` with that owner's items (``apply_sync``).

        A scenario that is not loaded syncs when it opens. A scenario of another owner does not use the items.
        """
        if self.data_store is None:
            return
        for scenario in sorted(set(scenarios)):
            with self.registry.lock_for(scenario):
                current = self.registry.get_loaded(scenario)
                if current is not None and self.storage.read_settings(scenario).owner == owner:
                    self.apply_sync(current, owner)

    def apply_sync(self, current: Scenario, owner: str) -> None:
        """Wake the workers of the loaded scenario ``current``, which read the items that the write changed, , and ask
        control's samples worker for a selection, which reads the record items that it uses. The caller holds the scenario's lock.
        """
        if self.data_store is None:
            raise ReefError("this dispatcher has no data store")
        self.request_samples(current, "data")
        self.local_workers.wake(current)
        for component_trainer in current.trainers:
            if not component_trainer.trainer.trains:
                component_trainer.trainer.read_new_records()

    def next_job(self, scenario: str, component: str | None = None) -> Mapping[str, Any]:
        """The next automatic job of the trainer of ``component`` (the only one when None): its mode and samples."""
        with self.locked_scenario(scenario) as current:
            if component is None and len(current.trainers) > 1:
                raise ValueError(f"scenario {current.name!r} has several components: name one with component")
            return current.next_job_listing(component)

    def stored_samples(self, scenario: str, *, after_sequence: int, limit: int) -> tuple[StoredSample, ...]:
        """The scenario's stored samples after ``after_sequence``, at most ``limit``, in arrival order."""
        with self.locked_scenario(scenario) as current:
            samples = self.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.page(after_sequence=after_sequence, limit=limit)

    def listed_samples(self, scenario: str, *, after_sequence: int, limit: int) -> tuple[ListedSample, ...]:
        """The listing of the scenario's stored samples after ``after_sequence``, at most ``limit``, without content."""
        with self.locked_scenario(scenario) as current:
            samples = self.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listing(after_sequence=after_sequence, limit=limit)

    @contextmanager
    def locked_scenario(self, scenario: str, *, wait_for_newest_commit: bool = True) -> Iterator[Scenario]:
        """The loaded scenario ``scenario``, loaded again when it was unloaded, held under its lock.

        A process that runs control holds the newest commit. In any other process, control's commits make the
        loaded instance fall behind, and the ``CommitFollower`` loads a new one on its own thread. With
        ``wait_for_newest_commit``, the block waits for that load without the lock and gets the new instance. Without
        it, the block gets the loaded instance at once: a read that no commit changes, such as an evaluation read,
        does not wait for a load.

        Raise ``ScenarioNotFoundError`` when the scenario does not exist, and the load's error when the load that the
        block waits for fails. The caller must not keep the scenario, or its storage session, after the block: an
        unload or a newer instance closes the session.
        """

        def _loaded() -> Scenario:
            current = self.get_or_create_scenario(scenario, allow_implicit_creation=False)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            return current

        with self.registry.lock_for(scenario):
            current = _loaded()
            load = None if self.services.runs_control else self.commit_follower.newer(current)
            if load is None or not wait_for_newest_commit:
                yield current
                return
        # Wait without the lock, so that the reads that do not wait go on meanwhile.
        load.result()
        with self.registry.lock_for(scenario):
            yield _loaded()

    def set_evaluation_and_activation(
        self, scenario: str, *, artifact_evaluation: Mapping[str, object] | None, activation: object
    ) -> Mapping[str, object] | None:
        """Store how Reef evaluates and activates each new artifact of ``scenario``; see
        :meth:`ScenarioRegistry.set_evaluation_and_activation`."""
        return self.registry.set_evaluation_and_activation(
            scenario, artifact_evaluation=artifact_evaluation, activation=activation
        )

    def set_serving_config(self, scenario: str, update: Mapping[str, object]) -> dict[str, Any]:
        """Change the serving config of ``scenario`` by ``update`` (``ScenarioRegistry.set_serving_config``) and
        queue a serving request that carries it, so inference applies it without an activation. Return the stored
        ``serving_config`` and the ``effective_serving_config``."""
        with self.registry.lock_for(scenario):
            current = self.registry.set_serving_config(scenario, update)
            if self.publisher is not None:
                self.publisher.publish(current)
            return {
                "serving_config": current.serving_config.to_json(),
                "effective_serving_config": current.effective_serving_config(current.serving_config),
            }

    def set_record2sample_config(self, scenario: str, config: object) -> dict[str, Any]:
        """Store ``config`` as the scenario's ``samples_config`` and load the scenario again with it
        (``ScenarioRegistry.set_record2sample_config``). Return the stored setting, under ``samples_config`` and its
        older name ``record2sample_config``. Raise ``ValueError`` for a
        config that is not an object of objects by component, or that the registry refuses."""
        if not isinstance(config, Mapping):
            raise ValueError("samples_config must map component names to objects")
        current = self.registry.set_record2sample_config(scenario, config)
        return {"samples_config": current.record2sample_config, "record2sample_config": current.record2sample_config}

    def stored_settings(self, scenario: str) -> ScenarioSettings:
        """The settings stored for ``scenario``; defaults when none are stored."""
        return self.registry.stored_settings(scenario)

    def scenario_settings(self, scenario: str) -> dict[str, Any]:
        """The settings of an existing scenario as JSON, for ``GET /reef/scenarios/{scenario}/settings``.

        ``training_mode`` is the stored mode, which control may have changed after this process loaded the
        scenario, else the mode that the loaded scenario runs. ``artifact_evaluation`` and
        ``activation`` are the stored settings, or None. ``effective_activation`` is the rule that applies: the
        scenario's ``activation``, else the deployment's. ``serving_config`` is the stored serving config, and
        ``effective_serving_config`` the serving fields of each component with the values that the scenario serves
        with (``Scenario.effective_serving_config``): those of the stored config, which control may have changed
        after this process loaded the scenario, or the deployment's when the runtime refuses the stored config, as
        a load does. ``served`` is what the scenario serves, by component (``served_mapping``).
        ``samples_config`` (and its older name ``record2sample_config``) is the stored
        ``ScenarioSettings.record2sample_config``. ``job_parameters`` are the parameters of a training job by the
        kind of its samples: the recipe's (``PipelineContext.job_parameters``) over the training component's own
        defaults (``TrainingComponent.job_defaults``), which is what a job of the kind trains with and what a
        request's ``parameters`` merge into. A kind that the recipe gives none is left out. Raise
        ``ScenarioNotFoundError`` for an unknown scenario.
        """
        with self.locked_scenario(scenario) as current:
            settings = self.registry.stored_settings(scenario)
            try:
                effective_serving = current.effective_serving_config(settings.serving_config)
            except ValueError:
                effective_serving = current.effective_serving_config(ServingConfig())
            stepping = current.stepping_trainers()[0].trainer
            job_parameters = stepping.pipeline.sample2job.context.job_parameters
            # The job loop reads the component's defaults again when it submits a job, and they are not part of a
            # job's ID (``reef.train.jobs.JobLoop.submit``). Here they tell a client what a job would train with.
            component = None if stepping.job_loop is None else stepping.job_loop.component
            return {
                "scenario": scenario,
                "training_mode": (
                    settings.training_mode if settings.training_mode in ("auto", "manual") else current.training_mode
                ),
                "artifact_evaluation": settings.artifact_evaluation,
                "activation": settings.activation,
                "effective_activation": self.registry.effective_activation(settings),
                "serving_config": settings.serving_config.to_json(),
                "effective_serving_config": effective_serving,
                "served": self.served_mapping(current),
                "samples_config": settings.record2sample_config,
                # The older name of samples_config.
                "record2sample_config": settings.record2sample_config,
                "job_parameters": {
                    kind: (
                        dict(parameters) if component is None else deep_merge(component.job_defaults(kind), parameters)
                    )
                    for kind, parameters in job_parameters.items()
                },
            }

    def listed_imported_tasks(self, scenario: str) -> tuple[ListedSample, ...]:
        """The listing of the scenario's imported tasks in the order they arrived, each with its train counts."""
        with self.locked_scenario(scenario) as current:
            samples = self.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listed_imported_tasks()

    def process_accepted_records(self, current: Scenario) -> None:
        """Start consumption only after the accepted records are durable."""
        # Every component's trainer sees the record. Control's samples worker makes the samples of a trainer that
        # trains, and its worker builds jobs from them. A trainer that trains nothing only advances its record
        # cursor, here.
        self.request_samples(current, "records")
        self.local_workers.wake(current)
        for component_trainer in current.trainers:
            if not component_trainer.trainer.trains:
                component_trainer.trainer.read_new_records()

    def control_lease_lost(self) -> None:
        """Another control instance took the lease: no local cycle of this instance runs or commits any more, and
        ``lease_lost`` is set for the process that owns the dispatcher."""
        self.local_workers.stop()
        self.lease_lost.set()

    def candidate(self, scenario: str, artifact_id: str, component: str | None) -> tuple[InferenceRuntime, Artifact]:
        """The runtime of ``scenario`` and the materialized artifact ``artifact_id`` (``CandidateArtifacts``)."""
        with self.locked_scenario(scenario) as current:
            runtime = current.runtime
            if runtime is None:
                raise ReefError(f"scenario {scenario!r} has no runtime")
            # The candidate's own component is made local; the snapshot's other components stay in the store.
            selected, snapshot = current.resolve_artifact(artifact_id, component)
            return runtime, current.components.component_artifact(snapshot, selected.component).materialize()

    def hold_task(self, task_directory: Path) -> AbstractContextManager[None]:
        """Keep a task directory of the deployment's task file store on disk until the block ends
        (``CandidateArtifacts``)."""
        return nullcontext() if self.data_store is None else self.data_store.task_files.hold(task_directory)

    def candidate_task(self, scenario: str, task_name: str) -> Path:
        """The directory of the Harbor task ``task_name`` of ``scenario`` here (``CandidateArtifacts``)."""
        return self.candidate_task_version(scenario, task_name)[0]

    def candidate_task_version(self, scenario: str, task_name: str) -> tuple[Path, str | None]:
        """The directory and stored digest of the current task used by ``scenario``."""
        with self.locked_scenario(scenario) as current:
            samples = self.storage.sample_store(scenario, current.store)
            found = () if samples is None else samples.read((task_name,))
        sample = found[0].sample if found else None
        if not isinstance(sample, TaskSample):
            raise ReefError(f"scenario {scenario!r} uses no task {task_name!r}")
        return sample.task_path, sample.files.digest if sample.files is not None else None

    def candidate_task_for_digest(self, scenario: str, task_name: str, digest: str) -> Path:
        """The directory of the version of ``task_name`` with ``digest`` in the scenario owner's task file store."""
        with self.locked_scenario(scenario) as current:
            samples = self.storage.sample_store(scenario, current.store)
        if samples is None:
            raise ReefError(f"scenario {scenario!r} has no sample store")
        path = samples.data.task_path_for_digest(samples.owner, digest)
        if path.name != task_name:
            raise ReefError(f"the files with digest {digest} do not belong to task {task_name!r}")
        return path

    def task_owner(self, scenario: str) -> str | None:
        """The owner that the record of ``scenario`` stores, or None (``CandidateArtifacts``). Unlike
        ``scenario_owner``, it does not give the scenario's own name for a record without an owner."""
        if not self.has_scenario(scenario):
            return None
        return self.storage.read_settings(scenario).owner

    def add_evaluation_call(self, scenario: str, evaluation_id: str, artifact_id: str, call: EvaluationCall) -> None:
        """Keep ``call`` of evaluation ``evaluation_id`` as a record item of the owner of ``scenario``, for the current
        generation of the scenario (``CandidateArtifacts``). ``ReefError`` without a data store;
        ``ScenarioArchivedError`` when the scenario was archived meanwhile.

        The create checks the generation under the data store's lock, so a generation that ``evaluation_data``
        remembered and that ended meanwhile refuses the call. Then the call is written once more, with the
        scenario's data read again, as a call that came after the end."""
        item = evaluation_call_item(scenario, artifact_id, evaluation_id, call)
        data, owner, generation = self.evaluation_data(scenario)
        try:
            data.create(owner, [item], generation=generation)
        except ScenarioArchivedError:
            with self.evaluation_data_lock:
                if self.evaluation_data_known.get(scenario) == (data, owner, generation):
                    self.evaluation_data_known.pop(scenario)
            data, owner, generation = self.evaluation_data(scenario)
            data.create(owner, [item], generation=generation)

    def add_evaluation_trajectory(self, scenario: str, evaluation_id: str, trajectory: EvaluationTrajectory) -> None:
        """Keep ``trajectory``, which a verifier of evaluation ``evaluation_id`` wrote, as a trajectory item of the
        owner of ``scenario`` (``CandidateArtifacts``). Only a create of record items checks a generation, so this
        one does not. ``ReefError`` without a data store."""
        data, owner, _ = self.evaluation_data(scenario)
        data.create(owner, [evaluation_trajectory_item(scenario, evaluation_id, trajectory)])

    def evaluation_data(self, scenario: str) -> tuple[DataStore, str, str]:
        """The data store that keeps the evaluation data of ``scenario``, the scenario's owner and its current
        generation. ``ReefError`` without a data store.

        The first read takes the scenario's lock and the data store's lock of the scenario. Each model call of an
        evaluation is kept with these values, so all calls of a scenario waited for both locks, one call at a time
        in each process and in the Cell. The values are remembered (``evaluation_data_known``) once the scenario
        has an owner other than its own name: such an owner is set at creation and does not change
        (``set_scenario_owner``), and a create checks the generation itself. A scenario with the default owner
        can still take another one, so each of its reads takes the locks."""
        if self.data_store is None:
            raise ReefError("this deployment has no data store, so it keeps no evaluation data")
        with self.evaluation_data_lock:
            known = self.evaluation_data_known.get(scenario)
        if known is not None:
            return known
        with self.locked_scenario(scenario):
            owner = self.storage.read_settings(scenario).owner or scenario
            known = (self.data_store, owner, self.data_store.scenario_generation(owner, scenario))
        if owner != scenario:
            with self.evaluation_data_lock:
                self.evaluation_data_known[scenario] = known
        return known

    def request_artifact_copy(self, scenario: str) -> None:
        """Ask the data service to copy the artifacts of ``scenario`` to artifact items, when there is a data store."""
        if self.data_store is not None:
            request_artifact_copy(self.queue, scenario)

    def records_added(self, current: Scenario) -> None:
        """Another process appended records to ``current``: ask for their samples."""
        self.request_samples(current, "records")

    def samples_added(self, scenario: str) -> None:
        """Control's samples worker stored samples of ``scenario``: its local workers build the next job from them."""
        current = self.registry.get_loaded(scenario)
        if current is not None:
            self.local_workers.wake(current)

    def job_changed(self, scenario: str) -> None:
        """A training job of ``scenario`` saved a checkpoint or ended: its local workers commit it now."""
        current = self.registry.get_loaded(scenario)
        if current is not None:
            self.local_workers.wake(current)

    def requests_added(self, scenario: str) -> None:
        """Another process queued a training request of ``scenario``: its local workers run it."""
        self.samples_added(scenario)

    def request_samples(self, current: Scenario, trigger: str) -> None:
        """Ask control's samples worker for a selection of the new records of each trainer of ``current`` that trains,
        because of ``trigger`` (``reef.samples.service.TRIGGERS``)."""
        for component_trainer in current.trainers:
            if component_trainer.trainer.trains:
                request_selection(self.queue, current.name, component_trainer.component, trigger=trigger)

    # -- Preload ---------------------------------------------------------

    def preload_scenarios(self, scenarios: tuple[str, ...]) -> None:
        # Preload failures go to their own training-status field. A scenario
        # that does not load at start is a different failure from a training
        # step that does not commit.
        for scenario in scenarios:
            try:
                current = self.get_or_create_scenario(scenario)
                if current is not None:
                    # Rows that the last run did not read train now, before the next record arrives.
                    self.local_workers.wake(current)
            except ScenarioCapacityFullError:
                # This is not a preload failure. The scenario loads on its first request, when a load slot is free.
                logger.info("scenario %r is not preloaded: the service holds its limit of loaded scenarios", scenario)
            except Exception as exc:
                logger.exception("failed to preload scenario %r", scenario)
                self.registry.record_preload_error(scenario, f"{type(exc).__name__}: {exc}")

    # -- Background workers ---------------------------------------------

    def run_operational_metrics(self) -> None:
        """Sample while training is idle, blocked, or failing, without status polling."""
        while not self.local_workers.closed.wait(self.operational_metrics_interval_seconds):
            self.record_operational_metrics()

    def record_operational_metrics(self) -> None:
        """Publish numeric state only; one unavailable scenario must not hide others."""
        for current in self.registry.loaded_scenarios():
            self.record_scenario_operational_metrics(current)

    def record_scenario_operational_metrics(self, current: Scenario) -> None:
        """Keep recipe, storage, and provider sampling failures local to one scenario."""
        try:
            metrics = current.trainer.operational_metrics()
            metrics.update(current.operations.snapshot())
            metrics["training/failed_attempts_total"] = self.errors.failure_count(current.name)
            metrics["training/error"] = int(self.errors.has_error(current.name))
            current.trainer.pipeline.experiment_logger.log(metrics, namespace="operations")
        except Exception as exc:
            logger.warning("operational metrics unavailable for scenario %r (%s)", current.name, type(exc).__name__)

    def build_training_status(self) -> Mapping[str, Any]:
        """The training status block; reading it also checks training health (see :class:`TrainingStatus`)."""
        return self.training_status.build()

    # -- Lifecycle -------------------------------------------------------

    def open_local_cycles(self) -> None:
        """Let local cycles run, and wake every loaded scenario's workers for the rows they hold."""
        self.local_workers.open()
        for current in self.registry.loaded_scenarios():
            self.local_workers.wake(current)

    def stop_local_cycles(self) -> None:
        """Start no more local cycles, and commit nothing from a cycle that ends from now on.

        The rows of such a cycle wait for the next start. A stopping service
        removes its routes before it closes this dispatcher. A harness
        cycle's model calls use those routes. A call that fails comes back as
        a skip, and a skip would consume the job data.
        """
        self.local_workers.stop()

    def close(self) -> None:
        """Stop all scenario workers, then close this dispatcher's runtime."""
        if self.local_workers.closed.is_set():
            return
        local_workers = self.local_workers.begin_close()
        self.commit_follower.close()
        if self.background_threads.preload_thread is not None:
            self.background_threads.preload_thread.join()
        if self.background_threads.idle_unload_thread is not None:
            self.background_threads.idle_unload_thread.join()
        for worker in local_workers:
            worker.thread.join()
        errors: list[BaseException] = []
        # The service workers stop after the local cycles, so that the publisher releases the control lease only
        # when no cycle of this instance can commit any more.
        try:
            self.workers.stop()
        except BaseException as exc:
            errors.append(exc)
        if self.background_threads.metrics_thread is not None:
            self.background_threads.metrics_thread.join()
            self.record_operational_metrics()
        replaced = self.local_workers.take_replaced()
        for scenario in (*replaced, *self.registry.loaded_scenarios()):
            # Use scenario.close(), not records.close(). The stages must
            # stop before the store closes, or a stage's worker in flight
            # finds a closed store.
            try:
                scenario.close()
            except BaseException as exc:
                errors.append(exc)
        if self.data_store is not None:
            try:
                self.data_store.close()
            except BaseException as exc:
                errors.append(exc)
        try:
            self.storage.close()
        except BaseException as exc:
            errors.append(exc)
        errors.extend(close_runtimes(() if self.services.runs_training else self.job_components, self.live.runtime))
        # Send the experiment events that are still queued before the tracker closes.
        self.registry.experiment_reports.close()
        try:
            self.experiment_tracker.close()
        except Exception:
            logger.exception("experiment tracker failed to close")
        try:
            self.coordination.close()
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise errors[0]


def build_default_dispatcher(
    *,
    backend_factory: RepositoryBackendFactory | None = None,
    local_artifact_dir: Path | None = None,
    scenario_storage: ScenarioStorage,
    coordination: Coordination,
) -> Dispatcher:
    """Build a Dispatcher serving the core record-only ``recipe``.

    Convenience for tests and service entrypoints that want a working
    dispatcher. The recipe is the same base ``Recipe`` a deployment gets
    from ``reef.recipe: recipe``.
    Uses an in-memory artifact backend when ``backend_factory`` is not
    provided. Record and commit storage must be supplied explicitly through
    ``scenario_storage``, and the coordination store through ``coordination``; this helper selects neither.
    """
    if backend_factory is None:
        backend_factory = InMemoryRepositoryBackend.factory()
    return Dispatcher(
        Recipe(),
        backend_factory,
        local_artifact_dir=local_artifact_dir,
        scenario_storage=scenario_storage,
        coordination=coordination,
    )

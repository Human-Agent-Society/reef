"""Assemble an idle dispatcher and register the workers for its service roles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.artifacts import ArtifactOperations
from reef.control.dispatcher import Dispatcher
from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.control.dispatcher_manager import DispatcherManager
from reef.control.dispatcher_records import DispatcherRecords
from reef.control.dispatcher_settings import DispatcherSettings
from reef.control.recipe.host import HostedSampleWorkers, ProcessHost
from reef.control.recipe.round_loop import RoundActivation, RoundLoop
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.admission import ScenarioAdmission
from reef.control.scenario.factory import RecipeLoader, ScenarioFactory
from reef.control.scenario.live_objects import LiveObjects, deployment_checks, refuses_images
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.serving import ScenarioServing
from reef.control.trainers.memory_store import memory_data_store
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.samples import LocalSampleProducers
from reef.control.workers.scenario_deletes import DeletedScenarioCleanup, DeletedScenarioFollower
from reef.control.workers.served_models import (
    ControlInstance,
    ServedModelsPublisher,
    take_control_lease,
    wait_for_control_lease,
)
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.work.inference import CACHE_SECONDS
from reef.execution.workers import SERVICE_NAMES, ServiceSet, ServiceWorkers
from reef.observability import ExperimentTracker, NullExperimentTracker
from reef.samples.service import SampleMaker, SamplesWorker, StoredSampleSources, TaskGeneration
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordAccess
from reef.storage.scenario.store import ScenarioStorage
from reef.train.component import TrainingComponent
from reef.train.manager import TrainingManager
from reef.train.service.job_queue import JobExperimentRecorder, JobQueueComponent
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker

#: The generation rounds that one samples service process runs at once, each of another trainer.
GENERATION_SLOTS = 8


@dataclass(frozen=True)
class AssembledWorkers:
    """The worker handles that ``Dispatcher`` keeps after service-worker assembly.

    Values:
    - ``publisher``: ``ServedModelsPublisher | None``. Non-``None`` iff ``services.runs_control`` is true.
    - ``sweeper``: ``EndedWorkSweeper | None``. Non-``None`` iff ``services.runs_control`` is true.
    - ``round_loop``: ``RoundLoop | None``. Non-``None`` iff ``services.runs_control`` is true; the dispatcher stops
      it when control loses its lease.
    - ``sample_workers``: ``HostedSampleWorkers | None``. Non-``None`` iff ``services.runs_samples`` is true and
      ``live.recipe_host`` is a ``ProcessHost``.

    Invariant: ``publisher``, ``sweeper`` and ``round_loop`` are all ``None`` (non-control process) or all
    non-``None`` (control process).

    Purpose: ``assemble_service_workers`` constructs this value and ``assemble_dispatcher`` stores its fields for
    serving publication, retention sweeping, and hosted sample-worker cleanup.
    """

    publisher: ServedModelsPublisher | None = None
    sweeper: EndedWorkSweeper | None = None
    sample_workers: HostedSampleWorkers | None = None
    round_loop: RoundLoop | None = None

    def __post_init__(self) -> None:
        if self.publisher is not None and not isinstance(self.publisher, ServedModelsPublisher):
            raise TypeError("publisher must be a ServedModelsPublisher or None")
        if self.sweeper is not None and not isinstance(self.sweeper, EndedWorkSweeper):
            raise TypeError("sweeper must be an EndedWorkSweeper or None")
        if self.sample_workers is not None and not isinstance(self.sample_workers, HostedSampleWorkers):
            raise TypeError("sample_workers must be a HostedSampleWorkers or None")
        if self.round_loop is not None and not isinstance(self.round_loop, RoundLoop):
            raise TypeError("round_loop must be a RoundLoop or None")
        if not (self.publisher is None) == (self.sweeper is None) == (self.round_loop is None):
            raise ValueError("publisher, sweeper and round_loop must all be set or all be None")


def assemble_training_workers(
    workers: ServiceWorkers,
    *,
    services: ServiceSet,
    job_components: tuple[TrainingComponent, ...],
    queue: WorkQueue,
    job_directory_store: DataStore,
    backend_factory: ArtifactBackend,
    live: LiveObjects,
    local_artifact_dir: Path | None,
    training_max_jobs: int,
) -> None:
    """Register training job and check workers when this process runs the training service."""
    if not services.runs_training:
        return
    for component in job_components:
        workers.add(
            TrainingJobWorker(
                component,
                queue,
                job_directory_store,
                backend_factory,
                checks=deployment_checks(live),
                worker_id=instance_id(f"training-{component.facts.name}"),
                local_artifact_dir=local_artifact_dir,
                slots=training_max_jobs,
            )
        )
        workers.add(
            TrainingCheckWorker(
                component,
                queue,
                job_directory_store,
                backend_factory,
                worker_id=instance_id(f"training-check-{component.facts.name}"),
                local_artifact_dir=local_artifact_dir,
            )
        )


def assemble_control_publisher(
    workers: ServiceWorkers,
    *,
    services: ServiceSet,
    coordination: Coordination,
    live: LiveObjects,
    registry: ScenarioRegistry,
    wait_for_control: bool,
    control_instance: ControlInstance,
) -> ServedModelsPublisher | None:
    """Take the control lease and register ``ServedModelsPublisher`` when ``services.runs_control`` is true.

    Register it without starting renewal. Dispatcher.start renews before reading registrations.
    Return None when control is disabled.
    """
    if not services.runs_control:
        return None
    runtime = live.runtime
    request_timeout_seconds = 300.0 if runtime is None else runtime.inference_timeout_s
    control_id = instance_id("control")
    if wait_for_control:
        lease = wait_for_control_lease(coordination.control_lease, control_id)
    else:
        lease = take_control_lease(coordination.control_lease, control_id)
    try:
        publisher = ServedModelsPublisher(
            registry,
            coordination,
            control_instance,
            lease,
            instance_id=lease.instance_id,
            stop_delay_seconds=CACHE_SECONDS + request_timeout_seconds,
        )
        workers.add(publisher)
    except BaseException:
        coordination.control_lease.release(control_id)
        raise
    return publisher


def assemble_service_workers(
    workers: ServiceWorkers,
    *,
    services: ServiceSet,
    coordination: Coordination,
    queue: WorkQueue,
    live: LiveObjects,
    registry: ScenarioRegistry,
    access: ScenarioAccess,
    backend_factory: ArtifactBackend,
    record_storage: ScenarioStorage,
    record_retention_lock: Lock,
    local_workers: LocalTrainingWorkers,
    local_artifact_dir: Path | None,
    publisher: ServedModelsPublisher | None,
    work_retention_seconds: float,
    training_manager: TrainingManager | None,
    data_store: DataStore | None,
    stage_environ: Mapping[str, str],
    store_changes: StoreChanges,
    item_sync: ItemSync,
    managed_training: ManagedTraining,
    round_activation: RoundActivation,
) -> AssembledWorkers:
    """Register control, inference, and samples workers for ``services`` and return the handles kept by control.

    A control process also runs the round loop of the recipe runs (``RoundLoop``), which serves each round's choice
    through ``round_activation``.

    When ``services.runs_control`` is true, ``publisher`` must already be registered by
    :func:`assemble_control_publisher` so callers can store it before adding the other workers.
    """
    sweeper: EndedWorkSweeper | None = None
    sample_workers: HostedSampleWorkers | None = None
    round_loop: RoundLoop | None = None

    if services.runs_control:
        if publisher is None:
            raise ValueError("publisher is required when services.runs_control is true")
        workers.add(StoreChangesWatcher(registry, coordination.work_queue, store_changes))
        deletions = DeletedScenarioCleanup(
            coordination.work_queue,
            registry,
            backend_factory,
            publisher=publisher,
            job_components=live.job_components(),
            record_retention_lock=record_retention_lock,
            worker_id=instance_id("scenario-cleanup"),
        )
        sweeper = EndedWorkSweeper(
            coordination.work_queue,
            backend_factory,
            retention_seconds=work_retention_seconds,
            deletions=deletions,
            scenarios=access,
        )
        workers.add(sweeper)
        if training_manager is not None:
            workers.add(TrainingManagerWorker(training_manager, managed_training))
        round_loop = RoundLoop(registry, coordination.work_queue, live.recipe_sources, round_activation)
        workers.add(round_loop)
        if data_store is not None:
            workers.add(DataSyncWorker(coordination.work_queue, item_sync, worker_id=instance_id("data-sync")))
    else:
        if publisher is not None:
            raise ValueError("publisher must be None when services.runs_control is false")
        # Another process runs control: this one drops what it keeps of each scenario that a delete marked.
        workers.add(DeletedScenarioFollower(coordination.work_queue, registry))

    if services.runs_inference and live.runtime is not None and live.runtime.serves_requests:
        workers.add(
            ServingWorker(
                live,
                backend_factory,
                coordination,
                worker_id=instance_id("inference-startup"),
                local_artifact_dir=local_artifact_dir,
            )
        )

    if services.runs_control or services.runs_samples:
        # Control runs the record selections with its loaded scenarios and wakes their trainers. The samples
        # service makes the samples of the record sets that control queued.
        # Where recipes run out of control's process, their samples classes run out of this one too.
        host = live.recipe_host
        sample_workers = HostedSampleWorkers(host) if services.runs_samples and isinstance(host, ProcessHost) else None
        workers.add(
            SamplesWorker(
                queue,
                LocalSampleProducers(registry, local_workers) if services.runs_control else None,
                worker_id=instance_id("samples"),
                maker=(
                    SampleMaker(StoredSampleSources(record_storage), stage_environ, sample_workers)
                    if services.runs_samples
                    else None
                ),
            )
        )
        if services.runs_samples:
            # The rounds of the generated-task stages run on a worker of their own: a round can take minutes.
            workers.add(
                SamplesWorker(
                    queue,
                    None,
                    worker_id=instance_id("task-generation"),
                    generation=TaskGeneration(StoredSampleSources(record_storage), stage_environ),
                    slots=GENERATION_SLOTS,
                )
            )

    return AssembledWorkers(
        publisher=publisher,
        sweeper=sweeper,
        sample_workers=sample_workers,
        round_loop=round_loop,
    )


def assemble_dispatcher(
    backend_factory: ArtifactBackend | None = None,
    *,
    live: LiveObjects | None = None,
    local_artifact_dir: Path | None = None,
    allow_implicit_creation: bool = True,
    experiment_tracker: ExperimentTracker | None = None,
    scenario_storage: ScenarioStorage,
    record_storage: ScenarioStorage | None = None,
    record_access: RecordAccess | None = None,
    hold_local_cycles: bool = False,
    scenario_idle_unload_seconds: float | None = None,
    scenario_admission: ScenarioAdmission | None = None,
    coordination: Coordination,
    wait_for_control: bool = False,
    components: frozenset[str] = frozenset(SERVICE_NAMES),
    work_retention_seconds: float = 7 * 24 * 3600.0,
    training_max_jobs: int = 1,
    training_manager: TrainingManager | None = None,
    recipes: RecipeLoader | None = None,
) -> Dispatcher:
    """Build an idle dispatcher. Start or close it promptly because control takes its lease here.

    The caller supplies the scenario and coordination stores. An omitted backend stores artifacts in memory.
    A standby sets wait_for_control to wait for the active instance. Otherwise a busy lease raises ReefError.
    Control renews its lease only after start. The dispatcher closes the supplied resources on shutdown.
    """
    if backend_factory is None:
        backend_factory = InMemoryRepositoryBackend.factory()
    services = ServiceSet.of(components)
    queue = coordination.work_queue
    workers = ServiceWorkers()
    live = LiveObjects() if live is None else live
    record_storage = scenario_storage if record_storage is None else record_storage
    data_store = live.data_store
    # The store of the job data directories of the training jobs: the data store, or one in memory.
    job_directory_store: DataStore = memory_data_store() if data_store is None else data_store

    # Training. Every job component's jobs go through the jobs queue: the weight trainer's and a harness's
    # alike. The training service runs one worker for each of them.
    # The components that the process built. Its training workers run their jobs and close them; a process
    # that runs no training service should hold none, and the dispatcher closes those that it holds.
    job_components = live.job_components()
    assemble_training_workers(
        workers,
        services=services,
        job_components=job_components,
        queue=queue,
        job_directory_store=job_directory_store,
        backend_factory=backend_factory,
        live=live,
        local_artifact_dir=local_artifact_dir,
        training_max_jobs=training_max_jobs,
    )
    # The live objects as the trainers see them: each component is the jobs queue's view of the backend whose
    # facts the process holds, and the data store is the store of the job data directories. The trainers send
    # their record sets to the samples queue, unless this process runs the samples service and the class calls
    # no model.
    trainer_live = replace(
        live,
        sample_queue=queue,
        samples_in_process=services.runs_samples,
        training=None if live.training_facts is None else JobQueueComponent(live.training_facts, queue),
        harness=None if live.harness_facts is None else JobQueueComponent(live.harness_facts, queue),
        data_store=job_directory_store,
    )
    tracker = experiment_tracker if experiment_tracker is not None else NullExperimentTracker()
    if trainer_live.job_components() and not isinstance(tracker, NullExperimentTracker):
        tracker = JobExperimentRecorder(tracker, queue)
    experiment_tracker = tracker

    # Scenarios.
    factory = ScenarioFactory(
        backend_factory,
        live=trainer_live,
        local_artifact_dir=local_artifact_dir,
        scenario_storage=scenario_storage,
        experiment_tracker=experiment_tracker,
        served_models=coordination.served_models,
        training_requests=TrainingRequestQueue(queue),
        recipes=recipes,
    )
    lifecycle = DispatcherLifecycle(
        factory,
        queue=queue,
        data_store=data_store,
        admission=scenario_admission,
        allow_implicit_creation=allow_implicit_creation,
        runs_control=services.runs_control,
        hold_local_cycles=hold_local_cycles,
        automatic_jobs=training_manager is None,
    )
    registry = lifecycle.registry
    access = lifecycle.access
    local_workers = lifecycle.local_workers
    work = lifecycle.work

    # Recipe loaders can block. Lease renewal starts only when the dispatcher starts.
    stage_environ: Mapping[str, str] = {}
    if recipes is not None and (services.runs_control or services.runs_samples):
        stage_environ = recipes.stage_environ()

    publisher = assemble_control_publisher(
        workers,
        services=services,
        coordination=coordination,
        live=trainer_live,
        registry=registry,
        wait_for_control=wait_for_control,
        control_instance=lifecycle,
    )
    try:
        lifecycle.publisher = publisher
        serving = ScenarioServing(registry, coordination.served_models, publisher)
        records = DispatcherRecords(work, record_access, refuses_images=refuses_images(trainer_live))
        artifacts = ArtifactOperations(work)
        manager = DispatcherManager(records, artifacts)
        settings = DispatcherSettings(work, serving)
        assembled = assemble_service_workers(
            workers,
            services=services,
            coordination=coordination,
            queue=queue,
            live=trainer_live,
            registry=registry,
            access=access,
            backend_factory=backend_factory,
            record_storage=record_storage,
            record_retention_lock=lifecycle.record_retention_lock,
            local_workers=local_workers,
            local_artifact_dir=local_artifact_dir,
            publisher=publisher,
            work_retention_seconds=work_retention_seconds,
            training_manager=training_manager,
            data_store=data_store,
            stage_environ=stage_environ,
            store_changes=work,
            item_sync=settings,
            managed_training=manager,
            round_activation=serving,
        )
        lifecycle.sweeper = assembled.sweeper
        lifecycle.round_loop = assembled.round_loop
        return Dispatcher(
            backend_factory=backend_factory,
            services=services,
            coordination=coordination,
            workers=workers,
            storage=scenario_storage,
            record_storage=record_storage,
            job_directory_store=job_directory_store,
            job_components=job_components,
            live=trainer_live,
            experiment_tracker=experiment_tracker,
            lifecycle=lifecycle,
            stage_environ=stage_environ,
            serving=serving,
            records=records,
            artifacts=artifacts,
            manager=manager,
            settings=settings,
            sample_workers=assembled.sample_workers,
            work_retention_seconds=work_retention_seconds,
            scenario_idle_unload_seconds=scenario_idle_unload_seconds,
        )
    except BaseException:
        # The caller cannot close a dispatcher that assembly never returned.
        if publisher is not None:
            publisher.stop()
        raise

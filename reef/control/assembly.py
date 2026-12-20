"""Service-worker assembly for :class:`reef.control.dispatcher.Dispatcher`.

Each service role registers its workers in one place (training, control or non-control deletion follower, inference,
and samples/task generation). ``Dispatcher`` keeps the scenario API and lifecycle and delegates worker creation here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from reef.artifact.repository import ArtifactBackend
from reef.control.recipe.host import HostedSampleWorkers, ProcessHost
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects, deployment_checks
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.recipe_commands import CommandTarget, RecipeCommandWorker
from reef.control.workers.samples import LocalSampleProducers
from reef.control.workers.scenario_deletes import DeletedScenarioCleanup, DeletedScenarioFollower
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher, take_control_lease
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.served_models import CACHE_SECONDS
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.samples.service import SampleMaker, SamplesWorker, StoredSampleSources, TaskGeneration
from reef.storage.coordination.control_lease import ControlLeaseState
from reef.storage.coordination.store import Coordination, instance_id
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.store import ScenarioStorage
from reef.train.component import TrainingComponent
from reef.train.manager import TrainingManager
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker

#: The generation rounds that one samples service process runs at once, each of another trainer.
GENERATION_SLOTS = 8


@dataclass(frozen=True)
class AssembledWorkers:
    """The worker handles that ``Dispatcher`` keeps after service-worker assembly.

    Values:
    - ``publisher``: ``ServedModelsPublisher | None``. Non-``None`` iff ``services.runs_control`` is true.
    - ``command_worker``: ``RecipeCommandWorker | None``. Non-``None`` iff ``services.runs_control`` is true.
    - ``sweeper``: ``EndedWorkSweeper | None``. Non-``None`` iff ``services.runs_control`` is true.
    - ``sample_workers``: ``HostedSampleWorkers | None``. Non-``None`` iff ``services.runs_samples`` is true and
      ``live.recipe_host`` is a ``ProcessHost``.

    Invariant: ``publisher``, ``command_worker``, and ``sweeper`` are either all ``None`` (non-control process) or
    all non-``None`` (control process).

    Purpose: ``assemble_service_workers`` constructs this value and ``Dispatcher.__init__`` stores its fields for
    serving publication, recipe command shutdown, retention sweeping, and hosted sample-worker cleanup.
    """

    publisher: ServedModelsPublisher | None = None
    command_worker: RecipeCommandWorker | None = None
    sweeper: EndedWorkSweeper | None = None
    sample_workers: HostedSampleWorkers | None = None

    def __post_init__(self) -> None:
        if self.publisher is not None and not isinstance(self.publisher, ServedModelsPublisher):
            raise TypeError("publisher must be a ServedModelsPublisher or None")
        if self.command_worker is not None and not isinstance(self.command_worker, RecipeCommandWorker):
            raise TypeError("command_worker must be a RecipeCommandWorker or None")
        if self.sweeper is not None and not isinstance(self.sweeper, EndedWorkSweeper):
            raise TypeError("sweeper must be an EndedWorkSweeper or None")
        if self.sample_workers is not None and not isinstance(self.sample_workers, HostedSampleWorkers):
            raise TypeError("sample_workers must be a HostedSampleWorkers or None")
        control_handles = (self.publisher, self.command_worker, self.sweeper)
        if any(handle is not None for handle in control_handles) and not all(
            handle is not None for handle in control_handles
        ):
            raise ValueError("publisher, command_worker, and sweeper must all be set or all be None")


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
    control_lease: ControlLeaseState | None,
    control_instance: ControlInstance,
    start: bool = True,
) -> ServedModelsPublisher | None:
    """Take the control lease and register ``ServedModelsPublisher`` when ``services.runs_control`` is true.

    Return the publisher so the caller can store it before adding workers (such as ``RecipeCommandWorker``) that
    check the publisher handle immediately when ``workers`` is already running. When ``start`` is true, call
    ``publisher.start()`` immediately so a slow startup does not let the lease expire. When ``start`` is false,
    the lease is still taken (or reused from ``control_lease``), while the publisher thread starts only when
    ``workers.start()`` runs. Return ``None`` when control is disabled.
    """
    if not services.runs_control:
        return None
    lease = (
        take_control_lease(coordination.control_lease, instance_id("control"))
        if control_lease is None
        else control_lease
    )
    runtime = live.runtime
    request_timeout_seconds = 300.0 if runtime is None else runtime.inference_timeout_s
    publisher = ServedModelsPublisher(
        registry,
        coordination,
        control_instance,
        lease,
        instance_id=lease.instance_id,
        stop_delay_seconds=CACHE_SECONDS + request_timeout_seconds,
    )
    workers.add(publisher)
    if start:
        # The publisher extends the lease; it starts now, so a slow start-up does not let the lease expire.
        publisher.start()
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
    recipes: RecipeLoader | None,
    command_target: CommandTarget,
    store_changes: StoreChanges,
    item_sync: ItemSync,
    managed_training: ManagedTraining,
) -> AssembledWorkers:
    """Register control, inference, and samples workers for ``services`` and return the handles kept by control.

    When ``services.runs_control`` is true, ``publisher`` must already be created and started by
    :func:`assemble_control_publisher` so callers can store it before adding ``RecipeCommandWorker``.
    """
    command_worker: RecipeCommandWorker | None = None
    sweeper: EndedWorkSweeper | None = None
    sample_workers: HostedSampleWorkers | None = None

    if services.runs_control:
        if publisher is None:
            raise ValueError("publisher is required when services.runs_control is true")
        command_worker = RecipeCommandWorker(queue, command_target, worker_id=instance_id("recipe-command"))
        workers.add(command_worker)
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
        stage_environ = {} if recipes is None else recipes.stage_environ()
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
        command_worker=command_worker,
        sweeper=sweeper,
        sample_workers=sample_workers,
    )

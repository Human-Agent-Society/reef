"""Tests for service-worker assembly extracted from ``Dispatcher.__init__`` (Part of #2171)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from threading import Lock

import pytest
from tests.support.runtime_stubs import StubTrainingComponent

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import (
    GENERATION_SLOTS,
    AssembledWorkers,
    assemble_control_publisher,
    assemble_dispatcher,
    assemble_service_workers,
    assemble_training_workers,
)
from reef.control.recipe.round_loop import RoundActivation
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.factory import RecipeLoader, ScenarioFactory
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registry import ScenarioLifecycle, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.memory_store import memory_data_store
from reef.control.training_errors import TrainingErrors
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.inference.null import NullInferenceRuntime
from reef.observability.base import NullExperimentTracker
from reef.samples.service.worker import SamplesWorker
from reef.storage.coordination.store import Coordination
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.store import ScenarioStorage
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.manager import ManagerAction, ManagerView, TrainingManager
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker


class AssemblyRuntime(NullInferenceRuntime):
    """Minimal inference runtime stub for testing assembly decisions.

    Values:
    - ``serves_requests_flag``: bool; returned by ``serves_requests``.
    - ``inference_timeout_seconds``: positive float; returned by ``inference_timeout_s``.

    Purpose: tests in this module pass it inside ``LiveObjects`` to control whether ``ServingWorker`` is registered.
    """

    def __init__(self, *, serves_requests_flag: bool = True, inference_timeout_seconds: float = 42.0) -> None:
        if not isinstance(serves_requests_flag, bool):
            raise TypeError("serves_requests_flag must be a bool")
        if inference_timeout_seconds <= 0:
            raise ValueError("inference_timeout_seconds must be positive")
        self.serves_requests_flag = serves_requests_flag
        self.inference_timeout_seconds = inference_timeout_seconds

    @property
    def serves_requests(self) -> bool:
        return self.serves_requests_flag

    @property
    def inference_timeout_s(self) -> float:
        return self.inference_timeout_seconds


class RecordingControlTarget(
    ScenarioLifecycle,
    StoreChanges,
    ControlInstance,
    ItemSync,
    ManagedTraining,
    RoundActivation,
):
    """No-op implementation of every control ABC required by ``assemble_service_workers``.

    Values:
    - ``lease_lost_count``: non-negative int counting calls to ``control_lease_lost``.

    Purpose: tests in this module pass one concrete target implementing all control worker contracts without casts.
    """

    def __init__(self) -> None:
        self.lease_lost_count = 0

    def scenario_loaded(self, instance: Scenario) -> None:
        return

    def scenario_reloaded(self, instance: Scenario) -> None:
        return

    def scenario_committed(self, instance: Scenario) -> None:
        return

    def close_replaced(self, instance: Scenario) -> None:
        return

    def unload_if_idle(self, scenario: str) -> bool:
        return False

    def retry_owner_copies(self) -> None:
        return

    def records_added(self, current: Scenario) -> None:
        return

    def activate_round_artifact(
        self, scenario: str, artifact_id: str, component: str | None, replaces: str | None
    ) -> None:
        return

    def wake_training(self, scenario: str) -> None:
        return

    def control_lease_lost(self) -> None:
        self.lease_lost_count += 1

    def sync_items(self, owner: str, scenarios: Iterable[str]) -> None:
        return

    def manager_views(self) -> tuple[ManagerView, ...]:
        return ()

    def run_manager_action(self, view: ManagerView, action: ManagerAction, *, job_limit: int) -> None:
        return


class IdleTrainingManager(TrainingManager):
    """Training manager stub that returns no actions.

    Values: stateless plugin implementing ``TrainingManager.actions``.
    Purpose: lets control-assembly tests verify ``TrainingManagerWorker`` registration.
    """

    def actions(self, view: ManagerView) -> Sequence[ManagerAction]:
        return ()


@dataclass(frozen=True)
class AssemblyContext:
    """Explicitly typed inputs for calling ``assemble_service_workers`` in unit tests.

    Values: each field holds the exact contract object accepted by ``assemble_service_workers``;
    ``training_manager`` and ``data_store`` are ``None`` when those optional services are disabled.
    Purpose: ``build_assembly_context`` produces it and test functions pass its fields to ``assemble_service_workers``.
    """

    workers: ServiceWorkers
    services: ServiceSet
    coordination: Coordination
    queue: WorkQueue
    live: LiveObjects
    registry: ScenarioRegistry
    access: ScenarioAccess
    backend_factory: ArtifactBackend
    record_storage: ScenarioStorage
    record_retention_lock: Lock
    local_workers: LocalTrainingWorkers
    training_manager: TrainingManager | None
    data_store: DataStore | None
    target: RecordingControlTarget


def build_assembly_context(
    components: frozenset[str],
    *,
    live: LiveObjects | None = None,
    training_manager: TrainingManager | None = None,
    data_store: DataStore | None = None,
) -> AssemblyContext:
    backend = InMemoryRepositoryBackend.factory()
    storage = SQLiteScenarioStorage()
    coordination = memory_coordination()
    services = ServiceSet.of(components)
    active_live = LiveObjects() if live is None else live
    target = RecordingControlTarget()
    factory = ScenarioFactory(
        backend,
        live=active_live,
        scenario_storage=storage,
        experiment_tracker=NullExperimentTracker(),
        served_models=coordination.served_models,
        training_requests=TrainingRequestQueue(coordination.work_queue),
    )
    registry = ScenarioRegistry(factory, lifecycle=target)
    access = ScenarioAccess(registry, runs_control=services.runs_control)
    local_workers = LocalTrainingWorkers(registry, TrainingErrors(), held=True, automatic_jobs=True)
    return AssemblyContext(
        workers=ServiceWorkers(),
        services=services,
        coordination=coordination,
        queue=coordination.work_queue,
        live=active_live,
        registry=registry,
        access=access,
        backend_factory=backend,
        record_storage=storage,
        record_retention_lock=Lock(),
        local_workers=local_workers,
        training_manager=training_manager,
        data_store=data_store,
        target=target,
    )


def call_assemble_service_workers(context: AssemblyContext) -> AssembledWorkers:
    publisher = assemble_control_publisher(
        context.workers,
        services=context.services,
        coordination=context.coordination,
        live=context.live,
        registry=context.registry,
        wait_for_control=False,
        control_instance=context.target,
    )
    return assemble_service_workers(
        context.workers,
        services=context.services,
        coordination=context.coordination,
        queue=context.queue,
        live=context.live,
        registry=context.registry,
        access=context.access,
        backend_factory=context.backend_factory,
        record_storage=context.record_storage,
        record_retention_lock=context.record_retention_lock,
        local_workers=context.local_workers,
        local_artifact_dir=None,
        publisher=publisher,
        work_retention_seconds=60.0,
        training_manager=context.training_manager,
        data_store=context.data_store,
        stage_environ={},
        store_changes=context.target,
        item_sync=context.target,
        managed_training=context.target,
        round_activation=context.target,
    )


def worker_types(workers: ServiceWorkers) -> list[type]:
    return [type(worker) for worker in workers.workers]


def test_assembled_workers_rejects_partial_control_handles() -> None:
    context = build_assembly_context(frozenset({"control"}))
    assembled = call_assemble_service_workers(context)
    try:
        with pytest.raises(ValueError, match="all be set or all be None"):
            AssembledWorkers(publisher=assembled.publisher)
        with pytest.raises(ValueError, match="all be set or all be None"):
            AssembledWorkers(sweeper=assembled.sweeper)
        with pytest.raises(ValueError, match="all be set or all be None"):
            AssembledWorkers(publisher=assembled.publisher, sweeper=assembled.sweeper)
    finally:
        context.workers.stop()


def test_assemble_training_workers_only_when_training_enabled() -> None:
    component = StubTrainingComponent(name="weights")
    live = LiveObjects()
    workers_off = ServiceWorkers()
    assemble_training_workers(
        workers_off,
        services=ServiceSet.of(frozenset({"control"})),
        job_components=(component,),
        queue=memory_coordination().work_queue,
        job_directory_store=memory_data_store(),
        backend_factory=InMemoryRepositoryBackend.factory(),
        live=live,
        local_artifact_dir=None,
        training_max_jobs=2,
    )
    assert worker_types(workers_off) == []

    workers_on = ServiceWorkers()
    assemble_training_workers(
        workers_on,
        services=ServiceSet.of(frozenset({"training"})),
        job_components=(component,),
        queue=memory_coordination().work_queue,
        job_directory_store=memory_data_store(),
        backend_factory=InMemoryRepositoryBackend.factory(),
        live=live,
        local_artifact_dir=None,
        training_max_jobs=2,
    )
    assert worker_types(workers_on) == [TrainingJobWorker, TrainingCheckWorker]


def test_assembly_defers_publication_until_worker_start() -> None:
    context = build_assembly_context(
        frozenset({"control"}),
        training_manager=IdleTrainingManager(),
        data_store=memory_data_store(),
    )
    assembled = call_assemble_service_workers(context)
    try:
        assert assembled.publisher is not None
        assert assembled.publisher.thread is None
        context.workers.start()
        assert assembled.publisher.thread is not None
        assert assembled.publisher.thread.is_alive()
        assert isinstance(assembled.sweeper, EndedWorkSweeper)
        assert assembled.sample_workers is None
        types = worker_types(context.workers)
        assert ServedModelsPublisher in types
        assert StoreChangesWatcher in types
        assert EndedWorkSweeper in types
        assert TrainingManagerWorker in types
        assert DataSyncWorker in types
        assert SamplesWorker in types
        assert DeletedScenarioFollower not in types
    finally:
        context.workers.stop()


def test_assemble_non_control_registers_follower_inference_and_samples() -> None:
    live = LiveObjects(runtime=AssemblyRuntime(serves_requests_flag=True))
    context = build_assembly_context(frozenset({"inference", "samples"}), live=live)
    assembled = call_assemble_service_workers(context)
    assert assembled.publisher is None
    assert assembled.sweeper is None
    assert assembled.sample_workers is None
    types = worker_types(context.workers)
    assert DeletedScenarioFollower in types
    assert ServingWorker in types
    sample_workers = [worker for worker in context.workers.snapshot() if isinstance(worker, SamplesWorker)]
    assert len(sample_workers) == 2
    assert any(worker.slots == GENERATION_SLOTS for worker in sample_workers)
    assert ServedModelsPublisher not in types


def test_assemble_inference_skips_serving_worker_when_runtime_cannot_serve() -> None:
    live = LiveObjects(runtime=AssemblyRuntime(serves_requests_flag=False))
    context = build_assembly_context(frozenset({"inference"}), live=live)
    call_assemble_service_workers(context)
    assert worker_types(context.workers) == [DeletedScenarioFollower]


def test_control_lease_loss_stops_an_assembled_dispatcher() -> None:
    with assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination(), components=frozenset({"control"})
    ).start() as dispatcher:
        dispatcher.lifecycle.control_lease_lost()
        assert dispatcher.lifecycle.lease_lost.is_set()
        assert not dispatcher.lifecycle.local_workers.cycles_run()


@pytest.mark.parametrize("wait_for_control", [False, True])
def test_recipe_environment_is_loaded_before_reserving_control(wait_for_control) -> None:
    class BrokenRecipes(RecipeLoader):
        """A recipe loader whose stage environment is unavailable during assembly."""

        def load(self, recipe):
            raise ValueError("no mounted recipe")

        def stage_environ(self):
            assert coordination.control_lease.acquire("other") is not None
            assert coordination.control_lease.release("other")
            raise ValueError("missing stage environment")

    coordination = memory_coordination()
    storage = SQLiteScenarioStorage()
    try:
        with pytest.raises(ValueError, match="missing stage environment"):
            assemble_dispatcher(
                scenario_storage=storage,
                coordination=coordination,
                recipes=BrokenRecipes(),
                wait_for_control=wait_for_control,
            )
        assert coordination.control_lease.acquire("replacement") is not None
    finally:
        storage.close()
        coordination.close()


def test_invalid_publisher_interval_never_acquires_the_standby_lease() -> None:
    coordination = memory_coordination()
    coordination.control_lease.lease_seconds = 0.5
    storage = SQLiteScenarioStorage()
    try:
        with pytest.raises(ValueError, match="shorter than the control lease"):
            assemble_dispatcher(scenario_storage=storage, coordination=coordination, wait_for_control=True)
        assert coordination.control_lease.acquire("replacement") is not None
    finally:
        storage.close()
        coordination.close()

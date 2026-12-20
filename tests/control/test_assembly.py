"""Tests for service-worker assembly extracted from ``Dispatcher.__init__`` (Part of #2171)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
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
    assemble_service_workers,
    assemble_training_workers,
)
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registry import CommitFollower, ScenarioLifecycle, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.memory_store import memory_data_store
from reef.control.training_errors import TrainingErrors
from reef.control.training_requests import TrainingRequestQueue
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.recipe_commands import CommandTarget, RecipeCommandWorker
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.core.recipe_commands import RecipeCommandResult
from reef.core.work.queue import WorkItem
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.inference.null import NullInferenceRuntime
from reef.observability import NullExperimentTracker
from reef.samples.service import SamplesWorker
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
    CommandTarget,
    StoreChanges,
    ControlInstance,
    ItemSync,
    ManagedTraining,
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

    def apply_recipe_command(self, item: WorkItem) -> RecipeCommandResult:
        return RecipeCommandResult(version=0, error="not handled in assembly test")

    def records_added(self, current: Scenario) -> None:
        return

    def samples_added(self, scenario: str) -> None:
        return

    def job_changed(self, scenario: str) -> None:
        return

    def requests_added(self, scenario: str) -> None:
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
    registry = ScenarioRegistry(
        backend,
        live=active_live,
        local_artifact_dir=None,
        scenario_storage=storage,
        allow_implicit_creation=True,
        experiment_tracker=NullExperimentTracker(),
        admission=None,
        lifecycle=target,
        served_models=coordination.served_models,
        training_requests=TrainingRequestQueue(coordination.work_queue),
        recipes=None,
    )
    access = ScenarioAccess(registry, CommitFollower(registry), runs_control=services.runs_control)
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
        control_lease=None,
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
        recipes=None,
        command_target=context.target,
        store_changes=context.target,
        item_sync=context.target,
        managed_training=context.target,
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
            AssembledWorkers(command_worker=assembled.command_worker, sweeper=assembled.sweeper)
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


def test_assemble_control_workers_starts_publisher_immediately() -> None:
    context = build_assembly_context(
        frozenset({"control"}),
        training_manager=IdleTrainingManager(),
        data_store=memory_data_store(),
    )
    assembled = call_assemble_service_workers(context)
    try:
        assert assembled.publisher is not None
        assert assembled.publisher.thread is not None
        assert assembled.publisher.thread.is_alive()
        assert isinstance(assembled.command_worker, RecipeCommandWorker)
        assert isinstance(assembled.sweeper, EndedWorkSweeper)
        assert assembled.sample_workers is None
        types = worker_types(context.workers)
        assert ServedModelsPublisher in types
        assert RecipeCommandWorker in types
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
    assert assembled.command_worker is None
    assert assembled.sweeper is None
    assert assembled.sample_workers is None
    types = worker_types(context.workers)
    assert DeletedScenarioFollower in types
    assert ServingWorker in types
    sample_workers = [worker for worker in context.workers.workers if isinstance(worker, SamplesWorker)]
    assert len(sample_workers) == 2
    assert any(worker.slots == GENERATION_SLOTS for worker in sample_workers)
    assert ServedModelsPublisher not in types


def test_assemble_inference_skips_serving_worker_when_runtime_cannot_serve() -> None:
    live = LiveObjects(runtime=AssemblyRuntime(serves_requests_flag=False))
    context = build_assembly_context(frozenset({"inference"}), live=live)
    call_assemble_service_workers(context)
    assert worker_types(context.workers) == [DeletedScenarioFollower]


def test_dispatcher_lease_loss_during_assembly_stops_workers_and_command_worker() -> None:
    dispatcher = Dispatcher.__new__(Dispatcher)

    class LeaseLosingRecipes(RecipeLoader):
        """Triggers ``control_lease_lost`` while ``assemble_service_workers`` reads ``stage_environ``."""

        def load(self, recipe: Mapping[str, object]) -> Recipe:
            return Recipe()

        def stage_environ(self) -> Mapping[str, str]:
            dispatcher.control_lease_lost()
            return {}

    dispatcher.__init__(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        components=frozenset({"control"}),
        recipes=LeaseLosingRecipes(),
    )
    try:
        assert dispatcher.lease_lost.is_set()
        assert not dispatcher.local_workers.cycles_run()
        assert dispatcher.workers.started
        assert dispatcher.command_worker is not None
        assert dispatcher.command_worker.stopped.is_set()
    finally:
        dispatcher.close()


def test_dispatcher_sets_publisher_before_adding_command_worker_on_started_group() -> None:
    dispatcher = Dispatcher.__new__(Dispatcher)
    owner_checked: list[bool] = []

    class CheckingRecipes(RecipeLoader):
        """Verifies ``check_command_owner`` passes while ``assemble_service_workers`` reads ``stage_environ``."""

        def load(self, recipe: Mapping[str, object]) -> Recipe:
            return Recipe()

        def stage_environ(self) -> Mapping[str, str]:
            dispatcher.commands.check_command_owner()
            owner_checked.append(True)
            return {}

    workers = ServiceWorkers()
    workers.start()
    dispatcher.__init__(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        components=frozenset({"control"}),
        workers=workers,
        recipes=CheckingRecipes(),
    )
    try:
        assert owner_checked == [True]
        assert dispatcher.publisher is not None
        assert dispatcher.command_worker is not None
        assert not dispatcher.command_worker.stopped.is_set()
    finally:
        dispatcher.close()

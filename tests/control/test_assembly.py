"""Tests for service-worker assembly extracted from ``Dispatcher.__init__`` (Part of #2171)."""

from __future__ import annotations

from threading import Lock
from types import SimpleNamespace
from typing import Any, cast

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import GENERATION_SLOTS, assemble_service_workers, assemble_training_workers
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registry import CommitFollower, ScenarioRegistry
from reef.control.trainers.memory_store import memory_data_store
from reef.control.training_errors import TrainingErrors
from reef.control.workers.data_sync import DataSyncWorker, ItemSync
from reef.control.workers.recipe_commands import CommandTarget, RecipeCommandWorker
from reef.control.workers.scenario_deletes import DeletedScenarioFollower
from reef.control.workers.served_models import ControlInstance, ServedModelsPublisher
from reef.control.workers.serving import ServingWorker
from reef.control.workers.store_changes import StoreChanges, StoreChangesWatcher
from reef.control.workers.training import LocalTrainingWorkers
from reef.control.workers.training_manager import ManagedTraining, TrainingManagerWorker
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.inference.null import NullInferenceRuntime
from reef.samples.service import SamplesWorker
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import TrainingComponent
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker


class FakeTrainingComponent:
    def __init__(self, name: str = "trainer") -> None:
        self.facts = SimpleNamespace(name=name, checks=())
        self.run_scope = None


class FakeRuntime(NullInferenceRuntime):
    def __init__(self, *, serves_requests: bool = True, inference_timeout_s: float = 42.0) -> None:
        self._serves_requests = serves_requests
        self._inference_timeout_s = inference_timeout_s

    @property
    def serves_requests(self) -> bool:
        return self._serves_requests

    @property
    def inference_timeout_s(self) -> float:
        return self._inference_timeout_s


class FakeControlTarget:
    pass


class FakeTrainingManager:
    pass


def build_assembly_context(
    components: frozenset[str],
    *,
    live: LiveObjects | None = None,
    training_manager: Any = None,
    data_store: Any = None,
) -> tuple[ServiceWorkers, dict[str, Any]]:
    backend = InMemoryRepositoryBackend.factory()
    storage = SQLiteScenarioStorage()
    coordination = memory_coordination()
    services = ServiceSet.of(components)
    active_live = LiveObjects() if live is None else live
    registry = ScenarioRegistry(
        backend,
        live=active_live,
        local_artifact_dir=None,
        scenario_storage=storage,
        allow_implicit_creation=True,
        experiment_tracker=cast(Any, None),
        admission=None,
        lifecycle=cast(Any, FakeControlTarget()),
        served_models=coordination.served_models,
        training_requests=cast(Any, None),
        recipes=None,
    )
    access = ScenarioAccess(registry, CommitFollower(registry), runs_control=services.runs_control)
    local_workers = LocalTrainingWorkers(registry, TrainingErrors(), held=True, automatic_jobs=True)
    target = FakeControlTarget()
    workers = ServiceWorkers()
    kwargs: dict[str, Any] = {
        "services": services,
        "coordination": coordination,
        "queue": coordination.work_queue,
        "live": active_live,
        "registry": registry,
        "access": access,
        "backend_factory": backend,
        "record_storage": storage,
        "record_retention_lock": Lock(),
        "local_workers": local_workers,
        "local_artifact_dir": None,
        "control_lease": None,
        "work_retention_seconds": 60.0,
        "training_manager": training_manager,
        "data_store": data_store,
        "recipes": None,
        "command_target": cast(CommandTarget, target),
        "store_changes": cast(StoreChanges, target),
        "control_instance": cast(ControlInstance, target),
        "item_sync": cast(ItemSync, target),
        "managed_training": cast(ManagedTraining, target),
    }
    return workers, kwargs


def worker_types(workers: ServiceWorkers) -> list[type]:
    return [type(worker) for worker in workers.workers]


def test_assemble_training_workers_only_when_training_enabled() -> None:
    component = cast(TrainingComponent, FakeTrainingComponent("weights"))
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
    workers, kwargs = build_assembly_context(
        frozenset({"control"}),
        training_manager=FakeTrainingManager(),
        data_store=memory_data_store(),
    )
    assembled = assemble_service_workers(workers, **kwargs)
    try:
        assert assembled.publisher is not None
        assert assembled.publisher.thread is not None
        assert assembled.publisher.thread.is_alive()
        assert isinstance(assembled.command_worker, RecipeCommandWorker)
        assert isinstance(assembled.sweeper, EndedWorkSweeper)
        assert assembled.sample_workers is None
        types = worker_types(workers)
        assert ServedModelsPublisher in types
        assert RecipeCommandWorker in types
        assert StoreChangesWatcher in types
        assert EndedWorkSweeper in types
        assert TrainingManagerWorker in types
        assert DataSyncWorker in types
        assert SamplesWorker in types
        assert DeletedScenarioFollower not in types
    finally:
        workers.stop()


def test_assemble_non_control_registers_follower_inference_and_samples() -> None:
    live = LiveObjects(runtime=cast(Any, FakeRuntime(serves_requests=True)))
    workers, kwargs = build_assembly_context(frozenset({"inference", "samples"}), live=live)
    assembled = assemble_service_workers(workers, **kwargs)
    assert assembled.publisher is None
    assert assembled.command_worker is None
    assert assembled.sweeper is None
    assert assembled.sample_workers is None
    types = worker_types(workers)
    assert DeletedScenarioFollower in types
    assert ServingWorker in types
    sample_workers = [worker for worker in workers.workers if isinstance(worker, SamplesWorker)]
    assert len(sample_workers) == 2
    assert any(worker.slots == GENERATION_SLOTS for worker in sample_workers)
    assert ServedModelsPublisher not in types


def test_assemble_inference_skips_serving_worker_when_runtime_cannot_serve() -> None:
    live = LiveObjects(runtime=cast(Any, FakeRuntime(serves_requests=False)))
    workers, kwargs = build_assembly_context(frozenset({"inference"}), live=live)
    assemble_service_workers(workers, **kwargs)
    assert worker_types(workers) == [DeletedScenarioFollower]

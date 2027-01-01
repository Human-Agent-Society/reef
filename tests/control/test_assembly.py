"""Tests for service-worker assembly extracted from ``Dispatcher.__init__`` (Part of #2171)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from threading import Lock

import pytest

from reef.artifact.backend import ArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import (
    AssembledWorkers,
    assemble_control_publisher,
    assemble_dispatcher,
    assemble_service_workers,
    assemble_training_workers,
)
from reef.control.recipe.rounds.loop import RoundActivation
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.factory import ScenarioFactory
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
from reef.control.workers.work_retention import EndedWorkSweeper
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.inference.null import NullInferenceRuntime
from reef.observability.base import NullExperimentTracker
from reef.storage.coordination.store import Coordination
from reef.storage.data.store import DataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubTrainingComponent


class AssemblyRuntime(NullInferenceRuntime):
    """An inference runtime that serves requests exactly when ``serves`` is true."""

    def __init__(self, *, serves: bool) -> None:
        self.serves = serves

    @property
    def serves_requests(self) -> bool:
        return self.serves

    @property
    def inference_timeout_s(self) -> float:
        return 42.0


class RecordingControlTarget(
    ScenarioLifecycle,
    StoreChanges,
    ControlInstance,
    ItemSync,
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

    def scenario_committed(self, instance: Scenario, *, publish_served: bool = True) -> None:
        return

    def trainers_resumed(self, instance: Scenario) -> None:
        return

    def close_replaced(self, instance: Scenario) -> None:
        return

    def unload_if_idle(self, scenario: str) -> bool:
        return False

    def retry_owner_copies(self) -> None:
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


@dataclass(frozen=True)
class AssemblyContext:
    """Explicitly typed inputs for calling ``assemble_service_workers`` in unit tests.

    Values: each field holds the exact contract object accepted by ``assemble_service_workers``;
    ``data_store`` is ``None`` without a data store.
    Purpose: ``build_assembly_context`` produces it and test functions pass its fields to ``assemble_service_workers``.
    """

    workers: ServiceWorkers
    services: ServiceSet
    coordination: Coordination
    live: LiveObjects
    registry: ScenarioRegistry
    access: ScenarioAccess
    backend_factory: ArtifactBackend
    record_retention_lock: Lock
    local_workers: LocalTrainingWorkers
    data_store: DataStore | None
    target: RecordingControlTarget


def build_assembly_context(
    components: frozenset[str],
    *,
    live: LiveObjects | None = None,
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
    registry = ScenarioRegistry(factory, lifecycle=target, queue=coordination.work_queue, work_retention_seconds=60.0)
    access = ScenarioAccess(registry, runs_control=services.runs_control)
    local_workers = LocalTrainingWorkers(registry, TrainingErrors(), held=True)
    return AssemblyContext(
        workers=ServiceWorkers(),
        services=services,
        coordination=coordination,
        live=active_live,
        registry=registry,
        access=access,
        backend_factory=backend,
        record_retention_lock=Lock(),
        local_workers=local_workers,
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
        live=context.live,
        registry=context.registry,
        access=context.access,
        backend_factory=context.backend_factory,
        record_retention_lock=context.record_retention_lock,
        local_artifact_dir=None,
        publisher=publisher,
        work_retention_seconds=60.0,
        data_store=context.data_store,
        store_changes=context.target,
        item_sync=context.target,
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
        types = worker_types(context.workers)
        assert ServedModelsPublisher in types
        assert StoreChangesWatcher in types
        assert EndedWorkSweeper in types
        assert DataSyncWorker in types
        assert DeletedScenarioFollower not in types
    finally:
        context.workers.stop()

    from typing import cast

    assert (
        AssembledWorkers(
            publisher=assembled.publisher, sweeper=assembled.sweeper, round_loop=assembled.round_loop
        ).serving_worker
        is None
    )
    with pytest.raises(TypeError, match="serving_worker must be a ServingWorker or None"):
        AssembledWorkers(serving_worker=cast(ServingWorker, "not-a-worker"))


def test_assemble_non_control_registers_the_follower_and_inference() -> None:
    live = LiveObjects(runtime=AssemblyRuntime(serves=True))
    context = build_assembly_context(frozenset({"inference"}), live=live)
    assembled = call_assemble_service_workers(context)
    assert assembled.publisher is None
    assert assembled.sweeper is None
    assert isinstance(assembled.serving_worker, ServingWorker)
    types = worker_types(context.workers)
    assert DeletedScenarioFollower in types
    assert ServingWorker in types
    assert ServedModelsPublisher not in types


def test_assemble_inference_skips_serving_worker_when_runtime_cannot_serve() -> None:
    live = LiveObjects(runtime=AssemblyRuntime(serves=False))
    context = build_assembly_context(frozenset({"inference"}), live=live)
    assembled = call_assemble_service_workers(context)
    assert assembled.serving_worker is None
    assert worker_types(context.workers) == [DeletedScenarioFollower]


def test_control_lease_loss_stops_an_assembled_dispatcher() -> None:
    with assemble_dispatcher(
        scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination(), components=frozenset({"control"})
    ).start() as dispatcher:
        dispatcher.lifecycle.control_lease_lost()
        assert dispatcher.lifecycle.lease_lost.is_set()
        assert not dispatcher.lifecycle.local_workers.cycles_run()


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


@pytest.mark.integration
@pytest.mark.parametrize("restart", [False, True])
def test_an_idle_follower_retries_checkout_cleanup_after_the_last_reader_exits(tmp_path, restart):
    import os

    from reef.artifact.git_lfs import GitLFSRepositoryBackend
    from reef.artifact.git_lfs_cache import forget_checkout, lock_marker

    if os.name == "nt":
        pytest.skip("cross-process checkout locks use flock")

    cache = tmp_path / "cache"
    backends = GitLFSRepositoryBackend.factory(tmp_path / "remote.git", work_dir=tmp_path / "work", cache_dir=cache)
    with assemble_dispatcher(
        backends,
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        components=frozenset({"harness"}),
    ) as dispatcher:
        queue, registry = dispatcher.coordination.work_queue, dispatcher.lifecycle.registry
        follower = DeletedScenarioFollower(queue, registry)
        entry = cache / ("a" * 40)
        marker = cache / ".checkouts" / entry.name
        entry.mkdir(parents=True)
        marker.parent.mkdir(exist_ok=True)
        # An inherited reader can outlive the path that pinned it, then exit without a Python finalizer.
        reader = lock_marker(marker)
        try:
            forget_checkout(entry)
            follower.run_round()
            assert entry.is_dir() and marker.stat().st_size
        finally:
            os.close(reader)
        if restart:
            follower = DeletedScenarioFollower(queue, registry)
        follower.run_round()
        assert not entry.exists() and not marker.exists()

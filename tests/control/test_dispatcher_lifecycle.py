"""Lifecycle tests for explicit Dispatcher.start() and context manager support (Part of #2171)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Lock, Thread, current_thread, main_thread

import pytest
from tests.support.component_trainers import HARNESS, WEIGHTS, ComponentJobs, two_trainer_live, two_trainer_recipe
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control import dispatcher as dispatcher_module
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activations import EvaluationActivations
from reef.control.scenario.live_objects import LiveObjects
from reef.control.workers import training
from reef.control.workers.store_changes import ScenarioWork
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def make_dispatcher(tmp_path: Path) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    )


@pytest.mark.unit
@pytest.mark.parametrize("hold_local_cycles", [False, True])
@pytest.mark.parametrize("fail_launch", [False, True])
def test_preloaded_training_waits_for_control_start(
    tmp_path: Path, hold_local_cycles: bool, fail_launch: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    with assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=two_trainer_live({name: ComponentJobs(name, tmp_path / "candidates") for name in (WEIGHTS, HARNESS)}),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(two_trainer_recipe()),
        hold_local_cycles=hold_local_cycles,
    ) as dispatcher:
        dispatcher.lifecycle.registry.get_or_create("math")
        assert not dispatcher.lifecycle.local_workers.workers
        dispatcher.open_local_cycles()
        assert not dispatcher.lifecycle.local_workers.cycles_run()
        if not fail_launch:
            dispatcher.start()
            assert dispatcher.lifecycle.local_workers.cycles_run() is not hold_local_cycles
            if hold_local_cycles:
                dispatcher.open_local_cycles()
            assert dispatcher.lifecycle.local_workers.cycles_run()
            assert len(dispatcher.lifecycle.local_workers.workers) == 2
            return
        if hold_local_cycles:
            dispatcher.start()
            assert dispatcher.coordination.control_lease.current() is not None
            assert not dispatcher.lifecycle.local_workers.cycles_run()

        class FailedSecondTrainer(Thread):
            def start(self) -> None:
                if len(dispatcher.lifecycle.local_workers.workers) == 2:
                    assert dispatcher.lifecycle.local_workers.phase != "running"
                    raise RuntimeError("cannot start trainer")
                super().start()

        with monkeypatch.context() as patch:
            patch.setattr(training, "Thread", FailedSecondTrainer)
            with pytest.raises(RuntimeError, match="cannot start trainer"):
                if hold_local_cycles:
                    dispatcher.open_local_cycles()
                else:
                    dispatcher.start()
        assert not dispatcher.lifecycle.local_workers.cycles_run()
        if hold_local_cycles:
            dispatcher.open_local_cycles()
            assert dispatcher.lifecycle.local_workers.cycles_run()
            assert len(dispatcher.lifecycle.local_workers.workers) == 2
        else:
            assert dispatcher.closed
            assert dispatcher.lifecycle.publisher is not None
            assert not dispatcher.lifecycle.publisher.held


@pytest.mark.unit
@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_dispatcher_rejects_invalid_idle_intervals_before_start(idle_dispatcher: Dispatcher, timeout: float) -> None:
    with pytest.raises(ValueError, match="scenario_idle_unload_seconds"):
        replace(idle_dispatcher, scenario_idle_unload_seconds=timeout)


@pytest.mark.unit
def test_scenario_work_rejects_workers_for_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first") as first,
        make_dispatcher(tmp_path / "second") as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        ScenarioWork(
            first.lifecycle.access, first.coordination.work_queue, second.lifecycle.local_workers, first.data.store
        )


@pytest.mark.unit
def test_activation_rejects_serving_from_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first") as first,
        make_dispatcher(tmp_path / "second") as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        EvaluationActivations(first.lifecycle.access, second.serving, Lock())


@pytest.mark.unit
def test_dispatcher_assembly_starts_no_threads_or_workers(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    try:
        assert dispatcher.started is False
        assert dispatcher.closed is False
        assert dispatcher.workers.started is False
        assert dispatcher.lifecycle.publisher is not None
        assert dispatcher.lifecycle.publisher.thread is None
        assert dispatcher.background_threads.preload_thread is None
        assert dispatcher.background_threads.metrics_thread is None
        assert dispatcher.background_threads.idle_unload_thread is None

        assert dispatcher.coordination.control_lease.current() is None
        returned = dispatcher.start()
        assert dispatcher.coordination.control_lease.current() is not None
        assert returned is dispatcher
        assert dispatcher.started is True
        assert dispatcher.workers.started is True
        publisher_thread = dispatcher.lifecycle.publisher.thread
        assert publisher_thread is not None
        preload = dispatcher.background_threads.preload_thread
        assert preload is not None

        # A second start() call is idempotent and keeps the same threads.
        assert dispatcher.start() is dispatcher
        assert dispatcher.background_threads.preload_thread is preload
        assert dispatcher.lifecycle.publisher.thread is publisher_thread
    finally:
        dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_context_manager_closes_without_starting(tmp_path: Path) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        assert dispatcher.started is False
        assert dispatcher.workers.started is False
        assert dispatcher.lifecycle.publisher is not None
        assert dispatcher.lifecycle.publisher.thread is None
        assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.unit
def test_dispatcher_closes_a_deployment_data_store_apart_from_the_scenario_storage(tmp_path: Path) -> None:
    storage = SQLiteScenarioStorage(tmp_path / "records")
    data = SQLiteDataStore(tmp_path / "data", storage.task_files)
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=LiveObjects(data_store=data),
        scenario_storage=storage,
        coordination=memory_coordination(),
    )

    assert dispatcher.job_directory_store is data
    dispatcher.close()

    assert data.connection is None
    assert storage.data.connection is None


@pytest.mark.unit
def test_dispatcher_leaves_a_caller_owned_scenario_data_store_open_without_live_data_store(tmp_path: Path) -> None:
    task_files = LocalTaskFileStore(tmp_path / "files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    storage = SQLiteScenarioStorage(tmp_path / "records", task_files=task_files, data=data)
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        scenario_storage=storage,
        coordination=memory_coordination(),
    )

    try:
        assert dispatcher.job_directory_store is data
        dispatcher.close()
        assert data.connection is not None
    finally:
        data.close()
        task_files.close()


@pytest.mark.unit
def test_dispatcher_start_failure_closes_and_is_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None
    publisher_threads_during_discovery: list[Thread | None] = []

    def fail_registrations() -> list[str]:
        assert dispatcher.lifecycle.publisher is not None
        publisher_threads_during_discovery.append(dispatcher.lifecycle.publisher.thread)
        raise RuntimeError("list registrations failed")

    monkeypatch.setattr(dispatcher.backend_factory, "list_registrations", fail_registrations)
    with pytest.raises(RuntimeError, match="list registrations failed"):
        dispatcher.start()

    assert len(publisher_threads_during_discovery) == 1
    assert publisher_threads_during_discovery[0] is not None
    assert not publisher_threads_during_discovery[0].is_alive()
    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.thread is None
    assert dispatcher.lifecycle.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_start_failure_after_preload_stops_started_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None

    def fail_workers() -> None:
        assert dispatcher.coordination.control_lease.current() is not None
        dispatcher.open_local_cycles()
        assert not dispatcher.lifecycle.local_workers.cycles_run()
        raise RuntimeError("worker start failed")

    monkeypatch.setattr(dispatcher.workers, "start", fail_workers)
    with pytest.raises(RuntimeError, match="worker start failed"):
        dispatcher.start()

    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.background_threads.preload_thread is not None
    assert not dispatcher.background_threads.preload_thread.is_alive()
    assert dispatcher.lifecycle.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_thread_start_failure_cleans_up_without_joining_unstarted_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None

    class FailingThread(Thread):
        def start(self) -> None:
            raise RuntimeError("cannot start thread")

    monkeypatch.setattr(dispatcher_module, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="cannot start thread"):
        dispatcher.start()

    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.unit
def test_dispatcher_close_runs_the_later_steps_after_the_experiment_reports_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path)
    closed: list[str] = []
    close_reports = dispatcher.lifecycle.registry.experiment_reports.close
    close_coordination = dispatcher.coordination.close

    def fail_after_close() -> None:
        close_reports()
        raise RuntimeError("the reports did not close")

    def record_close() -> None:
        close_coordination()
        closed.append("coordination")

    monkeypatch.setattr(dispatcher.lifecycle.registry.experiment_reports, "close", fail_after_close)
    monkeypatch.setattr(dispatcher.coordination, "close", record_close)
    with pytest.raises(RuntimeError, match="the reports did not close"):
        dispatcher.close()
    assert closed == ["coordination"]


@pytest.mark.unit
def test_dispatcher_close_skips_unstarted_background_thread(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None
    dispatcher.background_threads.preload_thread = Thread(target=lambda: None, name="reef-preload-unstarted")
    dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.unit
def test_dispatcher_close_skips_unstarted_local_worker_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    from reef.control.workers.training import LocalBackendWorker

    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None
    unstarted = LocalBackendWorker(ready=Event(), thread=Thread(target=lambda: None, name="reef-local-unstarted"))
    monkeypatch.setattr(dispatcher.lifecycle.local_workers, "begin_close", lambda: (unstarted,))
    dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.unit
def test_scenario_serving_publishes_once_on_activate_and_set_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=two_trainer_live({name: ComponentJobs(name, tmp_path / "candidates") for name in (WEIGHTS, HARNESS)}),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(two_trainer_recipe()),
    ) as dispatcher:
        dispatcher.start()
        current = dispatcher.lifecycle.registry.get_or_create("math")
        root_id = current.artifact_status()[WEIGHTS]["active"]
        assert root_id is not None
        assert dispatcher.lifecycle.publisher is not None
        calls: list[str] = []
        real_publish = dispatcher.lifecycle.publisher.publish

        def tracked_publish(scenario, **kwargs) -> None:
            if current_thread() is main_thread():
                calls.append(scenario.name)
            real_publish(scenario, **kwargs)

        monkeypatch.setattr(dispatcher.lifecycle.publisher, "publish", tracked_publish)

        dispatcher.serving.activate("math", root_id, WEIGHTS)
        assert calls == ["math"]
        calls.clear()
        dispatcher.serving.set_served("math", {root_id: 100}, WEIGHTS)
        assert calls == ["math"]
        calls.clear()
        dispatcher.serving.set_served("math", {})
        assert calls == ["math"]
        calls.clear()
        dispatcher.lifecycle.scenario_committed(current)
        assert calls == ["math"]

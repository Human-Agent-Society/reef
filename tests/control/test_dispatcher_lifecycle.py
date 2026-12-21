"""Lifecycle tests for explicit Dispatcher.start() and context manager support (Part of #2171)."""

from __future__ import annotations

from pathlib import Path
from threading import Lock, Thread

import pytest

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control import dispatcher as dispatcher_module
from reef.control.dispatcher import Dispatcher, build_default_dispatcher
from reef.control.operations.evaluation_activations import EvaluationActivations
from reef.control.workers.store_changes import ScenarioWork
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def make_dispatcher(tmp_path: Path, *, start: bool) -> Dispatcher:
    return Dispatcher(
        InMemoryRepositoryBackend.factory(),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        start=start,
    )


@pytest.mark.unit
def test_scenario_work_rejects_workers_for_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first", start=False) as first,
        make_dispatcher(tmp_path / "second", start=False) as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        ScenarioWork(first.access, first.queue, second.local_workers, first.data_store)


@pytest.mark.unit
def test_activation_rejects_serving_from_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first", start=False) as first,
        make_dispatcher(tmp_path / "second", start=False) as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        EvaluationActivations(first.access, second.serving, Lock())


@pytest.mark.unit
def test_dispatcher_start_false_starts_no_threads_or_workers(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    try:
        assert dispatcher.started is False
        assert dispatcher.closed is False
        assert dispatcher.workers.started is False
        assert dispatcher.publisher is not None
        assert dispatcher.publisher.thread is None
        assert dispatcher.background_threads.preload_thread is None
        assert dispatcher.background_threads.metrics_thread is None
        assert dispatcher.background_threads.idle_unload_thread is None

        returned = dispatcher.start()
        assert returned is dispatcher
        assert dispatcher.started is True
        assert dispatcher.workers.started is True
        publisher_thread = dispatcher.publisher.thread
        assert publisher_thread is not None
        preload = dispatcher.background_threads.preload_thread
        assert preload is not None

        # A second start() call is idempotent and keeps the same threads.
        assert dispatcher.start() is dispatcher
        assert dispatcher.background_threads.preload_thread is preload
        assert dispatcher.publisher.thread is publisher_thread
    finally:
        dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_context_manager_closes_without_starting(tmp_path: Path) -> None:
    with make_dispatcher(tmp_path, start=False) as dispatcher:
        assert dispatcher.started is False
        assert dispatcher.workers.started is False
        assert dispatcher.publisher is not None
        assert dispatcher.publisher.thread is None
        assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.closed is True
    assert dispatcher.publisher.held is False


@pytest.mark.unit
def test_dispatcher_start_failure_closes_and_is_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    assert dispatcher.publisher is not None
    publisher_threads_during_discovery: list[Thread | None] = []

    def fail_registrations() -> list[str]:
        assert dispatcher.publisher is not None
        publisher_threads_during_discovery.append(dispatcher.publisher.thread)
        raise RuntimeError("list registrations failed")

    monkeypatch.setattr(dispatcher.backend_factory, "list_registrations", fail_registrations)
    with pytest.raises(RuntimeError, match="list registrations failed"):
        dispatcher.start()

    assert len(publisher_threads_during_discovery) == 1
    assert publisher_threads_during_discovery[0] is not None
    assert not publisher_threads_during_discovery[0].is_alive()
    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.publisher.thread is None
    assert dispatcher.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_start_failure_after_preload_stops_started_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    assert dispatcher.publisher is not None

    def fail_workers() -> None:
        raise RuntimeError("worker start failed")

    monkeypatch.setattr(dispatcher.workers, "start", fail_workers)
    with pytest.raises(RuntimeError, match="worker start failed"):
        dispatcher.start()

    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.background_threads.preload_thread is not None
    assert not dispatcher.background_threads.preload_thread.is_alive()
    assert dispatcher.publisher.held is False
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_thread_start_failure_cleans_up_without_joining_unstarted_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    assert dispatcher.publisher is not None

    class FailingThread(Thread):
        def start(self) -> None:
            raise RuntimeError("cannot start thread")

    monkeypatch.setattr(dispatcher_module, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="cannot start thread"):
        dispatcher.start()

    assert dispatcher.started is False
    assert dispatcher.closed is True
    assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.publisher.held is False


@pytest.mark.unit
def test_dispatcher_close_skips_unstarted_background_thread(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    assert dispatcher.publisher is not None
    dispatcher.background_threads.preload_thread = Thread(target=lambda: None, name="reef-preload-unstarted")
    dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.publisher.held is False


@pytest.mark.unit
def test_dispatcher_close_skips_unstarted_local_worker_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    from reef.control.workers.training import LocalBackendWorker

    dispatcher = make_dispatcher(tmp_path, start=False)
    assert dispatcher.publisher is not None
    unstarted = LocalBackendWorker(ready=Event(), thread=Thread(target=lambda: None, name="reef-local-unstarted"))
    monkeypatch.setattr(dispatcher.local_workers, "begin_close", lambda: (unstarted,))
    dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.publisher.held is False


@pytest.mark.unit
def test_build_default_dispatcher_respects_start_flag(tmp_path: Path) -> None:
    with build_default_dispatcher(
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        start=False,
    ) as dispatcher:
        assert dispatcher.started is False
        assert dispatcher.workers.started is False
        assert dispatcher.publisher is not None
        assert dispatcher.publisher.thread is None
        dispatcher.start()
        assert dispatcher.started is True
        assert dispatcher.workers.started is True
        assert dispatcher.publisher.thread is not None

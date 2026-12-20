"""Lifecycle tests for explicit Dispatcher.start() and context manager support (Part of #2171)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.dispatcher import Dispatcher, build_default_dispatcher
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
def test_dispatcher_start_false_starts_no_threads_or_workers(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path, start=False)
    try:
        assert dispatcher.started is False
        assert dispatcher.closed is False
        assert dispatcher.workers.started is False
        assert dispatcher.background_threads.preload_thread is None
        assert dispatcher.background_threads.metrics_thread is None
        assert dispatcher.background_threads.idle_unload_thread is None

        returned = dispatcher.start()
        assert returned is dispatcher
        assert dispatcher.started is True
        assert dispatcher.workers.started is True
        preload = dispatcher.background_threads.preload_thread
        assert preload is not None

        # A second start() call is idempotent and keeps the same thread.
        assert dispatcher.start() is dispatcher
        assert dispatcher.background_threads.preload_thread is preload
    finally:
        dispatcher.close()

    assert dispatcher.closed is True
    with pytest.raises(RuntimeError, match="dispatcher is closed"):
        dispatcher.start()


@pytest.mark.unit
def test_dispatcher_context_manager_closes_without_starting(tmp_path: Path) -> None:
    with make_dispatcher(tmp_path, start=False) as dispatcher:
        assert dispatcher.started is False
        assert dispatcher.workers.started is False
        assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.closed is True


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
        dispatcher.start()
        assert dispatcher.started is True
        assert dispatcher.workers.started is True

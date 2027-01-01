"""Lifecycle tests for explicit Dispatcher.start() and context manager support (Part of #2171)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Lock, Thread, current_thread, main_thread
from types import SimpleNamespace
from typing import Any

import pytest
from tests.support.component_trainers import HARNESS, WEIGHTS, ComponentJobs, two_trainer_live
from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control import dispatcher as dispatcher_module
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activations import EvaluationActivations
from reef.control.scenario import registry as registry_module
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registry import QUEUE_RETRY_SECONDS, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.workers import training
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.store_changes import ScenarioWork
from reef.core.work.scenario import DELETE_KIND, DELETES_QUEUE, ScenarioCleanupResult
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def make_dispatcher(tmp_path: Path, *, work_retention_seconds: float = 3600.0) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        work_retention_seconds=work_retention_seconds,
    )


@pytest.mark.integration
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
        hold_local_cycles=hold_local_cycles,
    ) as dispatcher:
        # Each scenario has a trainer for each of its two components.
        dispatcher.lifecycle.registry.get_or_create("math")
        dispatcher.lifecycle.registry.get_or_create("code")
        assert not dispatcher.lifecycle.local_workers.workers
        dispatcher.open_local_cycles()
        assert not dispatcher.lifecycle.local_workers.cycles_run()
        if not fail_launch:
            dispatcher.start()
            assert dispatcher.lifecycle.local_workers.cycles_run() is not hold_local_cycles
            if hold_local_cycles:
                dispatcher.open_local_cycles()
            assert dispatcher.lifecycle.local_workers.cycles_run()
            assert len(dispatcher.lifecycle.local_workers.workers) == 4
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
            assert len(dispatcher.lifecycle.local_workers.workers) == 4
        else:
            assert dispatcher.closed
            assert dispatcher.lifecycle.publisher is not None
            assert not dispatcher.lifecycle.publisher.held


@pytest.mark.property
@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_dispatcher_rejects_invalid_idle_intervals_before_start(idle_dispatcher: Dispatcher, timeout: float) -> None:
    for scale in (0.001, 1, 3600):
        with pytest.raises(ValueError, match="scenario_idle_unload_seconds"):
            replace(idle_dispatcher, scenario_idle_unload_seconds=timeout * scale)
        configured = replace(idle_dispatcher, scenario_idle_unload_seconds=scale)
        assert configured.scenario_idle_unload_seconds == scale


@pytest.mark.integration
def test_scenario_work_rejects_workers_for_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first") as first,
        make_dispatcher(tmp_path / "second") as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        ScenarioWork(
            first.lifecycle.access, first.coordination.work_queue, second.lifecycle.local_workers, first.data.store
        )


@pytest.mark.integration
def test_activation_rejects_serving_from_another_registry(tmp_path: Path) -> None:
    with (
        make_dispatcher(tmp_path / "first") as first,
        make_dispatcher(tmp_path / "second") as second,
        pytest.raises(ValueError, match="same scenario registry"),
    ):
        EvaluationActivations(first.lifecycle.access, second.serving, Lock())


@pytest.mark.integration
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


@pytest.mark.integration
def test_dispatcher_context_manager_closes_without_starting(tmp_path: Path) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        assert dispatcher.started is False
        assert dispatcher.workers.started is False
        assert dispatcher.lifecycle.publisher is not None
        assert dispatcher.lifecycle.publisher.thread is None
        assert dispatcher.background_threads.preload_thread is None
    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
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


@pytest.mark.integration
def test_dispatcher_close_skips_unstarted_background_thread(tmp_path: Path) -> None:
    dispatcher = make_dispatcher(tmp_path)
    assert dispatcher.lifecycle.publisher is not None
    dispatcher.background_threads.preload_thread = Thread(target=lambda: None, name="reef-preload-unstarted")
    dispatcher.close()

    assert dispatcher.closed is True
    assert dispatcher.lifecycle.publisher.held is False


@pytest.mark.integration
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


@pytest.mark.integration
def test_scenario_serving_publishes_once_on_activate_and_set_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=two_trainer_live({name: ComponentJobs(name, tmp_path / "candidates") for name in (WEIGHTS, HARNESS)}),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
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


class MarkReads:
    """The clocks of ``registry``, and its reads of the deletion mark in the artifact store.

    ``now`` is the wall time that the registry sees, ``elapsed`` its monotonic time, and ``queue_now`` the time of its
    work queue (``WorkQueue.current_time``). ``scenarios`` names the scenario of each read, in order.
    ``backends`` is the artifact backend of the registry, and ``has_mark`` its own read, which ``read`` counts.
    Purpose: a test moves ``now``, and learns when the deletes queue answered in place of the artifact store.
    """

    def __init__(self, registry: ScenarioRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = time.time()
        self.elapsed = time.monotonic()
        self.queue_now = time.time()
        self.scenarios: list[str] = []
        self.backends = registry.factory.backend_factory
        self.has_mark = self.backends.has_archived_registration
        monkeypatch.setattr(self.backends, "has_archived_registration", self.read)
        monkeypatch.setattr(
            registry_module, "time", SimpleNamespace(time=lambda: self.now, monotonic=lambda: self.elapsed)
        )
        monkeypatch.setattr(registry.queue, "current_time", lambda: self.queue_now)

    def read(self, scenario: str) -> bool:
        self.scenarios.append(scenario)
        return self.has_mark(scenario)


@pytest.mark.integration
def test_the_deletes_queue_answers_for_a_loaded_scenario_until_it_holds_an_item_or_the_mark_read_is_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        registry, queue = dispatcher.lifecycle.registry, dispatcher.coordination.work_queue
        reads = MarkReads(registry, monkeypatch)
        assert not registry.was_deleted("math") and not registry.was_deleted("math")
        assert reads.scenarios == ["math", "math"], "the queue answered for a scenario that is not loaded"
        assert registry.get_or_create("math") is not None
        reads.scenarios.clear()
        assert not any(registry.was_deleted("math") for _ in range(3))
        assert reads.scenarios == ["math"]
        for step, read_count in ((59.0, 1), (1.0, 2), (-5.0, 3)):
            reads.now += step
            assert not registry.was_deleted("math")
            assert len(reads.scenarios) == read_count, f"after a step of {step} seconds"
        # 75 seconds pass, and the wall clock steps back by 30 of them.
        reads.now, reads.elapsed = reads.now + 45.0, reads.elapsed + 75.0
        assert not registry.was_deleted("math")
        assert len(reads.scenarios) == 4, "the queue answered after a wall clock that stepped back"

        with monkeypatch.context() as patch:
            failed_reads: list[str] = []

            def failed_read(*args, **kwargs):
                failed_reads.append("items")
                raise OSError("the queue is not reachable")

            patch.setattr(queue, "items", failed_read)
            assert not registry.was_deleted("math") and not registry.was_deleted("math")
            assert len(reads.scenarios) == 6, "the artifact store did not answer for the queue"
            # A failed read of the queue costs its retries, so the next checks read the artifact store alone.
            assert failed_reads == ["items"]
            reads.elapsed += QUEUE_RETRY_SECONDS
            assert not registry.was_deleted("math")
            assert failed_reads == ["items", "items"] and len(reads.scenarios) == 7
        reads.elapsed += QUEUE_RETRY_SECONDS

        # The delete of another process stops between its cleanup item and its mark, then goes on.
        request_cleanup(queue, "math")
        assert not registry.was_deleted("math") and not registry.was_deleted("math")
        assert len(reads.scenarios) == 9
        reads.backends.archive_registration("math")
        assert registry.was_deleted("math")


@pytest.mark.integration
@pytest.mark.parametrize("step_seconds", [60.0, -1.0])
def test_the_deletes_queue_does_not_answer_after_a_step_of_its_own_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step_seconds: float
) -> None:
    """The retention of the queue's items uses the queue's clock, such as the clock of a database server. When it
    steps forward, a sweep can remove a cleanup item while the clocks of this host say that the mark read is recent."""
    with make_dispatcher(tmp_path) as dispatcher:
        registry = dispatcher.lifecycle.registry
        reads = MarkReads(registry, monkeypatch)
        assert registry.get_or_create("math") is not None
        reads.scenarios.clear()
        assert not registry.was_deleted("math") and not registry.was_deleted("math")
        assert reads.scenarios == ["math"]
        reads.queue_now += step_seconds
        assert not registry.was_deleted("math")
        assert reads.scenarios == ["math", "math"]


@pytest.mark.integration
def test_a_follower_drops_a_scenario_whose_mark_the_cached_answer_does_not_show_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        registry = dispatcher.lifecycle.registry
        reads = MarkReads(registry, monkeypatch)
        assert registry.get_or_create("math") is not None
        assert not registry.was_deleted("math")
        # The cleanup item of the delete already left the queue, so the queue still answers for the scenario.
        reads.backends.archive_registration("math")
        assert not registry.was_deleted("math")
        assert registry.drop_deleted("math") and registry.get_optional("math") is None


@pytest.mark.integration
@pytest.mark.parametrize("leave", [ScenarioRegistry.unload, ScenarioRegistry.remove])
def test_the_artifact_store_answers_for_a_scenario_that_is_not_loaded_any_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leave: Callable[[ScenarioRegistry, str], Scenario | None]
) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        registry = dispatcher.lifecycle.registry
        reads = MarkReads(registry, monkeypatch)
        assert registry.get_or_create("math") is not None
        assert not registry.was_deleted("math")
        with registry.lock_for("math"):
            left = leave(registry, "math")
        assert left is not None
        left.close()
        reads.scenarios.clear()
        assert not registry.was_deleted("math")
        assert reads.scenarios == ["math"]


@pytest.mark.property
@pytest.mark.parametrize("work_retention_seconds", [0.0, -1.0, float("nan")])
def test_the_registry_refuses_a_work_retention_that_is_not_positive(
    idle_dispatcher: Dispatcher, work_retention_seconds: float
) -> None:
    registry = idle_dispatcher.lifecycle.registry

    def with_retention(seconds):
        return ScenarioRegistry(
            registry.factory, lifecycle=registry.lifecycle, queue=registry.queue, work_retention_seconds=seconds
        )

    for scale in (0.001, 1, 3600):
        with pytest.raises(ValueError, match="work_retention_seconds is positive"):
            with_retention(work_retention_seconds * scale)
        assert 0 < with_retention(scale).queue_answer_seconds <= scale / 2


@pytest.mark.integration
@pytest.mark.parametrize("asleep_in", ["no read", "queue read", "mark read"])
@pytest.mark.parametrize("work_retention_seconds", [10.0, 3600.0])
def test_a_deleted_scenario_is_found_after_its_cleanup_item_left_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, work_retention_seconds: float, asleep_in: str
) -> None:
    """Another process deletes a scenario that this process holds loaded, and its cleanup item goes after the work
    retention. This process did not look meanwhile, or it slept through that time in its read of the queue or of the
    mark."""
    with make_dispatcher(tmp_path, work_retention_seconds=work_retention_seconds) as dispatcher:
        registry, queue = dispatcher.lifecycle.registry, dispatcher.coordination.work_queue
        reads = MarkReads(registry, monkeypatch)
        assert registry.get_or_create("math") is not None
        queue_items, has_mark = queue.items, reads.has_mark

        def delete_and_wait_for_the_retention() -> None:
            request_cleanup(queue, "math")
            reads.backends.archive_registration("math")
            item = queue.take(DELETES_QUEUE, "sweep", (DELETE_KIND,))
            assert item is not None
            queue.finish(DELETES_QUEUE, item.id, "sweep", ScenarioCleanupResult(True, ("archived",)).to_json())
            queue.maintenance.delete_final(finished_before=time.time() + 1)
            assert queue_items(DELETES_QUEUE) == ()
            reads.now += work_retention_seconds

        if asleep_in == "mark read":

            def slow_mark_read(scenario: str) -> bool:
                deleted = has_mark(scenario)
                delete_and_wait_for_the_retention()
                reads.has_mark = has_mark
                return deleted

            reads.has_mark = slow_mark_read
        assert not registry.was_deleted("math")
        if asleep_in == "queue read":

            def slow_queue_read(*args, **kwargs):
                delete_and_wait_for_the_retention()
                return queue_items(*args, **kwargs)

            monkeypatch.setattr(queue, "items", slow_queue_read)
        elif asleep_in == "no read":
            delete_and_wait_for_the_retention()
        assert registry.was_deleted("math")


@pytest.mark.unit
def test_preload_scenarios_prioritizes_requested_scenario_and_stops_when_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prioritize_preload`` moves a queued scenario ahead of untouched scenarios without double-loading it, and
    preload exits promptly once ``local_workers.closed`` is set."""
    from threading import Event

    with make_dispatcher(tmp_path) as dispatcher:
        loaded_order: list[str] = []
        entered_first = Event()
        release_first = Event()
        real_get_or_create = dispatcher.lifecycle.registry.get_or_create

        def tracked_get_or_create(scenario: str, *args: Any, **kwargs: Any) -> Scenario | None:
            loaded_order.append(scenario)
            if scenario == "s0":
                entered_first.set()
                assert release_first.wait(timeout=10)
            return real_get_or_create(scenario, *args, **kwargs)

        monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", tracked_get_or_create)
        preload = Thread(
            target=dispatcher.lifecycle.preload_scenarios,
            args=(("s0", "s1", "s2", "s3"),),
            daemon=True,
        )
        preload.start()
        assert entered_first.wait(timeout=10)
        dispatcher.lifecycle.prioritize_preload("s3")
        dispatcher.lifecycle.prioritize_preload("s3")
        dispatcher.lifecycle.prioritize_preload("unknown")
        release_first.set()
        preload.join(timeout=10)
        assert not preload.is_alive()
        assert loaded_order == ["s0", "s3", "s1", "s2"]

        # Closing stops preload before loading the remaining queued scenarios.
        loaded_order.clear()

        def closing_get_or_create(scenario: str, *args: Any, **kwargs: Any) -> Scenario | None:
            loaded_order.append(scenario)
            if scenario == "s0":
                dispatcher.lifecycle.local_workers.closed.set()
            return real_get_or_create(scenario, *args, **kwargs)

        monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", closing_get_or_create)
        try:
            dispatcher.lifecycle.preload_scenarios(("s0", "s4", "s5"))
            assert loaded_order == ["s0"]
        finally:
            dispatcher.lifecycle.local_workers.closed.clear()


@pytest.mark.unit
def test_preload_scenarios_preserves_priority_during_capacity_retry_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deferred preload entries and priority requests made during the pass or capacity-retry wait are retained and
    honored on the next pass without needing another client retry."""
    from reef.control.dispatcher_lifecycle import PRELOAD_RETRY_SECONDS
    from reef.core.errors import ScenarioCapacityFullError

    with make_dispatcher(tmp_path) as dispatcher:
        attempts: list[tuple[int, str]] = []
        current_pass = 0
        retry_waits: list[float] = []
        real_get_or_create = dispatcher.lifecycle.registry.get_or_create

        def rejecting_first_pass(scenario: str, *args: Any, **kwargs: Any) -> Scenario | None:
            attempts.append((current_pass, scenario))
            if current_pass == 0:
                if scenario == "C":
                    # Prioritizing an already-deferred scenario during pass 0 queues it for pass 1 without double-try.
                    dispatcher.lifecycle.prioritize_preload("A")
                raise ScenarioCapacityFullError(f"full for {scenario}")
            return real_get_or_create(scenario, *args, **kwargs)

        def fake_wait(timeout: float | None = None) -> bool:
            nonlocal current_pass
            assert timeout == PRELOAD_RETRY_SECONDS
            retry_waits.append(timeout)
            dispatcher.lifecycle.prioritize_preload("B")
            current_pass += 1
            return False

        monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", rejecting_first_pass)
        monkeypatch.setattr(dispatcher.lifecycle.local_workers.closed, "wait", fake_wait)

        dispatcher.lifecycle.preload_scenarios(("A", "C", "B"))
        assert retry_waits == [PRELOAD_RETRY_SECONDS]
        assert attempts == [
            (0, "A"),
            (0, "C"),
            (0, "B"),
            (1, "A"),
            (1, "B"),
            (1, "C"),
        ]
        assert not dispatcher.lifecycle.preload_pending
        assert not dispatcher.lifecycle.preload_pending_set
        assert not dispatcher.lifecycle.preload_deferred_set
        assert not dispatcher.lifecycle.preload_priority
        assert not dispatcher.lifecycle.preload_priority_set
        assert dispatcher.lifecycle.preload_in_flight is None

        # Also verify pure retry-wait prioritization when no in-pass request occurred: deferred A,C,B retries B,A,C.
        attempts.clear()
        retry_waits.clear()
        current_pass = 0

        def rejecting_plain_pass(scenario: str, *args: Any, **kwargs: Any) -> Scenario | None:
            attempts.append((current_pass, scenario))
            if current_pass == 0:
                raise ScenarioCapacityFullError(f"full for {scenario}")
            return real_get_or_create(scenario, *args, **kwargs)

        monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", rejecting_plain_pass)
        dispatcher.lifecycle.preload_scenarios(("A", "C", "B"))
        assert retry_waits == [PRELOAD_RETRY_SECONDS]
        assert attempts == [
            (0, "A"),
            (0, "C"),
            (0, "B"),
            (1, "B"),
            (1, "A"),
            (1, "C"),
        ]
        assert dispatcher.lifecycle.preload_in_flight is None


@pytest.mark.unit
def test_preload_scenarios_retains_priority_recorded_during_in_flight_rejected_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Demand arriving while a scenario is dequeued and in flight survives its capacity deferral so it runs first
    on the next pass, and is cleared when a load finishes without deferral."""
    from reef.control.dispatcher_lifecycle import PRELOAD_RETRY_SECONDS
    from reef.core.errors import ScenarioCapacityFullError

    with make_dispatcher(tmp_path) as dispatcher:
        attempts: list[tuple[int, str]] = []
        current_pass = 0
        retry_waits: list[float] = []
        state_during_a: tuple[set[str], tuple[str, ...], str | None] | None = None
        real_get_or_create = dispatcher.lifecycle.registry.get_or_create

        def rejecting_in_flight_pass(scenario: str, *args: Any, **kwargs: Any) -> Scenario | None:
            nonlocal state_during_a
            attempts.append((current_pass, scenario))
            if current_pass == 0:
                if scenario == "B":
                    dispatcher.lifecycle.prioritize_preload("B")
                raise ScenarioCapacityFullError(f"full for {scenario}")
            if scenario == "B":
                # Demand arriving during a successful load must not linger once it finishes.
                dispatcher.lifecycle.prioritize_preload("B")
            elif scenario == "A":
                # Capture intermediate state instead of asserting here; preload_scenarios() catches Exception.
                state_during_a = (
                    set(dispatcher.lifecycle.preload_priority_set),
                    tuple(dispatcher.lifecycle.preload_priority),
                    dispatcher.lifecycle.preload_in_flight,
                )
            return real_get_or_create(scenario, *args, **kwargs)

        def fake_wait(timeout: float | None = None) -> bool:
            nonlocal current_pass
            assert timeout == PRELOAD_RETRY_SECONDS
            retry_waits.append(timeout)
            current_pass += 1
            return False

        monkeypatch.setattr(dispatcher.lifecycle.registry, "get_or_create", rejecting_in_flight_pass)
        monkeypatch.setattr(dispatcher.lifecycle.local_workers.closed, "wait", fake_wait)

        dispatcher.lifecycle.preload_scenarios(("A", "C", "B"))
        assert dispatcher.lifecycle.registry.preload_errors == {}
        assert retry_waits == [PRELOAD_RETRY_SECONDS]
        assert attempts == [
            (0, "A"),
            (0, "C"),
            (0, "B"),
            (1, "B"),
            (1, "A"),
            (1, "C"),
        ]
        assert state_during_a is not None
        priority_set_during_a, priority_during_a, in_flight_during_a = state_during_a
        assert "B" not in priority_set_during_a
        assert "B" not in priority_during_a
        assert in_flight_during_a == "A"
        assert not dispatcher.lifecycle.preload_pending
        assert not dispatcher.lifecycle.preload_pending_set
        assert not dispatcher.lifecycle.preload_deferred_set
        assert not dispatcher.lifecycle.preload_priority
        assert not dispatcher.lifecycle.preload_priority_set
        assert dispatcher.lifecycle.preload_in_flight is None


@pytest.mark.unit
def test_row_selection_notifies_on_starting_only_for_pending_or_starting_states() -> None:
    """``RowSelection.resolve`` invokes ``on_starting`` for ``pending`` and ``starting`` 503 responses while keeping
    ``Retry-After: 30``, and skips it for ``not_serving`` and ``failed``."""
    import asyncio
    from typing import cast

    from aiohttp import web

    from reef.core.errors import MissingResourceError
    from reef.inference.api.row_selection import RowSelection, StartingScenarioListener
    from reef.inference.api.served_models import NotServedError, ServedModelsCache
    from reef.inference.api.startup_status import StartupStatus

    class EmptyCache:
        def serving(self, scenario: str, *, refresh: bool = False) -> None:
            raise NotServedError(f"scenario {scenario!r} serves nothing")

    state_value = "starting"

    class StubStatus:
        def read(self, scenario: str, name: str, *, check_scenario: bool = True) -> dict[str, str]:
            return {"state": state_value, "error": "boom"}

    class RecordingListener(StartingScenarioListener):
        def __init__(self) -> None:
            self.scenarios: list[str] = []

        def scenario_starting(self, scenario: str) -> None:
            self.scenarios.append(scenario)

    listener = RecordingListener()
    selection = RowSelection(
        cast(ServedModelsCache, EmptyCache()),
        cast(StartupStatus, StubStatus()),
        on_starting=listener,
    )

    async def exercise() -> None:
        nonlocal state_value
        for next_state in ("pending", "starting"):
            state_value = next_state
            with pytest.raises(web.HTTPServiceUnavailable) as exc_info:
                await selection.resolve("late-scenario", {"model": "reef"}, name=None, refresh=False)
            assert exc_info.value.headers["Retry-After"] == "30"
        assert listener.scenarios == ["late-scenario", "late-scenario"]

        state_value = "not_serving"
        with pytest.raises(MissingResourceError):
            await selection.resolve("late-scenario", {"model": "reef"}, name=None, refresh=False)
        state_value = "failed"
        with pytest.raises(web.HTTPServiceUnavailable):
            await selection.resolve("late-scenario", {"model": "reef"}, name=None, refresh=False)
        assert listener.scenarios == ["late-scenario", "late-scenario"]

    asyncio.run(exercise())


@pytest.mark.unit
def test_preload_priority_listener_forwards_to_lifecycle_and_serving_worker() -> None:
    """``PreloadPriorityListener`` forwards demand to control preload and/or the serving worker when present."""
    from types import SimpleNamespace
    from typing import cast

    from reef.control.api.app import PreloadPriorityListener
    from reef.control.dispatcher_lifecycle import DispatcherLifecycle
    from reef.control.workers.serving import ServingWorker

    calls: list[tuple[str, str]] = []
    lifecycle = cast(
        DispatcherLifecycle, SimpleNamespace(prioritize_preload=lambda scenario: calls.append(("preload", scenario)))
    )
    worker = cast(
        ServingWorker, SimpleNamespace(prioritize_scenario=lambda scenario: calls.append(("serving", scenario)))
    )

    PreloadPriorityListener(lifecycle, worker).scenario_starting("s2")
    PreloadPriorityListener(None, worker).scenario_starting("s3")
    PreloadPriorityListener(lifecycle, None).scenario_starting("s4")
    assert calls == [("preload", "s2"), ("serving", "s2"), ("serving", "s3"), ("preload", "s4")]

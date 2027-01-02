"""Lifecycle tests for explicit Dispatcher.start() and context manager support (Part of #2171)."""

from __future__ import annotations

import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread, current_thread, main_thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import assemble_evaluations
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.evaluations.activation.activations import EvaluationActivations
from reef.control.scenario import registry as registry_module
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.registry import QUEUE_RETRY_SECONDS, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.workers import training
from reef.control.workers.scenario_deletes import request_cleanup
from reef.control.workers.store_changes import ScenarioWork
from reef.core import threads
from reef.core.work.scenario import DELETE_KIND, DELETES_QUEUE, ScenarioCleanupResult
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.component_trainers import HARNESS, WEIGHTS, ComponentJobs, two_trainer_live
from tests.support.coordination import memory_coordination
from tests.support.threads import FailingThread


def make_dispatcher(tmp_path: Path, *, work_retention_seconds: float = 3600.0) -> Dispatcher:
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        work_retention_seconds=work_retention_seconds,
    )


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 3), st.booleans(), st.booleans())
@example(2, False, False)
@example(2, True, False)
@example(2, False, True)
@example(2, True, True)
def test_preloaded_trainers_start_only_after_control_and_never_duplicate_on_retry(
    count: int, held: bool, fail_launch: bool
) -> None:
    with TemporaryDirectory() as root:
        tmp_path = Path(root)
        dispatcher = assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            live=two_trainer_live({name: ComponentJobs(name, tmp_path / "candidates") for name in (WEIGHTS, HARNESS)}),
            local_artifact_dir=tmp_path / "artifacts",
            scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
            coordination=memory_coordination(),
            hold_local_cycles=held,
        )
        local = dispatcher.lifecycle.local_workers
        names = ("math", "code", "writing")[:count]
        expected = set(product(names, (WEIGHTS, HARNESS)))
        with dispatcher:
            for name in names:
                assert dispatcher.lifecycle.registry.get_or_create(name) is not None
            dispatcher.open_local_cycles()
            assert not local.workers and not local.cycles_run()
            if held:
                dispatcher.start()
                assert dispatcher.coordination.control_lease.current() is not None
                assert not local.cycles_run()
            if fail_launch:

                class FailedSecondTrainer(Thread):
                    def start(self) -> None:
                        if len(local.workers) == 2:
                            assert local.phase != "running"
                            raise RuntimeError("cannot start trainer")
                        super().start()

                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(training, "Thread", FailedSecondTrainer)
                    with pytest.raises(RuntimeError, match="cannot start trainer"):
                        if held:
                            dispatcher.open_local_cycles()
                        else:
                            dispatcher.start()
                assert not local.cycles_run()
                if not held:
                    assert dispatcher.closed and dispatcher.lifecycle.publisher is not None
                    assert not dispatcher.lifecycle.publisher.held
                    with pytest.raises(RuntimeError, match="dispatcher is closed"):
                        dispatcher.start()
                    return
            if not held:
                dispatcher.start()
                assert local.cycles_run()
            dispatcher.open_local_cycles()
            assert local.cycles_run() and set(local.workers) == expected
            workers = dict(local.workers)
            dispatcher.start().open_local_cycles()
            assert workers == local.workers and all(w.thread.is_alive() for w in workers.values())
        assert dispatcher.close_done.is_set() and all(not w.thread.is_alive() for w in workers.values())


@pytest.mark.property
@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_dispatcher_rejects_invalid_idle_intervals_before_start(idle_dispatcher: Dispatcher, timeout: float) -> None:
    for scale in (0.001, 1, 3600):
        with pytest.raises(ValueError, match="scenario_idle_unload_seconds"):
            replace(idle_dispatcher, scenario_idle_unload_seconds=timeout * scale)
        configured = replace(idle_dispatcher, scenario_idle_unload_seconds=scale)
        assert configured.scenario_idle_unload_seconds == scale


@pytest.mark.integration
def test_independent_registries_reject_cross_wiring_and_close_only_their_own_threads(tmp_path: Path) -> None:
    with make_dispatcher(tmp_path / "idle") as idle:
        with make_dispatcher(tmp_path / "active") as active:
            for first, second in ((idle, active), (active, idle)):
                assert not first.started and not first.closed and not first.workers.started
                assert first.coordination.control_lease.current() is None
                assert first.lifecycle.publisher is not None and first.lifecycle.publisher.thread is None
                background = first.background_threads
                assert background.preload_thread is background.metrics_thread is background.idle_unload_thread is None
                with pytest.raises(ValueError, match="same scenario registry"):
                    ScenarioWork(
                        first.lifecycle.access,
                        first.coordination.work_queue,
                        second.lifecycle.local_workers,
                        first.data.store,
                    )
                with pytest.raises(ValueError, match="same scenario registry"):
                    EvaluationActivations(first.lifecycle.access, second.serving, Lock())
            assert active.start() is active and active.started and active.workers.started
            assert active.coordination.control_lease.current() is not None
            assert active.lifecycle.publisher is not None
            publisher = active.lifecycle.publisher.thread
            preload = active.background_threads.preload_thread
            assert publisher is not None and preload is not None
            assert active.start() is active
            assert (
                active.lifecycle.publisher.thread is publisher and active.background_threads.preload_thread is preload
            )
        assert not publisher.is_alive() and not preload.is_alive()
        assert not idle.started and not idle.closed
    for dispatcher in (active, idle):
        assert dispatcher.closed and dispatcher.close_done.is_set()
        assert dispatcher.lifecycle.publisher is not None and not dispatcher.lifecycle.publisher.held
        with pytest.raises(RuntimeError, match="dispatcher is closed"):
            dispatcher.start()


@pytest.mark.integration
def test_only_owned_databases_close_across_dispatcher_lifetimes(tmp_path: Path) -> None:
    task_files = LocalTaskFileStore(tmp_path / "files")
    borrowed = SQLiteDataStore(tmp_path / "borrowed", task_files)
    try:
        for start in (False, True):
            for external in (True, False):
                root = tmp_path / f"{start}-{external}"
                if external:
                    storage = SQLiteScenarioStorage(root / "records", task_files=task_files, data=borrowed)
                    data = borrowed
                else:
                    storage = SQLiteScenarioStorage(root / "records")
                    data = SQLiteDataStore(root / "data", storage.task_files)
                with assemble_dispatcher(
                    InMemoryRepositoryBackend.factory(),
                    live=LiveObjects(data_store=None if external else data),
                    scenario_storage=storage,
                    coordination=memory_coordination(),
                ) as dispatcher:
                    assert dispatcher.job_directory_store is data
                    if start:
                        dispatcher.start()
                dispatcher.close()
                assert (data.database.connection is not None) == external
                assert isinstance(storage.data, SQLiteDataStore)
                assert (storage.data.database.connection is not None) == external
                assert borrowed.database.connection is not None
    finally:
        borrowed.close()
        task_files.close()


@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 4))
def test_result_reader_can_retry_after_thread_start_failure(failures: int) -> None:
    with TemporaryDirectory() as directory, make_dispatcher(Path(directory)) as dispatcher:
        results = assemble_evaluations(dispatcher).results
        with pytest.MonkeyPatch.context() as fault:
            fault.setattr(threads, "Thread", FailingThread)
            for _ in range(failures):
                with pytest.raises(RuntimeError, match="cannot start thread"):
                    results.open()
                assert results.reader.thread is None
        results.open()
        try:
            worker = results.reader.thread
            results.open()
            assert worker is not None and worker is results.reader.thread and worker.is_alive()
        finally:
            results.close()
        assert not worker.is_alive()


@pytest.mark.integration
def test_partial_startup_always_releases_the_lease_and_joins_started_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for stage in ("list registrations", "cannot start thread", "worker start"):
        dispatcher = make_dispatcher(tmp_path / stage)
        publisher = dispatcher.lifecycle.publisher
        assert publisher is not None
        registrations = dispatcher.backend_factory.list_registrations
        observed: list[Thread] = []

        def discover(stage=stage, publisher=publisher, registrations=registrations, observed=observed):
            thread = publisher.thread
            assert thread is not None and thread.is_alive()
            observed.append(thread)
            if stage == "list registrations":
                raise RuntimeError(stage)
            return registrations()

        def fail_workers(dispatcher=dispatcher):
            assert dispatcher.coordination.control_lease.current() is not None
            dispatcher.open_local_cycles()
            assert not dispatcher.lifecycle.local_workers.cycles_run()
            raise RuntimeError("worker start")

        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.backend_factory, "list_registrations", discover)
            if stage == "cannot start thread":
                patch.setattr(threads, "Thread", FailingThread)
            if stage == "worker start":
                patch.setattr(dispatcher.workers, "start", fail_workers)
            with pytest.raises(RuntimeError, match=stage):
                dispatcher.start()
        (thread,) = observed
        assert not thread.is_alive()
        preload = dispatcher.background_threads.preload_thread
        if stage == "worker start":
            assert preload is not None and not preload.is_alive()
        else:
            assert preload is None
        assert not dispatcher.started and dispatcher.closed and dispatcher.close_done.is_set()
        assert publisher.thread is None and not publisher.held
        dispatcher.close()
        with pytest.raises(RuntimeError, match="dispatcher is closed"):
            dispatcher.start()


@pytest.mark.integration
def test_unstarted_threads_and_failed_reports_do_not_skip_or_repeat_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from reef.control.workers.training import LocalBackendWorker

    for fail_reports in (False, True):
        dispatcher = make_dispatcher(tmp_path / str(fail_reports))
        preload = Thread(name="reef-preload-unstarted")
        worker = LocalBackendWorker(ready=Event(), thread=Thread(name="reef-local-unstarted"))
        dispatcher.background_threads.preload_thread = preload
        local = dispatcher.lifecycle.local_workers
        begin_close = local.begin_close
        reports = dispatcher.lifecycle.registry.experiment_reports
        close_reports = reports.close
        coordination_close = Mock(wraps=dispatcher.coordination.close)

        def stop_reports(close_reports=close_reports, fail_reports=fail_reports):
            close_reports()
            if fail_reports:
                raise RuntimeError("the reports did not close")

        with monkeypatch.context() as patch:
            patch.setattr(
                local, "begin_close", lambda begin_close=begin_close, worker=worker: (*begin_close(), worker)
            )
            patch.setattr(reports, "close", stop_reports)
            patch.setattr(dispatcher.coordination, "close", coordination_close)
            if fail_reports:
                with pytest.raises(RuntimeError, match="the reports did not close"):
                    dispatcher.close()
            else:
                dispatcher.close()
            assert dispatcher.closed and dispatcher.close_done.is_set()
            dispatcher.close()
            coordination_close.assert_called_once_with()
        assert worker.thread.ident is preload.ident is None
        assert dispatcher.lifecycle.publisher is not None and not dispatcher.lifecycle.publisher.held


@pytest.mark.integration
def test_every_serving_change_publishes_only_its_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with assemble_dispatcher(
        InMemoryRepositoryBackend.factory(),
        live=two_trainer_live({name: ComponentJobs(name, tmp_path / "candidates") for name in (WEIGHTS, HARNESS)}),
        local_artifact_dir=tmp_path / "artifacts",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
    ) as dispatcher:
        dispatcher.start()
        scenarios = {}
        for name in ("math", "code"):
            current = dispatcher.lifecycle.registry.get_or_create(name)
            assert current is not None
            scenarios[name] = current
        assert dispatcher.lifecycle.publisher is not None
        calls: list[str] = []
        real_publish = dispatcher.lifecycle.publisher.publish

        def tracked_publish(scenario, **kwargs) -> None:
            if current_thread() is main_thread():
                calls.append(scenario.name)
            real_publish(scenario, **kwargs)

        monkeypatch.setattr(dispatcher.lifecycle.publisher, "publish", tracked_publish)

        expected = []
        for name in ("math", "code", "math"):
            current = scenarios[name]
            root_id = current.artifact_status()[WEIGHTS]["active"]
            assert root_id is not None
            dispatcher.serving.activate(name, root_id, WEIGHTS)
            expected.append(name)
            assert calls == expected
            dispatcher.serving.set_served(name, {root_id: 100}, WEIGHTS)
            expected.append(name)
            assert calls == expected
            dispatcher.serving.set_served(name, {})
            expected.append(name)
            assert calls == expected
            dispatcher.lifecycle.scenario_committed(current)
            expected.append(name)
            assert calls == expected
            assert current.artifact_status()[WEIGHTS]["active"] == root_id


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
def test_negative_deletion_cache_expires_on_any_clock_and_falls_back_when_the_queue_is_down(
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

        # Queue sweep time is independent of either host clock.
        for change in (59.0, 1.0, -1.0, 60.0):
            before = len(reads.scenarios)
            reads.queue_now += change
            assert not registry.was_deleted("math") and not registry.was_deleted("math")
            assert len(reads.scenarios) == before + int(change != 59.0)
        reads.scenarios.clear()
        with monkeypatch.context() as patch:
            failed_reads: list[str] = []

            def failed_read(*args, **kwargs):
                failed_reads.append("items")
                raise OSError("the queue is not reachable")

            patch.setattr(queue, "items", failed_read)
            assert not registry.was_deleted("math") and not registry.was_deleted("math")
            assert len(reads.scenarios) == 2, "the artifact store did not answer for the queue"
            # A failed read of the queue costs its retries, so the next checks read the artifact store alone.
            assert failed_reads == ["items"]
            reads.elapsed += QUEUE_RETRY_SECONDS
            assert not registry.was_deleted("math")
            assert failed_reads == ["items", "items"] and len(reads.scenarios) == 3
        reads.elapsed += QUEUE_RETRY_SECONDS

        # The delete of another process stops between its cleanup item and its mark, then goes on.
        request_cleanup(queue, "math")
        assert not registry.was_deleted("math") and not registry.was_deleted("math")
        assert len(reads.scenarios) == 5
        reads.backends.archive_registration("math")
        assert registry.was_deleted("math")
        assert registry.drop_deleted("math")
        assert registry.get_optional("math") is None and registry.was_deleted("math")


@pytest.mark.integration
def test_cached_absence_cannot_hide_a_deletion_after_detach_or_follower_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with make_dispatcher(tmp_path) as dispatcher:
        registry = dispatcher.lifecycle.registry
        reads = MarkReads(registry, monkeypatch)
        for name in ("unloaded", "removed", "follower"):
            assert registry.get_or_create(name) is not None
            assert not registry.was_deleted(name)
            if name == "follower":
                reads.backends.archive_registration(name)
                assert not registry.was_deleted(name)
                assert registry.drop_deleted(name)
            else:
                with registry.lock_for(name):
                    left = registry.unload(name) if name == "unloaded" else registry.remove(name)
                assert left is not None
                left.close()
                reads.scenarios.clear()
                assert not registry.was_deleted(name)
                assert reads.scenarios == [name]
                reads.backends.archive_registration(name)
            assert registry.get_optional(name) is None
            assert registry.was_deleted(name) and registry.was_deleted(name)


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


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(2, 7200), st.sampled_from(["no read", "queue read", "mark read"]))
@example(10, "no read")
@example(10, "queue read")
@example(10, "mark read")
@example(3600, "no read")
@example(3600, "queue read")
@example(3600, "mark read")
def test_swept_cleanup_is_detected_even_when_a_read_outlives_retention(
    work_retention_seconds: float, asleep_in: str
) -> None:
    """Another process deletes a scenario that this process holds loaded, and its cleanup item goes after the work
    retention. This process did not look meanwhile, or it slept through that time in its read of the queue or of the
    mark."""
    with (
        TemporaryDirectory() as root,
        pytest.MonkeyPatch.context() as monkeypatch,
        make_dispatcher(Path(root), work_retention_seconds=work_retention_seconds) as dispatcher,
    ):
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
        assert registry.drop_deleted("math")
        assert registry.get_optional("math") is None
        assert registry.was_deleted("math") and registry.drop_deleted("math")


@pytest.mark.integration
def test_preload_scenarios_prioritizes_requested_scenario_and_stops_when_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``prioritize_preload`` moves a queued scenario ahead of untouched scenarios without double-loading it, and
    preload exits promptly once ``local_workers.closed`` is set."""
    import asyncio
    from threading import Event

    from aiohttp import web

    from reef.control.api.app import PreloadPriorityListener
    from reef.core.errors import MissingResourceError
    from reef.inference.api.row_selection import RowSelection
    from reef.inference.api.served_models import NotServedError

    def unserved(*args, **kwargs):
        raise NotServedError("no route")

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
        priorities: list[str] = []
        worker = SimpleNamespace(prioritize_scenario=priorities.append)

        async def demand(state, name, listener):
            cache = SimpleNamespace(serving=unserved)
            status = SimpleNamespace(read=lambda *a, **kw: {"state": state, "error": "boom"})
            selection = RowSelection(cache, status, on_starting=listener)
            expected = MissingResourceError if state == "not_serving" else web.HTTPServiceUnavailable
            with pytest.raises(expected) as raised:
                await selection.resolve(name, {"model": "reef"}, name=None, refresh=False)
            if state in ("pending", "starting"):
                assert raised.value.headers["Retry-After"] == "30"
            elif state == "failed":
                assert "Retry-After" not in raised.value.headers

        async def exercise():
            listener = PreloadPriorityListener(dispatcher.lifecycle, worker)
            await demand("failed", "s2", listener)
            await demand("not_serving", "s1", listener)
            await demand("starting", "s3", listener)
            await demand("pending", "s3", listener)
            await demand("pending", "unknown", PreloadPriorityListener(dispatcher.lifecycle, None))
            await demand("starting", "s2", PreloadPriorityListener(None, worker))

        try:
            asyncio.run(exercise())
            assert priorities == ["s3", "s3", "s2"]
        finally:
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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from("ACB"), max_size=6), st.lists(st.sampled_from("ACB"), max_size=6))
@example(["A"], ["B"])
@example([], ["B"])
@example(["B"], [])
def test_preload_scenarios_preserves_priority_during_capacity_retry_wait(during_load, during_wait):
    """Competing requests for already-deferred and in-flight loads retain first-demand order across retries."""
    from tempfile import TemporaryDirectory

    from reef.control.dispatcher_lifecycle import PRELOAD_RETRY_SECONDS
    from reef.core.errors import ScenarioCapacityFullError

    with (
        TemporaryDirectory() as root,
        make_dispatcher(Path(root)) as dispatcher,
        pytest.MonkeyPatch.context() as patch,
    ):
        lifecycle = dispatcher.lifecycle
        original = lifecycle.registry.get_or_create
        attempts, waits, snapshots = [], [], []
        queue = ("A", "C", "B")

        def load(scenario, **kwargs):
            attempts.append((scenario, kwargs["allow_implicit_creation"]))
            if not waits:
                if scenario == "B":
                    # A and C are deferred, B is still in flight.
                    for name in during_load:
                        lifecycle.prioritize_preload(name)
                raise ScenarioCapacityFullError("full")
            snapshots.append(
                (lifecycle.preload_in_flight, tuple(lifecycle.preload_priority), set(lifecycle.preload_priority_set))
            )
            lifecycle.prioritize_preload(scenario)
            return original(scenario, **kwargs)

        def wait(timeout):
            waits.append(timeout)
            for name in during_wait:
                lifecycle.prioritize_preload(name)
            return False

        patch.setattr(lifecycle.registry, "get_or_create", load)
        patch.setattr(lifecycle.local_workers.closed, "wait", wait)
        lifecycle.preload_scenarios(queue)
        assert not lifecycle.registry.preload_errors
        assert waits == [PRELOAD_RETRY_SECONDS]
        priority = list(dict.fromkeys(during_load + during_wait))
        retry = priority + [name for name in queue if name not in priority]
        assert attempts == [(name, None) for name in queue] + [(name, False) for name in retry]
        for i, name in enumerate(retry):
            remaining = priority[i + 1 :]
            assert snapshots[i] == (name, tuple(remaining), set(remaining))
        assert not lifecycle.preload_pending and not lifecycle.preload_pending_set
        assert not lifecycle.preload_deferred_set
        assert not lifecycle.preload_priority and not lifecycle.preload_priority_set
        assert lifecycle.preload_in_flight is None

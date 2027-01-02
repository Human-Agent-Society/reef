"""Queue workers: slots, lease renewal, backoff and recovery."""

import dataclasses
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.errors import RuntimeConfigError
from reef.core.plugins import PluginConfigError
from reef.core.work.queue import (
    DEFERRED_ATTEMPTS,
    NewWork,
)
from reef.execution import workers
from reef.execution.workers import (
    ItemDeferredError,
    ItemFailedError,
    QueueWorker,
    WorkerStoppedError,
)
from reef.storage.coordination.work_leases import LeaseExtender
from reef.storage.coordination.work_queue import (
    WorkQueue,
)
from reef.storage.sql.coordination.database import (
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.polling import wait_until
from tests.support.work_queue import FAILURE_MESSAGES, CapacityWorker, FailingWorker, job, stored_message, warnings_of


@pytest.mark.integration
def test_background_renewal_recovers_then_exits_on_cancellation_and_retry_can_stop(monkeypatch):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=1.5)
        queue.append(job("a"))
        taken = queue.take("jobs", "w1", ["training_job:tinker"])
        renew = queue.extend_lease
        recovered = threading.Event()
        attempts = []

        def interrupted(*args, **kwargs):
            attempts.append(kwargs["claim"])
            if len(attempts) == 1:
                raise RuntimeError("transient")
            extended = renew(*args, **kwargs)
            recovered.set()
            return extended

        monkeypatch.setattr(queue, "extend_lease", interrupted)
        with LeaseExtender(queue, taken, "w1") as extender:
            assert recovered.wait(10)
            assert not extender.lease_lost.is_set()
            assert queue.read("jobs", "a").lease_expires_at > taken.lease_expires_at
            assert queue.maintenance.requeue_expired() == ()
            cancelled = queue.cancel("jobs", "a", "cancelled")
            assert extender.lease_lost.wait(10)
            extender.thread.join(timeout=2)
            assert not extender.thread.is_alive()
            assert queue.read("jobs", "a") == cancelled
            assert attempts == [taken] * len(attempts) and len(attempts) >= 3

        # A clean shutdown must wake a blocked wait even on long leases and leave the new claim live.
        replacement = SQLWorkQueue(database, lease_seconds=60)
        replacement.retry("jobs", "a")
        retried = replacement.take("jobs", "w1", ["training_job:tinker"])
        extender = LeaseExtender(replacement, retried, "w1")
        sleeping = threading.Event()
        wait = extender.done.wait

        def signal_wait(timeout):
            sleeping.set()
            return wait(timeout)

        monkeypatch.setattr(extender.done, "wait", signal_wait)
        with extender:
            assert sleeping.wait(5)
            started = time.monotonic()
        assert time.monotonic() - started < 2
        assert not extender.thread.is_alive() and not extender.lease_lost.is_set()
        assert replacement.read("jobs", "a") == retried
        assert replacement.finish("jobs", "a", "w1", {}, claim=retried).state == "finished"


@pytest.mark.integration
def test_a_worker_warns_once_with_the_persisted_failure_after_its_last_attempt(caplog, monkeypatch):
    # Keep the raw exception trace in this process. The xdist report channel can only carry UTF-8.
    monkeypatch.setattr(workers.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(workers.logger, "propagate", False)

    @settings(max_examples=12, deadline=None)
    @given(
        st.sampled_from([ItemFailedError, ValueError, PluginConfigError, RuntimeConfigError, RuntimeError]),
        FAILURE_MESSAGES,
        st.integers(1, 4),
    )
    @example(ItemFailedError, " ", 2)
    @example(ItemFailedError, "bad\x00record\udfff", 1)
    @example(ValueError, "bad input", 2)
    @example(PluginConfigError, "bad plugin config", 2)
    @example(RuntimeConfigError, "bad runtime config", 2)
    @example(RuntimeError, "modal run failed:\n  the export failed\n", 2)
    @example(RuntimeError, "", 1)
    @example(RuntimeError, "retry\udb6d", 2)
    def check(error_type, message, limit):
        caplog.clear()
        terminal_attempt = limit if error_type in (RuntimeError, RuntimeConfigError) else 1
        text = message if error_type is ItemFailedError else f"{error_type.__name__}: {message}"
        expected = stored_message(text, default="the work item failed")
        with closing(SQLiteCoordinationDatabase(None)) as database:
            queue = SQLWorkQueue(database, max_attempts={"jobs": limit})
            queue.append(job("a"))
            # A stop hands the item to another worker without spending even the last attempt.
            assert FailingWorker(queue, WorkerStoppedError(), "stopping").run_once()
            assert queue.read("jobs", "a").state == "queued"
            assert warnings_of(caplog) == []
            for attempt in range(1, terminal_attempt + 1):
                worker = FailingWorker(queue, error_type(message))
                assert worker.run_once()
                item = queue.read("jobs", "a")
                assert item.error == expected and item.worker_id is None
                assert item.attempt_count - item.stopped_attempt_count == attempt
                if attempt < terminal_attempt:
                    assert item.state == "queued" and warnings_of(caplog) == []
            assert item.state == "failed"
            assert not worker.run_once()
            assert warnings_of(caplog) == [f"work item jobs/a of scenario s failed: {expected}"]
            errors = [record.exc_info[1] for record in caplog.records if record.levelno == logging.ERROR]
            assert len(errors) == (0 if error_type is ItemFailedError else terminal_attempt)
            assert all(type(error) is error_type and str(error) == message for error in errors)

    with caplog.at_level(logging.WARNING, logger=workers.__name__):
        check()


class WaitingWorker(QueueWorker):
    """A worker whose items run until ``release`` is set, or until the worker stops."""

    def __init__(self, queue: WorkQueue, slots: int) -> None:
        super().__init__(queue, "jobs", ["training_job:tinker"], worker_id="w", poll_seconds=0.01, slots=slots)
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running: set[str] = set()
        self.most_running = 0

    def run_item(self, item, lease_lost):
        with self.lock:
            self.running.add(item.id)
            self.most_running = max(self.most_running, len(self.running))
        try:
            while not self.release.wait(0.01):
                if self.stopped.is_set():
                    raise WorkerStoppedError
            return {}
        finally:
            with self.lock:
                self.running.discard(item.id)


@pytest.mark.integration
@pytest.mark.parametrize("slots", [1, 2, 3, 5])
def test_worker_slots_bound_inflight_jobs_and_return_claims_for_the_next_process(tmp_path, slots):
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as database:
        queue = SQLWorkQueue(database, lease_seconds=10)
        ids = "abcde"
        for item_id in ids:
            queue.append(job(item_id, serial_key=None))
        for invalid in (0, True, 1.5, -slots):
            with pytest.raises(ValueError, match="slots"):
                WaitingWorker(queue, slots=invalid)
        assert all(queue.read("jobs", key).state == "queued" for key in ids)
        worker = WaitingWorker(queue, slots=slots)
        worker.start()
        try:
            wait_until(lambda: len(worker.running) == slots)
            assert all(queue.read("jobs", key).state == "queued" for key in ids[slots:])
        finally:
            worker.stop()
        assert worker.most_running == slots and worker.item_threads == []
        assert [r.state for r in queue.items("jobs")] == ["queued"] * len(ids)

    # Reopen the store and drain every returned item with one spent attempt per job.
    with closing(SQLiteCoordinationDatabase(tmp_path / "c")) as reopened:
        queue = SQLWorkQueue(reopened, lease_seconds=10)
        worker = WaitingWorker(queue, slots=slots)
        worker.start()
        try:
            wait_until(lambda: len(worker.running) == slots)
            worker.release.set()
            wait_until(lambda: all(queue.read("jobs", key).state == "finished" for key in ids))
        finally:
            worker.stop()
        assert worker.most_running == slots and worker.item_threads == []
        assert [r.attempt_count for r in queue.items("jobs")] == [2 if i < slots else 1 for i in range(len(ids))]
        assert all(r.attempt_count - r.stopped_attempt_count == 1 for r in queue.items("jobs"))


@pytest.mark.integration
def test_capacity_backoff_survives_worker_replacement_without_spending_an_attempt(monkeypatch):
    # AgentENV's 503 ends with a newline. The cleaned reason must survive every handoff.
    refusal = 'waiting for sandbox capacity: AgentENV refused a sandbox (HTTP 503): {"code":503}\n'
    now = 1000.0
    monkeypatch.setattr(workers.time, "time", lambda: now)
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, max_attempts={"jobs": 1})
        queue.append(job("a"))
        stops = 0
        for count_refused, delay in enumerate((30, 60, 120, 240, 480, 600, 600), 1):
            if count_refused == 2:
                # An unrelated stop is a give-back, but must not advance the capacity backoff.
                queue.take("jobs", "stopping", ["training_job:tinker"])
                queue.give_back("jobs", "a", "stopping")
                stops += 1
            worker = FailingWorker(queue, ItemDeferredError(refusal), worker_id=f"w{count_refused}")
            assert worker.run_once()
            item = queue.read("jobs", "a")
            assert (item.state, item.worker_id, item.error) == ("queued", None, refusal.strip())
            assert item.available_at == now + delay
            assert item.attempt_count == item.stopped_attempt_count == count_refused + stops
            assert item.deferred_attempt_count == count_refused and queue.has_attempts_left(item)
            assert not worker.run_once()
            now += delay
        # Even on a one-attempt queue, the item can still finish when a sandbox becomes available.
        assert CapacityWorker(queue, frozenset()).run_once()
        assert queue.read("jobs", "a").state == "finished"


@pytest.mark.property
def test_fresh_capacity_backoff_after_retry_leaves_other_jobs_runnable():
    @settings(max_examples=7, deadline=None)
    @given(st.integers(1, 6), st.lists(st.integers(0, 3), min_size=1, max_size=3))
    @example(2, [1])
    def check(refusals, batches):
        now = 1000.0
        with closing(SQLiteCoordinationDatabase(None)) as database:
            database.current_time = lambda: now
            queue = SQLWorkQueue(database, max_attempts={"jobs": 1})
            queue.append(job("large", serial_key=None))
            queue.write_metadata("jobs", "large", "run", "r1")
            refused = CapacityWorker(queue, frozenset({"large"}))
            for i in range(refusals):
                assert refused.run_once()
                now += min(600, 30 * 2**i)
            assert FailingWorker(queue, ItemFailedError("the sandbox stopped")).run_once()
            failed = queue.read("jobs", "large")
            assert (failed.state, failed.deferred_attempt_count) == ("failed", refusals)
            again = queue.retry("jobs", "large")
            assert (again.attempt_count, again.stopped_attempt_count, again.deferred_attempt_count) == (
                refusals + 1,
                refusals,
                0,
            )
            assert DEFERRED_ATTEMPTS not in again.metadata and again.metadata["run"] == "r1"
            for i, size in enumerate(batches):
                small = [f"small-{i}-{j}" for j in range(size)]
                for name in small:
                    queue.append(job(name, serial_key=None))
                assert refused.run_once()
                waiting = queue.read("jobs", "large")
                assert (waiting.state, waiting.error) == ("queued", "waiting for sandbox capacity")
                assert waiting.available_at == now + 30 * 2**i
                assert (waiting.stopped_attempt_count, waiting.deferred_attempt_count) == (refusals + i + 1, i + 1)
                for name in small:
                    assert refused.run_once()
                    assert queue.read("jobs", name).state == "finished"
                assert not refused.run_once()
                now = waiting.available_at
            queue.append(job("newer", serial_key=None))
            assert CapacityWorker(queue, frozenset()).run_once()
            assert queue.read("jobs", "large").state == "finished" and queue.read("jobs", "newer").state == "queued"

    check()


def test_queue_worker_exponential_retry_delay_and_requeue_at_back(queue):
    class FailingWorker(QueueWorker):
        retry_delay_seconds = 10.0
        retry_delay_max_seconds = 25.0
        requeue_failed_at_back = True
        fair_group = "id_prefix"

        def run_item(self, item, lease_lost):
            raise RuntimeError("transient")

    first = queue.append(NewWork("jobs", "e1:0", "s1", "job", {}), now=0)
    queue.append(NewWork("jobs", "e2:0", "s1", "job", {}), now=1)
    worker = FailingWorker(queue, "jobs", ["job"], worker_id="w1")
    before = time.time()
    assert worker.run_once() is True
    after_first = queue.read("jobs", "e1:0")
    assert after_first is not None and after_first.state == "queued"
    assert after_first.available_at >= before + 9.0
    assert after_first.created_sequence == first.created_sequence
    assert queue.take("jobs", "w2", ["job"], now=before + 60).id == "e2:0"
    assert queue.take("jobs", "w2", ["job"], now=before + 60).id == "e1:0"
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=1)) == 10.0
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=2)) == 20.0
    assert worker.retry_delay(dataclasses.replace(after_first, attempt_count=3)) == 25.0


@pytest.mark.integration
def test_shared_renewal_survives_transient_errors_cancellation_and_replacement_during_close(queue, monkeypatch):
    from contextlib import ExitStack

    from reef.storage.coordination.work_leases import LeasePool

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    queue.append_many([NewWork("jobs", key, "s", "job", {}) for key in ("flaky", "live", "lost")])
    first, second, third = [queue.take("jobs", "w", ["job"]) for _ in range(3)]
    renew = queue.extend_lease
    transient = threading.Event()
    extended = set()

    def interrupted(name, key, worker, *, claim=None, now=None):
        if key == "flaky" and not transient.is_set():
            transient.set()
            raise OSError("transient")
        result = renew(name, key, worker, claim=claim, now=11)
        extended.add(key)
        return result

    monkeypatch.setattr(queue, "extend_lease", interrupted)
    pool = LeasePool(queue, "w")
    with ExitStack() as active, ExitStack() as replacement:
        first_lost = active.enter_context(pool.extend(first))
        scheduler = pool.thread
        assert scheduler.is_alive()
        second_lost = active.enter_context(pool.extend(second))
        third_lost = active.enter_context(pool.extend(third))
        assert pool.thread is scheduler
        cancelled = queue.cancel("jobs", third.id, "cancelled")
        assert third_lost.wait(10)
        wait_until(lambda: extended == {first.id, second.id})
        assert transient.is_set() and not first_lost.is_set() and not second_lost.is_set()
        assert queue.read("jobs", third.id) == cancelled
        assert queue.maintenance.requeue_expired(now=12) == ()
        assert queue.finish("jobs", first.id, "w", {}, claim=first, now=12).state == "finished"

        # Permit a second real scheduler to start between join() and close()'s ownership check.
        join = scheduler.join

        def join_and_replace(timeout=None):
            active.close()
            join(timeout)
            assert not scheduler.is_alive()
            extended.clear()
            assert not replacement.enter_context(pool.extend(second)).is_set()

        monkeypatch.setattr(scheduler, "join", join_and_replace)
        assert not pool.close(timeout=10)
        assert pool.thread is not scheduler and pool.thread.is_alive()
        wait_until(lambda: second.id in extended)
    assert pool.close(timeout=10) and pool.thread is None
    assert queue.finish("jobs", second.id, "w", {}, claim=second, now=12).state == "finished"

    # Reuse after a complete close must start a clean scheduler too.
    queue.retry("jobs", third.id)
    retried = queue.take("jobs", "w", ["job"])
    with pool.extend(retried) as lost:
        assert not lost.is_set()
    assert pool.close(timeout=10) and pool.thread is None
    assert queue.finish("jobs", retried.id, "w", {}, claim=retried).state == "finished"


@pytest.mark.integration
def test_sibling_workers_retry_failed_scans_and_recover_expired_work_at_the_shared_deadline(queue, monkeypatch):
    from types import SimpleNamespace

    tick = 100.0
    monkeypatch.setattr(workers, "time", SimpleNamespace(monotonic=lambda: tick, time=time.time))
    monkeypatch.setattr(queue, "lease_seconds", 0.4)
    slow = CapacityWorker(queue, frozenset(), worker_id="slow", poll_seconds=60.0)
    fast = CapacityWorker(queue, frozenset(), worker_id="fast", poll_seconds=0.05)
    entered, release = threading.Event(), threading.Event()
    scan = queue.maintenance.requeue_expired
    scans = []

    def interrupt_first_scan():
        scans.append(tick)
        if len(scans) == 1:
            entered.set()
            assert release.wait(10)
            raise OSError("the scan failed")
        return scan()

    def abandoned(key):
        item = queue.append(job(key), now=0)
        assert queue.take("jobs", "gone", [item.kind], now=1).id == key

    monkeypatch.setattr(queue.maintenance, "requeue_expired", interrupt_first_scan)
    abandoned("first")
    with ThreadPoolExecutor(max_workers=1) as pool:
        attempt = pool.submit(slow.run_once)
        try:
            assert entered.wait(5)
            assert not fast.run_once() and scans == [tick]
        finally:
            release.set()
        with pytest.raises(OSError, match="the scan failed"):
            attempt.result(5)
    slow.stop()
    assert fast.run_once() and scans == [100, 100]
    assert queue.read("jobs", "first").state == "finished"
    assert not fast.run_once() and scans == [100, 100]
    # A slow poller can initiate the next scan without setting its own poll delay on siblings.
    slow = CapacityWorker(queue, frozenset(), worker_id="slow", poll_seconds=60.0)
    tick = 101.0
    assert not slow.run_once()
    abandoned("second")
    tick = 101.09
    assert not fast.run_once() and scans == [100, 100, 101]
    tick = 101.1
    assert fast.run_once() and scans == [100, 100, 101, 101.1]
    assert queue.read("jobs", "second").state == "finished"
    slow.stop()
    fast.stop()


@pytest.mark.integration
def test_requeue_schedules_follow_the_identity_of_an_unhashable_maintenance() -> None:
    import gc

    from reef.execution.workers import REQUEUE_SCHEDULES, requeue_schedule_for
    from reef.storage.coordination.work_queue import WorkMaintenance

    class EqualMaintenance(WorkMaintenance):
        # Equal objects with no hash, as a plugin can define them.
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, EqualMaintenance)

        def requeue_expired(self, *, now=None):
            return ()

        def delete_final(self, *, finished_before, keep=None):
            return 0

        def drop_payload(self, queue, item_id):
            return False

    first = EqualMaintenance()
    second = EqualMaintenance()
    first_schedule = requeue_schedule_for(first)
    second_schedule = requeue_schedule_for(second)
    assert first_schedule is not second_schedule
    assert requeue_schedule_for(first) is first_schedule
    assert requeue_schedule_for(second) is second_schedule
    key = id(first)
    owners = [first]
    del first

    def collect_inside_lock():
        # Force a real finalizer to acquire the registry lock recursively.
        with workers.REQUEUE_SCHEDULES_LOCK:
            owners.clear()
            gc.collect()

    thread = threading.Thread(target=collect_inside_lock, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert key not in REQUEUE_SCHEDULES
    assert requeue_schedule_for(second) is second_schedule


@pytest.mark.integration
@pytest.mark.parametrize("slots", [1, 2, 5])
def test_stalled_renewals_hold_their_slots_while_free_renewals_and_subsequent_work_finish(queue, monkeypatch, slots):
    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    # Freeze the storage clock so scheduler delays cannot expire and reclaim a blocked job.
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    ids = [f"job-{i}" for i in range(slots)]
    queue.append_many([NewWork("jobs", key, "s", "job", {}) for key in [*ids, "next"]])
    blocked = set(ids[: max(1, slots - 1)])
    started = {key: threading.Event() for key in ids}
    returned = {key: threading.Event() for key in ids}
    renewed = {key: threading.Event() for key in [*ids, "next"]}
    release = threading.Event()
    renew = queue.extend_lease

    def gated(name, key, worker, *, claim=None, now=None):
        if key in blocked:
            started[key].set()
            assert release.wait(10)
        result = renew(name, key, worker, claim=claim, now=11)
        renewed[key].set()
        return result

    class Worker(QueueWorker):
        def run_item(self, item, lease_lost):
            if item.id in blocked:
                assert started[item.id].wait(10)
                returned[item.id].set()
            else:
                assert renewed[item.id].wait(10)
                if item.id != "next":
                    assert release.wait(10)
            return {"done": item.id}

    monkeypatch.setattr(queue, "extend_lease", gated)
    worker = Worker(queue, "jobs", ["job"], worker_id="worker", slots=slots)
    assert worker.lease_pool.max_concurrency == slots
    with ThreadPoolExecutor(max_workers=1) as pool:
        # A one-slot worker runs its handler synchronously in run_once.
        first = pool.submit(worker.run_once)
        try:
            if slots > 1:
                assert first.result(10)
                for _ in range(slots - 1):
                    assert worker.run_once()
            for key in blocked:
                assert returned[key].wait(10)
            if slots > 1:
                assert renewed[ids[-1]].wait(10)
                assert queue.read("jobs", ids[-1]).lease_expires_at == 12.5
            assert not worker.run_once()
            assert queue.read("jobs", "next").state == "queued"
            assert not worker.lease_pool.close(timeout=0.05)
        finally:
            release.set()
        assert first.result(10)
    wait_until(lambda: all(queue.read("jobs", key).state == "finished" for key in ids))
    assert worker.run_once()
    assert renewed["next"].wait(10)
    assert worker.drain(grace_seconds=10)
    assert worker.lease_pool.in_flight_count == 0 and worker.lease_pool.thread is None
    assert [(row.attempt_count, row.result) for row in queue.items("jobs")] == [
        (1, {"done": key}) for key in [*ids, "next"]
    ]


@pytest.mark.integration
def test_worker_completes_after_executor_failures_and_late_dispatch_does_not_renew_new_work(queue, monkeypatch):
    from reef.storage.coordination import work_leases as work_leases_module

    monkeypatch.setattr(queue, "lease_seconds", 1.5)
    monkeypatch.setattr(queue.database, "current_time", lambda: 10.0)
    queue.append(job("r-1"))

    real_executor_cls = work_leases_module.ThreadPoolExecutor
    constructor_calls = 0
    submit_calls = 0
    queued_dispatches: list[tuple] = []
    renewed = threading.Event()
    original_extend = queue.extend_lease

    def tracked_extend(queue_name, item_id, worker_id, *, claim=None, now=None):
        result = original_extend(queue_name, item_id, worker_id, claim=claim, now=11)

        renewed.set()
        return result

    monkeypatch.setattr(queue, "extend_lease", tracked_extend)

    class FlakyExecutor:
        def __init__(self, *args, **kwargs) -> None:
            self.inner = real_executor_cls(*args, **kwargs)

        def submit(self, fn, *args, **kwargs):
            nonlocal submit_calls
            submit_calls += 1
            if submit_calls == 1:
                raise RuntimeError("can't start new thread")
            if submit_calls == 2:
                # Simulate CPython queueing the callable before raising on thread start.
                queued_dispatches.append((fn, args, kwargs))
                raise RuntimeError("queued before failure")
            return self.inner.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True) -> None:
            self.inner.shutdown(wait=wait)

    def flaky_executor_factory(*args, **kwargs):
        nonlocal constructor_calls
        constructor_calls += 1
        if constructor_calls == 1:
            raise RuntimeError("executor init failed")
        return FlakyExecutor(*args, **kwargs)

    monkeypatch.setattr(work_leases_module, "ThreadPoolExecutor", flaky_executor_factory)
    worker = WaitingWorker(queue, slots=2)
    pool = worker.lease_pool
    try:
        assert worker.run_once()
        assert renewed.wait(timeout=10)
        assert constructor_calls >= 2 and submit_calls >= 3
        assert queue.read("jobs", "r-1").lease_expires_at == 12.5
        assert len(queued_dispatches) == 1
        fn, args, kwargs = queued_dispatches[0]
        fn(*args, **kwargs)
        worker.release.set()
        wait_until(lambda: queue.read("jobs", "r-1").state == "finished")
    finally:
        worker.stop()
    assert pool.close(timeout=10) and pool.in_flight_count == 0 and pool.thread is None

    queue.retry("jobs", "r-1")
    current = queue.take("jobs", "w", ["training_job:tinker"])
    fn(*args, **kwargs)
    assert queue.read("jobs", "r-1") == current
    assert pool.in_flight_count == 0 and pool.thread is None
    assert queue.finish("jobs", current.id, "w", {}, claim=current).state == "finished"

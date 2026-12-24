"""The instances of a scenario that a reload replaced, and the jobs of a scenario that was deleted."""

from __future__ import annotations


import pytest
from tests.support.harness_service import harness_dispatcher
from tests.support.polling import became_true
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.control.scenario.live_objects import LiveObjects


@pytest.fixture
def dispatcher(tmp_path):
    """A deployment that trains weights, with the scenario ``s``."""
    opened = harness_dispatcher(tmp_path, live_objects(StubTrainingComponent(tmp_path / "checkpoints")))
    opened.lifecycle.registry.get_or_create("s")
    yield opened
    opened.close()


@pytest.fixture
def idle_dispatcher(tmp_path):
    """A deployment that trains nothing: no worker takes the locks of its scenario ``s``."""
    opened = harness_dispatcher(tmp_path, LiveObjects())
    opened.lifecycle.registry.get_or_create("s")
    yield opened
    opened.close()


def test_a_reload_that_the_training_binding_refuses_keeps_the_loaded_instance(dispatcher, monkeypatch):
    registry = dispatcher.lifecycle.registry
    before = registry.require("s")

    def refuse(instance):
        raise RuntimeError("binding failed")

    monkeypatch.setattr(registry, "bind_loaded_training", refuse)
    with pytest.raises(RuntimeError, match="binding failed"):
        registry.reload("s")
    assert registry.get_optional("s") is before


def test_a_replaced_instance_closes_only_after_the_local_cycle_ends(dispatcher, monkeypatch):
    closed = []
    replaced = dispatcher.lifecycle.registry.require("s")
    real_close = replaced.close

    def record_close():
        real_close()
        closed.append(replaced)

    monkeypatch.setattr(replaced, "close", record_close)
    cycle_lock = dispatcher.lifecycle.local_workers.cycle_lock("s")
    cycle_lock.acquire()
    try:
        assert dispatcher.lifecycle.registry.reload("s") is not replaced
        assert closed == []
        assert dispatcher.lifecycle.local_workers.instance_change_pending("s")
    finally:
        cycle_lock.release()
    dispatcher.lifecycle.local_workers.close_replaced_instances("s")
    # The training worker can take the released cycle lock first. It then closes the instance after its cycle.
    assert became_true(lambda: len(closed) == 1)
    assert not dispatcher.lifecycle.local_workers.instance_change_pending("s")


@pytest.mark.parametrize("deleted", [False, True])
def test_process_step_cancels_job_only_when_removed_scenario_was_deleted(idle_dispatcher, monkeypatch, deleted):
    current = idle_dispatcher.lifecycle.registry.require("s")
    cancelled = []

    class FakeJobComponent:
        def cancel(self, job_id):
            cancelled.append(job_id)

    class FakeJobLoop:
        component = FakeJobComponent()

    class FakeResult:
        training_job_id = "job-1"

    class FakeTrainer:
        trains = True
        job_check_waits = False
        submitted_request_id = None

        def job_loop_required(self):
            return FakeJobLoop()

    def next_commit(component):
        if deleted:
            idle_dispatcher.lifecycle.registry.archive_registration("s")
        with idle_dispatcher.lifecycle.registry.lock_for("s"):
            idle_dispatcher.lifecycle.registry.unload("s")
        return FakeResult()

    monkeypatch.setattr(current, "trainer_for", lambda component: FakeTrainer())
    monkeypatch.setattr(current, "next_commit", next_commit)

    assert idle_dispatcher.lifecycle.local_workers.process_step("s") is False
    current.close()
    assert cancelled == (["job-1"] if deleted else [])


def test_close_replaced_instances_closes_remaining_when_earlier_close_fails(idle_dispatcher):
    closed = []

    class FakeScenario:
        def __init__(self, label, fail=False):
            self.name = "s"
            self.label = label
            self.fail = fail

        def close(self):
            closed.append(self.label)
            if self.fail:
                raise OSError(f"{self.label} close failed")

    cycle_lock = idle_dispatcher.lifecycle.local_workers.cycle_lock("s")
    cycle_lock.acquire()
    try:
        idle_dispatcher.lifecycle.local_workers.close_replaced(FakeScenario("first", fail=True))
        idle_dispatcher.lifecycle.local_workers.close_replaced(FakeScenario("second"))
        assert closed == []
    finally:
        cycle_lock.release()
    with pytest.raises(OSError, match="first close failed"):
        idle_dispatcher.lifecycle.local_workers.close_replaced_instances("s")
    assert closed == ["first", "second"]
    assert not idle_dispatcher.lifecycle.local_workers.instance_change_pending("s")


def test_close_replaced_instances_raises_saved_error_when_retry_lock_is_busy(idle_dispatcher, monkeypatch):
    class FakeScenario:
        def __init__(self, label, on_close=None):
            self.name = "s"
            self.label = label
            self.on_close = on_close

        def close(self):
            if self.on_close is not None:
                self.on_close()

    class ContendedLock:
        def __init__(self):
            self.attempts = 0

        def acquire(self, blocking=True):
            self.attempts += 1
            return self.attempts == 1

        def release(self):
            return None

    fake_lock = ContendedLock()
    second = FakeScenario("second")

    def fail_and_enqueue():
        idle_dispatcher.lifecycle.local_workers.scenarios["s"].replaced.append(second)
        raise OSError("first close failed")

    first = FakeScenario("first", on_close=fail_and_enqueue)
    cycle_lock = idle_dispatcher.lifecycle.local_workers.cycle_lock("s")
    cycle_lock.acquire()
    try:
        idle_dispatcher.lifecycle.local_workers.close_replaced(first)
    finally:
        cycle_lock.release()
    monkeypatch.setattr(idle_dispatcher.lifecycle.local_workers, "cycle_lock", lambda scenario: fake_lock)

    with pytest.raises(OSError, match="first close failed"):
        idle_dispatcher.lifecycle.local_workers.close_replaced_instances("s")
    assert fake_lock.attempts == 2
    assert idle_dispatcher.lifecycle.local_workers.instance_change_pending("s")
    idle_dispatcher.lifecycle.local_workers.take_replaced()


@pytest.mark.parametrize("deleted", [False, True])
def test_process_step_retries_pending_delete_cancel_after_transient_lookup_error(
    idle_dispatcher, monkeypatch, deleted
):
    current = idle_dispatcher.lifecycle.registry.require("s")
    cancelled = []
    checks = 0

    class FakeJobComponent:
        def cancel(self, job_id):
            cancelled.append(job_id)

    class FakeJobLoop:
        component = FakeJobComponent()

    class FakeResult:
        training_job_id = "job-1"

    class FakeTrainer:
        trains = True
        job_check_waits = False
        submitted_request_id = None

        def job_loop_required(self):
            return FakeJobLoop()

    def next_commit(component):
        if deleted:
            idle_dispatcher.lifecycle.registry.archive_registration("s")
        with idle_dispatcher.lifecycle.registry.lock_for("s"):
            idle_dispatcher.lifecycle.registry.unload("s")
        return FakeResult()

    real_was_deleted = idle_dispatcher.lifecycle.registry.was_deleted

    def flaky_was_deleted(scenario):
        nonlocal checks
        checks += 1
        if checks == 1:
            raise OSError("transient lookup failure")
        return real_was_deleted(scenario)

    monkeypatch.setattr(current, "trainer_for", lambda component: FakeTrainer())
    monkeypatch.setattr(current, "next_commit", next_commit)
    monkeypatch.setattr(idle_dispatcher.lifecycle.registry, "was_deleted", flaky_was_deleted)

    assert idle_dispatcher.lifecycle.local_workers.process_step("s") is False
    current.close()
    assert cancelled == []
    assert ("s", None, "job-1") in idle_dispatcher.lifecycle.local_workers.pending_delete_cancels

    assert idle_dispatcher.lifecycle.local_workers.process_step("s") is False
    assert checks == 2
    assert not idle_dispatcher.lifecycle.local_workers.pending_delete_cancels
    assert cancelled == (["job-1"] if deleted else [])

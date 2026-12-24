"""A scenario's own samples config: set over HTTP, applied by loading the scenario again."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_service import harness_dispatcher
from tests.support.runtime_stubs import StubTrainingComponent, live_objects

from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects
from reef.core.plugins import PluginConfigError
from reef.protocol.base import ReefError


@pytest.fixture
def dispatcher(tmp_path):
    """A deployment that trains weights, whose scenario ``s`` runs no recipe: its samples config is under ``weights``."""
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


def lag(dispatcher) -> int | None:
    """The staleness bound that the trainer of the loaded scenario ``s`` uses."""
    return dispatcher.lifecycle.registry.require("s").trainer.pipeline.classic_recipe.max_artifact_lag


def test_a_scenario_trains_with_its_own_samples_keys(dispatcher):
    url = "/reef/scenarios/s/update"

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post(url, json={"samples_config": {"weights": {"max_artifact_lag": 3}}})
            assert response.status == 200
            assert await response.json() == {"scenario": "s", "samples_config": {"weights": {"max_artifact_lag": 3}}}
            assert lag(dispatcher) == 3
            settings = await (await client.get("/reef/scenarios/s/settings")).json()
            assert (
                settings["samples_config"] == {"weights": {"max_artifact_lag": 3}}
                and "record2sample_config" not in settings
            )

            # The older name of the setting was removed (RFC #1918): it is an unknown key.
            response = await client.post(url, json={"record2sample_config": {"weights": {"max_artifact_lag": 2}}})
            assert response.status == 400 and lag(dispatcher) == 3

            # A refused config stores nothing, and the loaded instance stays.
            loaded = dispatcher.lifecycle.registry.require("s")
            for refused in (
                {"weights": {"max_artifact_lag": -1}},
                {"weights": {"max_staleness": 1}},
                {"weights": {"group_size": 2}},
                {"judge": {"max_artifact_lag": 2}},
                {"weights": 3},
                [],
            ):
                response = await client.post(url, json={"samples_config": refused})
                assert response.status == 400, refused
                assert dispatcher.lifecycle.registry.require("s") is loaded
            assert dispatcher.storage.read_settings("s").samples_config == {"weights": {"max_artifact_lag": 3}}

            # An empty mapping goes back to no bound.
            response = await client.post(url, json={"samples_config": {}})
            assert response.status == 200
            assert lag(dispatcher) is None

    asyncio.run(run())


def test_the_setter_repairs_a_stored_config_that_no_longer_loads(dispatcher):
    # A config stored before an upgrade sets a removed key: the scenario refuses to load with it.
    settings = dispatcher.storage.read_settings("s")
    dispatcher.storage.write_settings("s", replace(settings, samples_config={"weights": {"max_staleness": 1}}))
    with pytest.raises(PluginConfigError, match="max_staleness was removed"):
        dispatcher.lifecycle.registry.reload("s")

    with pytest.raises(ValueError, match="refused samples_config"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": -1}})
    assert dispatcher.storage.read_settings("s").samples_config == {"weights": {"max_staleness": 1}}

    assert dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}}) == {
        "samples_config": {"weights": {"max_artifact_lag": 2}}
    }
    assert lag(dispatcher) == 2


def test_repair_rolls_back_stored_config_on_non_config_error(dispatcher, monkeypatch):
    # A stored config that fails to load on an unloaded scenario enters replace_refused_samples_config.
    settings = dispatcher.storage.read_settings("s")
    broken = {"weights": {"max_staleness": 1}}
    dispatcher.storage.write_settings("s", replace(settings, samples_config=broken))
    with dispatcher.lifecycle.registry.lock_for("s"):
        dropped = dispatcher.lifecycle.registry.unload("s")
    assert dropped is not None
    dropped.close()

    real_require = dispatcher.lifecycle.registry.require
    calls = 0

    def fail_on_replacement(scenario: str):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient load failure")
        return real_require(scenario)

    monkeypatch.setattr(dispatcher.lifecycle.registry, "require", fail_on_replacement)
    with pytest.raises(RuntimeError, match="transient load failure"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
    assert calls == 2
    assert dispatcher.storage.read_settings("s").samples_config == broken


def test_repair_removes_published_instance_when_scenario_loaded_fails(dispatcher, monkeypatch):
    # If _resolve publishes the replacement and lifecycle.scenario_loaded raises, both storage and
    # the registry must roll back so a same-value retry cannot return the unpersisted instance.
    settings = dispatcher.storage.read_settings("s")
    broken = {"weights": {"max_staleness": 1}}
    dispatcher.storage.write_settings("s", replace(settings, samples_config=broken))
    with dispatcher.lifecycle.registry.lock_for("s"):
        dropped = dispatcher.lifecycle.registry.unload("s")
    assert dropped is not None
    dropped.close()

    # Keep the existing training binding check explicit: s holds the weights training of a one-scenario deployment.
    slot = dispatcher.lifecycle.registry.training_slot
    slot.backend = "weights-stub"
    weights = StubTrainingComponent(name="weights-stub")
    slot.bind("s", weights, slot.life("s"))

    def fail_on_loaded(instance):
        raise RuntimeError("lifecycle hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_loaded", fail_on_loaded)
    with pytest.raises(RuntimeError, match="lifecycle hook failed"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
    assert dispatcher.storage.read_settings("s").samples_config == broken
    assert dispatcher.lifecycle.registry.get_optional("s") is None
    with pytest.raises(ReefError, match="already bound to scenario 's'"):
        slot.check("other", weights)

    monkeypatch.undo()
    assert dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}}) == {
        "samples_config": {"weights": {"max_artifact_lag": 2}}
    }
    assert dispatcher.storage.read_settings("s").samples_config == {"weights": {"max_artifact_lag": 2}}
    assert lag(dispatcher) == 2


def test_repair_unloads_published_instance_when_restore_write_fails(dispatcher, monkeypatch):
    settings = dispatcher.storage.read_settings("s")
    broken = {"weights": {"max_staleness": 1}}
    dispatcher.storage.write_settings("s", replace(settings, samples_config=broken))
    with dispatcher.lifecycle.registry.lock_for("s"):
        dropped = dispatcher.lifecycle.registry.unload("s")
    assert dropped is not None
    dropped.close()

    def fail_on_loaded(instance):
        raise RuntimeError("lifecycle hook failed")

    real_write = dispatcher.storage.write_settings
    writes = 0

    def fail_on_restore(scenario: str, value):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("disk full")
        real_write(scenario, value)

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_loaded", fail_on_loaded)
    monkeypatch.setattr(dispatcher.storage, "write_settings", fail_on_restore)
    with pytest.raises(OSError, match="disk full"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
    assert writes == 2
    assert dispatcher.lifecycle.registry.get_optional("s") is None


def test_repair_preserves_load_error_when_close_fails(dispatcher, monkeypatch):
    settings = dispatcher.storage.read_settings("s")
    broken = {"weights": {"max_staleness": 1}}
    dispatcher.storage.write_settings("s", replace(settings, samples_config=broken))
    with dispatcher.lifecycle.registry.lock_for("s"):
        dropped = dispatcher.lifecycle.registry.unload("s")
    assert dropped is not None
    dropped.close()

    published = []

    def fail_on_loaded(instance):
        published.append((instance, instance.close))

        def fail_close():
            raise OSError("close failed")

        monkeypatch.setattr(instance, "close", fail_close)
        raise RuntimeError("lifecycle hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_loaded", fail_on_loaded)
    try:
        with pytest.raises(RuntimeError, match="lifecycle hook failed"):
            dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
        assert dispatcher.storage.read_settings("s").samples_config == broken
        assert dispatcher.lifecycle.registry.get_optional("s") is None
    finally:
        for _, real_close in published:
            real_close()


def test_set_samples_config_unloads_published_instance_when_scenario_reloaded_fails(dispatcher, monkeypatch):
    # reload publishes the replacement before lifecycle.scenario_reloaded runs; rolling back storage
    # must unload the newly published instance while keeping the scenario's training binding.
    slot = dispatcher.lifecycle.registry.training_slot
    slot.backend = "weights-stub"
    weights = StubTrainingComponent(name="weights-stub")
    slot.bind("s", weights, slot.life("s"))

    def fail_on_reloaded(instance):
        raise RuntimeError("reload hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_reloaded", fail_on_reloaded)
    with pytest.raises(RuntimeError, match="reload hook failed"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
    assert dispatcher.storage.read_settings("s").samples_config == {}
    assert dispatcher.lifecycle.registry.get_optional("s") is None
    with pytest.raises(ReefError, match="already bound to scenario 's'"):
        slot.check("other", weights)

    monkeypatch.undo()
    assert dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}}) == {
        "samples_config": {"weights": {"max_artifact_lag": 2}}
    }
    assert dispatcher.storage.read_settings("s").samples_config == {"weights": {"max_artifact_lag": 2}}
    assert lag(dispatcher) == 2


def test_set_samples_config_keeps_previous_instance_when_reload_fails_before_publish(dispatcher, monkeypatch):
    before = dispatcher.lifecycle.registry.require("s")

    def fail_before_publish(instance):
        raise RuntimeError("binding failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry, "bind_loaded_training", fail_before_publish)
    with pytest.raises(RuntimeError, match="binding failed"):
        dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
    assert dispatcher.storage.read_settings("s").samples_config == {}
    assert dispatcher.lifecycle.registry.get_optional("s") is before


def test_set_samples_config_rollback_defers_close_while_local_cycle_runs(dispatcher, monkeypatch):
    closed = []

    def fail_on_reloaded(instance):
        real_close = instance.close

        def record_close():
            closed.append(instance)
            real_close()

        monkeypatch.setattr(instance, "close", record_close)
        raise RuntimeError("reload hook failed")

    monkeypatch.setattr(dispatcher.lifecycle.registry.lifecycle, "scenario_reloaded", fail_on_reloaded)
    cycle_lock = dispatcher.lifecycle.local_workers.cycle_lock("s")
    cycle_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="reload hook failed"):
            dispatcher.settings.set_samples_config("s", {"weights": {"max_artifact_lag": 2}})
        assert dispatcher.lifecycle.registry.get_optional("s") is None
        assert closed == []
        assert dispatcher.lifecycle.local_workers.instance_change_pending("s")
    finally:
        cycle_lock.release()
    dispatcher.lifecycle.local_workers.close_replaced_instances("s")
    assert len(closed) == 1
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

        def job_loop_required(self):
            return FakeJobLoop()

    def next_commit(component, *, automatic_jobs):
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

        def job_loop_required(self):
            return FakeJobLoop()

    def next_commit(component, *, automatic_jobs):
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

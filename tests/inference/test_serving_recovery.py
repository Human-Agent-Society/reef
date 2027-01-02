"""Serving runtimes load their weights again after the engines failed or were replaced."""

from __future__ import annotations

import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.errors import ReefError
from reef.inference.lifecycle import RuntimeLifecycle
from reef.inference.residency import (
    AdapterResidencyError,
    adapter_name,
    parse_adapter_name,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime
from reef.inference.types import InferenceOwnerLostError
from tests.support.runtime_stubs import RunningEngines
from tests.support.serving import Engines
from tests.support.serving_runtimes import (
    Handler,
    PartialFullWeightEngines,
    Service,
    ServiceEngines,
    opened,
    published_snapshot,
    saved_adapter,
    saved_base_root,
    saved_full_weights,
)


def test_replaced_engines_reload_each_scenarios_adapter_without_a_second_restart(engines, tmp_path):
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    math = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    engines.dead = 1
    code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "c1"), "c1"), scenario="code")
    loads = [(adapter, version) for _, _, adapter, version, _ in engines.loads()]
    # Recovery replaces every engine or none, so the runtime loads math's current adapter again before code's new one.
    assert loads == [
        (adapter_name("math", math), math),
        (adapter_name("math", math), math),
        (adapter_name("code", code), code),
    ]
    assert "abort" not in engines.events
    assert serving.adapter_residency_status()["resident"] == 2
    assert serving.serving_adapter_runtime_load_id("math") == math


def test_a_restart_that_cannot_load_one_scenarios_adapter_still_loads_the_others(tmp_path):
    class FailingMath(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if parse_adapter_name(adapter_name)[0] == "math" and "abort" in self.events:
                raise RuntimeError("the engine refused the adapter")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FailingMath()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "m1"), "m1"), scenario="math")
    code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "c1"), "c1"), scenario="code")
    with pytest.raises(AdapterResidencyError, match=r"scenarios \['math'\]"):
        serving.restart_engines()
    assert serving.serving_adapter_runtime_load_id("math") is None
    assert serving.serving_adapter_runtime_load_id("code") == code


class RestartingEngines(Engines):
    """Engines that a component restart can lose; ``recovered`` is set when they resume after a recovery."""

    def __init__(self) -> None:
        super().__init__()
        self.recovered = threading.Event()
        self.replaced = 0

    def recover(self):
        replaced = super().recover()
        self.replaced += replaced
        return replaced

    def resume(self):
        super().resume()
        if self.replaced:
            self.recovered.set()


class WatchedService(Service):
    """The engines' service: ``restart`` makes the next health check fail as after a component restart."""

    def __init__(self, engines: Engines, *, lost: int) -> None:
        super().__init__()
        self.engines = engines
        self.lost = lost
        self.restarted = threading.Event()

    def check_health(self):
        if self.restarted.is_set():
            self.restarted.clear()
            self.engines.dead, self.engines.versions = self.lost, ["restarted"]
            raise RuntimeError("the component restarted")

    def restart(self) -> None:
        self.restarted.set()


def test_health_watcher_restores_an_unfinished_full_load_even_when_the_service_is_healthy(tmp_path):
    engines = PartialFullWeightEngines()
    service = WatchedService(engines, lost=0)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        previous = published_snapshot(saved_full_weights(tmp_path / "previous"), "previous")
        candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
        serving.activate_checkpoint(previous)
        engines.resumed.clear()
        engines.fail_load = True
        with pytest.raises(RuntimeError, match="one replica changed"):
            serving.activate_checkpoint(candidate)
        assert not engines.resumed.is_set()
        engines.fail_load = False
        assert engines.resumed.wait(timeout=60)
        assert engines.generate() == (previous.local_path, previous.local_path)
    finally:
        serving.shutdown()


class CountedService(WatchedService):
    """A watched service that counts its health checks, so that a test can wait for the watcher without a sleep.

    ``checks`` is the number of health checks that have started. It starts at zero and never decreases.
    ``checked`` is the condition that protects ``checks`` and notifies its waiters at each check.
    The count lets a test wait until the watcher has finished a whole cycle: one check and the recovery after it.
    ``restart`` and the failing check keep the ``WatchedService`` behavior.
    """

    def __init__(self, engines: Engines, *, lost: int) -> None:
        super().__init__(engines, lost=lost)
        self.checks = 0
        self.checked = threading.Condition()

    def check_health(self) -> None:
        with self.checked:
            self.checks += 1
            self.checked.notify_all()
        super().check_health()

    def wait_for_a_whole_check(self) -> None:
        """Return once the watcher has finished a check that began after this call, and the recovery that follows it.

        The watcher begins a check only after it finished the one before, so two later checks show it.
        """
        with self.checked:
            target = self.checks + 2
            assert self.checked.wait_for(lambda: self.checks >= target, timeout=60)


@settings(deadline=None)
@given(full_weights=st.booleans(), failure=st.sampled_from(["version", "prepare", "watcher"]), retry=st.booleans())
def test_failed_engine_start_can_close_or_retry_with_a_working_health_watcher(full_weights, failure, retry):
    backend = Engines()
    service = CountedService(backend, lost=1)
    engines = ServiceEngines(backend, service)
    runtime = (
        FullWeightServingRuntime(engines, Handler(), health_interval_s=0.01)
        if full_weights
        else AdapterServingRuntime(engines, Handler(), adapter_capacity=1, health_interval_s=0.01)
    )
    owner = RuntimeLifecycle(runtime)
    stopped, lost = threading.Event(), threading.Event()

    def unavailable(*args):
        raise OSError("startup interrupted")

    try:
        with pytest.MonkeyPatch.context() as patch:
            if failure == "watcher":
                patch.setattr(threading.Thread, "start", unavailable)
            elif failure == "version":
                patch.setattr(backend, "initialize_version", unavailable)
            else:
                patch.setattr(backend, "pause" if full_weights else "resume", unavailable)
            with pytest.raises(OSError, match="startup interrupted"):
                owner.open(1, stopped, lost)
        with pytest.raises(ReefError, match="not open"):
            _ = runtime.backend
        if retry:
            assert owner.open(1, stopped, lost)
            service.wait_for_a_whole_check()
            assert not owner.open(1, stopped, lost)
    finally:
        owner.shutdown(1)
        runtime.shutdown()
    assert service.closed == 1
    with pytest.raises(ReefError, match="shut down"):
        runtime.open()


@pytest.mark.parametrize(
    "state", ["new_engines", "failed_first_activation", "released_checkpoint", "lost_engine", "lost_after_release"]
)
def test_the_health_watcher_restores_nothing_before_the_first_verified_full_weight_activation(tmp_path, caplog, state):
    engines = PartialFullWeightEngines()
    service = CountedService(engines, lost=1)
    watched = ServiceEngines(engines, service)
    serving = opened(FullWeightServingRuntime(watched, Handler(), model_path="test-model", health_interval_s=0.01))
    candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
    try:
        if state == "failed_first_activation":
            engines.fail_load = True
            with pytest.raises(RuntimeError, match="one replica changed"):
                serving.activate_checkpoint(candidate)
            engines.fail_load = False
        elif state in ("released_checkpoint", "lost_after_release"):
            # A released checkpoint is no recovery target: the runtime is as before its first activation.
            serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "released"), "released"))
            serving.release_checkpoint()
        calls = len(engines.events)
        if state in ("lost_engine", "lost_after_release"):
            service.restart()
        service.wait_for_a_whole_check()
        # No verified artifact exists. Healthy engines get no call; a lost engine is replaced, and nothing loads. After
        # a release nothing starts engines, so a shutdown that needs the GPUs does not wait for a start.
        assert engines.events[calls:] == (["pause", ("recover", 1)] if state == "lost_engine" else [])
        # The log reports the failed health check only, and no failed recovery.
        logged = [record.levelno for record in caplog.records if record.name == "reef.inference.serving"]
        assert logged == ([logging.WARNING] if state in ("lost_engine", "lost_after_release") else [])
        # Admission stays closed until a later explicit activation, which serves as usual.
        assert serving.recovery_pending and serving.served_artifact("candidate", "math") is None
        with pytest.raises(RuntimeError, match="generation is paused"):
            engines.generate()
        serving.activate_checkpoint(candidate)
        assert engines.generate() == (candidate.local_path, candidate.local_path)
        assert serving.served_artifact("candidate", "math") is not None
        # The load itself replaced the engines that were lost after the release.
        assert (("recover", 1) in engines.events) == (state in ("lost_engine", "lost_after_release"))
    finally:
        serving.shutdown()


@pytest.mark.parametrize("shutdown_during_load", [False, True])
def test_waiting_health_tick_does_not_run_after_activation_or_shutdown(tmp_path, shutdown_during_load):
    class SlowLoadEngines(Engines):
        """A load of ``blocked_path`` waits for ``release_load`` after setting ``entered_load``.

        The shutdown case fails that load after mutation; other loads and operations record their calls normally.
        """

        def __init__(self, blocked_path):
            super().__init__()
            self.blocked_path = blocked_path
            self.entered_load = threading.Event()
            self.release_load = threading.Event()

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if files.path == self.blocked_path:
                self.entered_load.set()
                if not self.release_load.wait(60):
                    raise TimeoutError("the test did not release the load")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)
            if files.path == self.blocked_path and shutdown_during_load:
                raise RuntimeError("load failed during shutdown")

    class ObservedService(Service):
        """Healthy checks wait for the blocked load, then signal ``during_load`` and ``next_tick`` in order."""

        def __init__(self, engines):
            super().__init__()
            self.engines = engines
            self.during_load = threading.Event()
            self.next_tick = threading.Event()

        def check_health(self):
            self.engines.entered_load.wait(60)
            if self.engines.entered_load.is_set():
                if self.during_load.is_set():
                    self.next_tick.set()
                else:
                    self.during_load.set()

    engines = SlowLoadEngines(tmp_path / "candidate")
    service = ObservedService(engines)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "previous"), "previous"))
        engines.events.clear()
        with ThreadPoolExecutor(max_workers=2) as executor:
            candidate = published_snapshot(saved_full_weights(tmp_path / "candidate"), "candidate")
            loaded = executor.submit(serving.activate_checkpoint, candidate)
            stopped = None
            try:
                assert engines.entered_load.wait(60)
                assert service.during_load.wait(60)
                if shutdown_during_load:
                    stopped = executor.submit(serving.shutdown)
                    assert serving.stopping.wait(60)
            finally:
                engines.release_load.set()
            if shutdown_during_load:
                with pytest.raises(RuntimeError, match="load failed during shutdown"):
                    loaded.result(timeout=60)
                stopped.result(timeout=60)
            else:
                loaded.result(timeout=60)
                assert service.next_tick.wait(60)
        assert engines.events.count("pause") == 1
        assert len(engines.loads()) == 1
    finally:
        serving.shutdown()


def test_a_failed_health_check_restarts_the_engines_and_loads_each_scenarios_adapter_again(tmp_path):
    engines = RestartingEngines()
    service = WatchedService(engines, lost=2)
    serving = opened(
        AdapterServingRuntime(ServiceEngines(engines, service), Handler(), adapter_capacity=2, health_interval_s=0.01)
    )
    try:
        math = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "math"), "m"), scenario="math")
        code = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "code"), "c"), scenario="code")
        loaded = len(engines.loads())
        service.restart()
        assert engines.recovered.wait(timeout=60)
        reloaded = [(adapter, version) for _, _, adapter, version, _ in engines.loads()[loaded:]]
        assert reloaded == [(adapter_name("math", math), math), (adapter_name("code", code), code)]
        assert engines.events[-1] == "resume" and "abort" not in engines.events
        assert serving.serving_adapter_runtime_load_id("math") == math
    finally:
        serving.shutdown()
    assert service.closed == 1 and serving.inference_admission_status["open"] is False


def test_a_failed_health_check_loads_the_served_full_weights_again_under_their_version(tmp_path):
    engines = RestartingEngines()
    service = WatchedService(engines, lost=1)
    serving = opened(FullWeightServingRuntime(ServiceEngines(engines, service), Handler(), health_interval_s=0.01))
    try:
        weights = saved_full_weights(tmp_path / "step-1")
        version = serving.activate_checkpoint(published_snapshot(weights, "w1"))
        calls = len(engines.events)
        service.restart()
        assert engines.recovered.wait(timeout=60)
        assert engines.events[calls:] == ["pause", ("recover", 1), ("load", "full", None, version, weights), "resume"]
        assert engines.runtime_load_ids() == [version]
    finally:
        serving.shutdown()


def test_recovery_that_replaces_no_engine_loads_nothing(engines, tmp_path):
    serving = opened(FullWeightServingRuntime(RunningEngines(engines), Handler()))
    serving.activate_checkpoint(published_snapshot(saved_full_weights(tmp_path / "step-1"), "w1"))
    calls = len(engines.events)
    serving.recover_engines()
    assert engines.events[calls:] == ["pause", ("recover", 0), "resume"]


def test_a_new_adapter_runtime_takes_over_no_adapter_and_stops_a_replaced_one(engines, tmp_path):
    first = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    artifact = published_snapshot(saved_adapter(tmp_path / "math"), "artifact-m")
    first.activate_checkpoint(artifact, scenario="math")
    served = first.served_artifact("artifact-m", "math")
    assert served is not None

    # The engines' load IDs do not prove which adapters are resident, so a new runtime loads the artifact again.
    restarted = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    assert not restarted.adopt(served)
    loads = len(engines.loads())
    version = restarted.activate_checkpoint(artifact, scenario="math")
    assert len(engines.loads()) == loads + 1
    current = restarted.served_artifact("artifact-m", "math")
    assert current is not None and current.model_name == adapter_name("math", version) != served.model_name

    # A newer snapshot replaces it; when its stop is due, the engines unload the old adapter.
    newer = published_snapshot(saved_adapter(tmp_path / "newer"), "n")
    restarted.activate_checkpoint(newer, scenario="math")
    restarted.stop_serving(current)
    assert ("unload", current.model_name) in engines.events
    # Stopping an unreferenced current adapter unloads it and frees the slot.
    assert restarted.served_artifact("wrong-artifact", "math") is None
    newer_served = restarted.served_artifact(newer.artifact_id, "math")
    assert newer_served is not None
    restarted.stop_serving(newer_served)
    assert ("unload", newer_served.model_name) in engines.events
    assert restarted.served_artifact(newer.artifact_id, "math") is None
    assert restarted.adapter_residency_status()["resident"] == 0


def test_recover_engines_drops_missing_adapter_and_resumes_in_one_restart(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    service = CountedService(engines, lost=1)
    serving = opened(
        AdapterServingRuntime(ServiceEngines(engines, service), Handler(), adapter_capacity=3, health_interval_s=0.01)
    )
    try:
        old_dir = saved_adapter(tmp_path / "old")
        old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
        live_ver = serving.activate_checkpoint(
            published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
        )
        shutil.rmtree(old_dir)
        seen = len(engines.events)
        service.restart()
        service.wait_for_a_whole_check()
        service.wait_for_a_whole_check()
        events = engines.events[seen:]
        assert not serving.recovery_pending
        assert serving.restore_adapters is None
        assert serving.serving_adapter_runtime_load_id("old") is None
        assert serving.served_artifact("old", "old") is None
        assert old_ver not in serving.loaded_artifact_ids
        assert serving.serving_adapter_runtime_load_id("live") == live_ver
        assert serving.served_artifact("live", "live") is not None
        assert events.count("abort") == 0
        assert sum(1 for event in events if isinstance(event, tuple) and event[0] == "recover") == 1
        assert events.count("resume") == 1
    finally:
        serving.shutdown()


def test_recover_engines_retries_transient_refusal_once_then_drops_persistent_refusal(tmp_path):
    class FailingBad(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.refuse_bad = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if self.refuse_bad and parse_adapter_name(adapter_name)[0] == "bad":
                raise RuntimeError("engine refused bad adapter")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FailingBad()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3))
    bad_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad"), "bad"), scenario="bad")
    good_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good"
    )
    engines.refuse_bad = True
    engines.dead = 1
    with pytest.raises(AdapterResidencyError, match=r"scenarios \['bad'\]"):
        serving.recover_engines()
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert serving.served_artifact("good", "good") is None

    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") is None
    assert bad_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("good") == good_ver
    assert serving.served_artifact("good", "good") is not None
    aborts = engines.events.count("abort")
    serving.recover_engines()
    assert engines.events.count("abort") == aborts


def test_recover_engines_keeps_retrying_when_engines_die_mid_restore(tmp_path):
    class DiesMidRestoreEngines(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.die_on_second = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if self.die_on_second and parse_adapter_name(adapter_name)[0] == "second":
                self.die_on_second = False
                self.dead = 1
                raise RuntimeError("engine died mid-restore")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    class HealthCheckedEngines(RunningEngines):
        def check_health(self) -> None:
            if self.backend.dead:
                raise RuntimeError("engine is dead")

    engines = DiesMidRestoreEngines()
    serving = opened(AdapterServingRuntime(HealthCheckedEngines(engines), Handler(), adapter_capacity=3))
    first = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "first"), "first"), scenario="first"
    )
    second = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "second"), "second"), scenario="second"
    )
    engines.dead = 1
    engines.die_on_second = True
    with pytest.raises(AdapterResidencyError, match="engines are unhealthy"):
        serving.recover_engines()
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["first", "second"]
    assert serving.served_artifact("first", "first") is None
    assert serving.served_artifact("second", "second") is None

    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.serving_adapter_runtime_load_id("first") == first
    assert serving.serving_adapter_runtime_load_id("second") == second


def test_recover_engines_propagates_owner_lost_during_restore(tmp_path):
    fence = InferenceOwnerLostError("superseded")

    class FencedHealthEngines(RunningEngines):
        def __init__(self, backend) -> None:
            super().__init__(backend)
            self.fence_health = False

        def check_health(self) -> None:
            if self.fence_health:
                raise fence

    class FencedLoadEngines(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.fail_math = False
            self.fence_math = False

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if parse_adapter_name(adapter_name)[0] == "math":
                if self.fence_math:
                    raise fence
                if self.fail_math:
                    raise RuntimeError("math refused")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = FencedLoadEngines()
    wrapped = FencedHealthEngines(engines)
    serving = opened(AdapterServingRuntime(wrapped, Handler(), adapter_capacity=2))
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "math"), "math"), scenario="math")

    engines.dead = 1
    engines.fence_math = True
    with pytest.raises(InferenceOwnerLostError) as caught:
        serving.recover_engines()
    assert caught.value is fence

    engines.fence_math = False
    engines.fail_math = True
    engines.dead = 1
    wrapped.fence_health = True
    with pytest.raises(InferenceOwnerLostError) as caught_health:
        serving.recover_engines()
    assert caught_health.value is fence


def test_activate_checkpoint_proceeds_when_missing_peer_adapter_cannot_reload(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    serving = opened(AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=2))
    old_dir = saved_adapter(tmp_path / "old")
    old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
    live_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
    )
    shutil.rmtree(old_dir)
    engines.dead = 1
    third_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "third"), "third"), scenario="third"
    )
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("old") is None
    assert old_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("live") == live_ver
    assert serving.serving_adapter_runtime_load_id("third") == third_ver
    assert serving.served_artifact("live", "live") is not None
    assert serving.served_artifact("third", "third") is not None
    assert engines.events[-1] == "resume"


def test_recover_engines_skips_missing_adapter_before_activate_and_unload(tmp_path):
    class QuarantineOnUnknownUnload(Engines):
        def __init__(self) -> None:
            super().__init__()
            self.quarantined = False
            self.loaded_names: list[str] = []
            self.unloaded_names: list[str] = []

        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            self.loaded_names.append(adapter_name)
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

        def unload_adapter(self, name):
            self.unloaded_names.append(name)
            self.quarantined = True
            raise RuntimeError(f"unknown adapter {name}")

        def binding_uncertain(self) -> bool:
            return self.quarantined

    class QuarantineCheckedEngines(RunningEngines):
        def check_health(self) -> None:
            if self.backend.quarantined:
                raise RuntimeError("the inference component needs binding recovery")

    engines = QuarantineOnUnknownUnload()
    serving = opened(AdapterServingRuntime(QuarantineCheckedEngines(engines), Handler(), adapter_capacity=3))
    old_dir = saved_adapter(tmp_path / "old")
    old_ver = serving.activate_checkpoint(published_snapshot(old_dir, "old"), scenario="old")
    old_name = adapter_name("old", old_ver)
    live_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "live"), "live"), scenario="live"
    )
    shutil.rmtree(old_dir)
    engines.loaded_names.clear()
    engines.unloaded_names.clear()
    engines.dead = 1
    serving.recover_engines()
    assert old_name not in engines.loaded_names
    assert old_name not in engines.unloaded_names
    assert not engines.quarantined
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("old") is None
    assert old_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("live") == live_ver
    assert serving.served_artifact("live", "live") is not None
    assert engines.events[-1] == "resume"


def remote_quarantining_runtime(tmp_path: Path, *, engines_healthy_on_refusal: bool):
    from reef.core.http import remote
    from reef.inference.remote.config import RemoteComponent, RemoteInferenceSettings
    from reef.inference.remote.runtime import ComponentEngines
    from reef.inference.remote.service import RemoteInferenceService

    class FakeRemoteControl:
        def __init__(self) -> None:
            self.url = "http://remote.test/groups/default"
            self.owner_sequence: int | None = None
            self.instance = "comp-1"
            self.engines_running = False
            self.uncertain = False
            self.engines_healthy = True
            self.refuse_bad = False
            self.load_ids: list[str] = []
            self.attempted_loads: list[str] = []
            self.events: list[object] = []

        def call(self, method, route, *, payload=None, upload_stream=None, query=None, timeout_s=0):
            if (method, route) == remote.START:
                self.engines_running = True
                self.uncertain = False
                self.engines_healthy = True
                self.load_ids = []
                self.events.append("start")
                return {"ok": True, "instance": self.instance, "request_pinning": True}
            if (method, route) == remote.STOP:
                self.engines_running = False
                self.uncertain = False
                self.engines_healthy = True
                self.load_ids = []
                self.events.append("stop")
                return {"ok": True}
            if (method, route) == remote.HEALTH:
                return remote.health_report(
                    self.instance,
                    engines=self.engines_running,
                    pinned=True,
                    uncertain=self.uncertain,
                    engines_healthy=self.engines_healthy,
                )
            if (method, route) == remote.INITIALIZE:
                self.load_ids = [payload["runtime_load_id"]]
                self.events.append(("init", payload["runtime_load_id"]))
                return {"ok": True}
            if (method, route) == remote.LOAD_IDS:
                return {"runtime_load_ids": list(self.load_ids)}
            if (method, route) == remote.PAUSE:
                self.events.append("pause")
                return {"ok": True}
            if (method, route) == remote.RESUME:
                if self.uncertain:
                    raise RuntimeError("remote inference POST resume returned 503: engine recovery is required")
                self.events.append("resume")
                return {"ok": True}
            if (method, route) == remote.RECOVER:
                self.events.append("recover")
                return {"ok": True, "replaced": 0}
            if (method, route) == remote.WEIGHTS:
                name = query["adapter_name"]
                self.attempted_loads.append(name)
                if self.uncertain:
                    raise RuntimeError(
                        "remote inference PUT weights returned 409: "
                        "pause and drain before loading weights; recover uncertain engines"
                    )
                if self.refuse_bad and parse_adapter_name(name)[0] == "bad":
                    self.uncertain = True
                    self.engines_healthy = engines_healthy_on_refusal
                    raise RuntimeError(f"remote inference PUT weights returned 500: engine refused {name}")
                self.load_ids = [query["runtime_load_id"]]
                self.events.append(("load", name))
                return {"ok": True}
            if method == "DELETE" and route.startswith("adapters/"):
                if self.uncertain:
                    raise RuntimeError(
                        "remote inference DELETE adapters returned 503: recover uncertain engines before unloading"
                    )
                self.events.append(("unload", route))
                return {"ok": True}
            raise AssertionError(f"unexpected remote call: {method} {route}")

        def close(self) -> None:
            return

    settings = RemoteInferenceSettings(components=(RemoteComponent("http://remote.test"),))
    service = RemoteInferenceService(
        settings,
        engine="sglang",
        engine_config={"model_path": "test-model"},
        num_gpus=1,
        control_token="token",
        request_pinning=True,
        weight_layout="adapter",
    )
    fake = FakeRemoteControl()
    service.control = fake
    service.set_owner_sequence(1)
    serving = opened(AdapterServingRuntime(ComponentEngines(service), Handler(), adapter_capacity=3))
    bad_ver = serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad"), "bad"), scenario="bad")
    good_ver = serving.activate_checkpoint(
        published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good"
    )
    fake.attempted_loads.clear()
    return serving, service, fake, bad_ver, good_ver


def test_recover_engines_isolates_quarantining_adapter_refusal_without_blaming_healthy_peer(tmp_path):
    serving, service, fake, bad_ver, good_ver = remote_quarantining_runtime(tmp_path, engines_healthy_on_refusal=True)
    good_name = adapter_name("good", good_ver)
    fake.refuse_bad = True
    fake.engines_running = False

    with pytest.raises(AdapterResidencyError, match=r"scenarios \['bad'\]"):
        serving.recover_engines()
    assert fake.uncertain is True
    with pytest.raises(RuntimeError, match="binding recovery"):
        service.check_health()
    service.check_engines_health()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["bad", "good"]
    assert serving.failed_restore_names == {adapter_name("bad", bad_ver)}

    fake.attempted_loads.clear()
    with pytest.raises(AdapterResidencyError, match="quarantined its bindings"):
        serving.recover_engines()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["good"]
    assert serving.failed_restore_names == set()

    fake.attempted_loads.clear()
    serving.recover_engines()
    assert fake.attempted_loads == [good_name]
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") is None
    assert bad_ver not in serving.loaded_artifact_ids
    assert serving.serving_adapter_runtime_load_id("good") == good_ver
    assert serving.served_artifact("good", "good") is not None


def test_recover_engines_keeps_restore_targets_when_quarantined_engines_are_unhealthy(tmp_path):
    serving, service, fake, bad_ver, good_ver = remote_quarantining_runtime(tmp_path, engines_healthy_on_refusal=False)
    good_name = adapter_name("good", good_ver)
    fake.refuse_bad = True
    fake.engines_running = False

    with pytest.raises(AdapterResidencyError, match="engines are unhealthy"):
        serving.recover_engines()
    assert fake.uncertain is True
    with pytest.raises(RuntimeError, match="engines are unhealthy"):
        service.check_engines_health()
    assert good_name not in fake.attempted_loads
    assert serving.recovery_pending
    assert serving.restore_adapters is not None
    assert [adapter.scenario for adapter in serving.restore_adapters] == ["bad", "good"]
    assert serving.failed_restore_names == set()

    fake.refuse_bad = False
    serving.recover_engines()
    assert not serving.recovery_pending
    assert serving.restore_adapters is None
    assert serving.serving_adapter_runtime_load_id("bad") == bad_ver
    assert serving.serving_adapter_runtime_load_id("good") == good_ver


def test_dropped_scenarios_track_generations_and_clear_on_ack_or_reactivation(tmp_path):
    class CheckingFilesEngines(Engines):
        def load_weight_files(self, files, *, adapter_name, runtime_load_id):
            if not files.path.is_dir():
                raise RuntimeError(f"weight files directory does not exist: {files.path}")
            super().load_weight_files(files, adapter_name=adapter_name, runtime_load_id=runtime_load_id)

    engines = CheckingFilesEngines()
    serving = opened(
        AdapterServingRuntime(RunningEngines(engines), Handler(), adapter_capacity=3, model_path="Qwen/Qwen3-8B")
    )
    bad_dir_1 = saved_adapter(tmp_path / "bad-1")
    serving.activate_checkpoint(published_snapshot(bad_dir_1, "bad-1"), scenario="bad")
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "good"), "good"), scenario="good")

    # First permanent drop records generation 1 and leaves healthy peers absent.
    shutil.rmtree(bad_dir_1)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 1}

    # Acknowledging a stale generation preserves the current drop; matching generation clears it.
    serving.acknowledge_dropped_scenarios({"bad": 0})
    assert serving.dropped_scenarios() == {"bad": 1}
    serving.acknowledge_dropped_scenarios({"bad": 1})
    assert serving.dropped_scenarios() == {}

    # A second permanent drop advances the generation monotonically, and adapter reactivation clears it.
    bad_dir_2 = saved_adapter(tmp_path / "bad-2")
    serving.activate_checkpoint(published_snapshot(bad_dir_2, "bad-2"), scenario="bad")
    shutil.rmtree(bad_dir_2)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 2}
    serving.acknowledge_dropped_scenarios({"bad": 1})
    assert serving.dropped_scenarios() == {"bad": 2}
    serving.activate_checkpoint(published_snapshot(saved_adapter(tmp_path / "bad-3"), "bad-3"), scenario="bad")
    assert serving.dropped_scenarios() == {}

    # Base-root reactivation also clears a pending drop for that scenario.
    bad_dir_4 = saved_adapter(tmp_path / "bad-4")
    serving.activate_checkpoint(published_snapshot(bad_dir_4, "bad-4"), scenario="bad")
    shutil.rmtree(bad_dir_4)
    engines.dead = 1
    serving.recover_engines()
    assert serving.dropped_scenarios() == {"bad": 3}
    serving.activate_checkpoint(published_snapshot(saved_base_root(tmp_path / "base"), "base"), scenario="bad")
    assert serving.dropped_scenarios() == {}

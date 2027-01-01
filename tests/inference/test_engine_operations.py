"""The engine operations that SGLang and vLLM share: ``EngineInferenceBackend`` and ``EngineWorker``.

Each test runs once for each engine, because each engine's backend is the shared class with the engine's
description, and each worker is a thin subclass of the shared class. A test checks the engine-specific part only where the engines differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.runtime_stubs import RunningEngines
from tests.support.stub_engine import bare_worker

from reef.core.weight_layout import WeightFiles
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import UniProcExecutor
from reef.inference.contracts import InferenceHandler
from reef.inference.deployment import InferenceConnection
from reef.inference.engines import worker as engine_worker
from reef.inference.engines.control import EngineDescription, EngineInferenceBackend, EngineInferenceService
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.service import SGLangInferenceService
from reef.inference.engines.sglang.worker import SGLangWorker
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.service import VLLMInferenceService
from reef.inference.engines.vllm.worker import VLLMWorker
from reef.inference.engines.worker import EngineSlots, EngineWorker
from reef.inference.serving import AdapterServingRuntime


@dataclass(frozen=True)
class Engine:
    """One serving engine's classes. ``name`` is its display name in errors."""

    name: str
    description: EngineDescription
    worker_class: type[EngineWorker]

    def backend(self, *workers: Any) -> EngineInferenceBackend:
        return EngineInferenceBackend(UniProcExecutor.from_workers(list(workers)), self.description)

    def service(self) -> EngineInferenceService:
        if self.name == "SGLang":
            return SGLangInferenceService(SGLangSettings("model", 1, 1, 1))
        return VLLMInferenceService(VLLMSettings("model", 1, 1, 1))

    def worker(self, group: SimpleNamespace, pause_mode: str = "in_place") -> EngineWorker:
        """A worker whose engine slots are ``group.all_engines``."""
        if self.name == "SGLang":
            return bare_worker(self.worker_class, self.name, pause_mode, cluster=SimpleNamespace(group=group))
        return bare_worker(self.worker_class, self.name, pause_mode, group=group)


ENGINES = [
    Engine("SGLang", SGLangSettings.engine, SGLangWorker),
    Engine("vLLM", VLLMSettings.engine, VLLMWorker),
]


@pytest.fixture(params=ENGINES, ids=lambda engine: engine.name)
def engine(request: pytest.FixtureRequest) -> Engine:
    return request.param


@pytest.fixture
def ray_get(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``ray.get`` return the values that the fake engines' ``remote`` calls return."""
    monkeypatch.setattr("ray.get", lambda refs, **_: list(refs))


class Receiver:
    """The control worker of one inference service, as the backend calls it."""

    def __init__(self, versions: Any = ("weights:1", "weights:1")) -> None:
        self.versions = versions
        self.paused = False
        self.closed = False

    def inference_url(self) -> str:
        return "http://inference:8000"

    def get_runtime_load_ids(self) -> Any:
        return self.versions

    def pause_generation_for_update(self) -> None:
        self.paused = True

    def continue_generation_after_update(self) -> None:
        self.paused = False

    def shutdown(self) -> None:
        self.closed = True


class Remote:
    """One Ray actor method of a fake engine: records each call in ``calls`` and returns ``result``."""

    def __init__(self, calls: list[tuple[str, tuple, dict]], name: str, result: Any = None) -> None:
        self.calls, self.name, self.result = calls, name, result

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((self.name, args, kwargs))
        return self.result


def test_service_adapts_only_connections_with_a_control_executor_without_owning_workers(engine: Engine) -> None:
    receiver = Receiver()
    service = engine.service()
    operations = service.backend(InferenceConnection(UniProcExecutor.from_workers([receiver])))

    assert operations.inference_url() == "http://inference:8000"
    assert operations.runtime_load_ids() == ("weights:1", "weights:1")
    operations.pause()
    operations.pause()
    assert receiver.paused
    operations.resume()
    assert not receiver.paused
    service.close()
    assert not receiver.closed
    assert operations.runtime_load_ids() == ("weights:1", "weights:1")
    with pytest.raises(ValueError, match=f"{engine.name} inference connection has no control executor"):
        service.backend(InferenceConnection(None))


@pytest.mark.property
@pytest.mark.parametrize("engine", ENGINES, ids=lambda e: e.name)
@settings(max_examples=32, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=100), max_size=5), st.sampled_from([None, 1, ""]))
def test_receiver_refuses_malformed_ids_at_any_position_before_publication(engine, versions, invalid):
    valid = [f"weights:{n}" for n in versions]
    receiver = Receiver(valid)
    executor = UniProcExecutor.from_workers([receiver])
    try:
        backend = EngineInferenceBackend(executor, engine.description)
        assert backend.runtime_load_ids() == tuple(valid)
        for i in range(len(valid) + 1):
            receiver.versions = [*valid[:i], invalid, *valid[i:]]
            with pytest.raises(RuntimeError, match="invalid runtime load IDs"):
                backend.runtime_load_ids()
        for malformed in ("weights:1", b"weights:1", {"engine": "weights:1"}):
            receiver.versions = malformed
            with pytest.raises(RuntimeError, match="invalid runtime load IDs"):
                backend.runtime_load_ids()
    finally:
        executor.shutdown()


@pytest.mark.property
@pytest.mark.parametrize("engine", ENGINES, ids=lambda e: e.name)
@settings(max_examples=40, deadline=None)
@given(st.integers() | st.booleans() | st.none() | st.lists(st.integers(), max_size=3) | st.floats())
@example(0)
@example(2)
@example(-1)
@example(True)
@example(2.0)
def test_receiver_recovery_only_accepts_nonnegative_integer_counts(engine, replaced):
    receiver = Receiver()
    receiver.recover_updatable_engines = lambda: replaced
    executor = UniProcExecutor.from_workers([receiver])
    try:
        backend = EngineInferenceBackend(executor, engine.description)
        if type(replaced) is int and replaced >= 0:
            assert backend.recover() == replaced
        else:
            with pytest.raises(RuntimeError, match="invalid replaced-engine count"):
                backend.recover()
    finally:
        executor.shutdown()


@pytest.mark.parametrize("fail_second", [False, True])
def test_initial_version_stamping_keeps_receiver_paused_on_partial_failure(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, fail_second: bool
) -> None:
    versions = ["native:0", "native:0"]

    class EngineGroup:
        def collective_rpc(self, method, *, args, timeout):
            assert method == "set_runtime_load_id"
            versions[0] = args[0]
            if fail_second:
                raise TimeoutError("second engine acknowledgement lost")
            versions[1] = args[0]

    receiver = Receiver(versions)
    receiver.updatable_engines = lambda: [object(), object()]
    monkeypatch.setattr(RayExecutor, "from_workers", lambda workers: EngineGroup())
    operations = engine.backend(receiver)
    operations.pause()
    if fail_second:
        with pytest.raises(TimeoutError, match="acknowledgement lost"):
            operations.initialize_version("reef:initial")
        assert operations.runtime_load_ids() == ("reef:initial", "native:0")
    else:
        operations.initialize_version("reef:initial")
        assert operations.runtime_load_ids() == ("reef:initial", "reef:initial")
    assert receiver.paused


@pytest.mark.parametrize("last_result", [{"success": False, "message": "busy"}, {"success": True}, None])
def test_adapter_eviction_requires_every_engine_acknowledgement(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, last_result: Any
) -> None:
    unloaded = []
    results = [{"success": True}, last_result]

    class EngineGroup:
        def collective_rpc(self, method, *, kwargs, timeout):
            assert method == "unload_lora_adapter"
            unloaded.extend(kwargs["lora_name"] for _ in results)
            return results

    monkeypatch.setattr(RayExecutor, "from_workers", lambda workers: EngineGroup())
    operations = engine.backend(SimpleNamespace(updatable_engines=lambda: [object(), object()]))
    # SGLang may answer an unload with no result; vLLM always answers.
    accepted = last_result == {"success": True} or (last_result is None and engine.description.unload_result_optional)
    if accepted:
        operations.unload_adapter("scenario/weights:2")
    else:
        with pytest.raises(RuntimeError, match="engine kept adapter"):
            operations.unload_adapter("scenario/weights:2")
    assert unloaded == ["scenario/weights:2", "scenario/weights:2"]


def test_worker_loads_an_adapter_directory_into_every_engine_then_stamps_the_version(
    engine: Engine, ray_get: None
) -> None:
    calls: list[tuple[str, tuple, dict]] = []

    def adapter_engine(result: Any = None) -> SimpleNamespace:
        return SimpleNamespace(
            load_lora_adapter_from_disk=Remote(calls, "load", result), set_runtime_load_id=Remote(calls, "version")
        )

    group = SimpleNamespace(all_engines=[adapter_engine(), adapter_engine()])
    worker = engine.worker(group)
    backend = engine.backend(worker)
    files = WeightFiles(Path("/ckpt/adapter"), "adapter")
    with pytest.raises(ValueError, match="adapter name is given exactly for adapter weight files"):
        backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:1")
    backend.load_weight_files(files, adapter_name="reef-adapter-math.v1", runtime_load_id="inc:1")
    assert [name for name, _, _ in calls] == ["load", "load", "version", "version"]
    assert calls[0][2] == {"lora_name": "reef-adapter-math.v1", "lora_path": "/ckpt/adapter"}
    assert calls[2][1] == ("inc:1",)
    calls.clear()
    worker.load_adapter_from_disk("reef-adapter-math.v1", "/ckpt/adapter")
    assert [name for name, _, _ in calls] == ["load", "load"]
    group.all_engines = [adapter_engine({"success": False, "message": "no adapter_config.json"})]
    with pytest.raises(RuntimeError, match=f"{engine.name} refused adapter 'x': no adapter_config.json"):
        worker.load_adapter_from_disk("x", "/p", "inc:2")
    group.all_engines = [None]
    with pytest.raises(RuntimeError, match=f"no {engine.name} engines can load an adapter"):
        worker.load_adapter_from_disk("x", "/p", "inc:2")


def test_worker_reloads_full_weights_into_every_engine_with_the_version(engine: Engine, ray_get: None) -> None:
    calls: list[tuple[str, tuple, dict]] = []

    def weights_engine(result: Any = None) -> SimpleNamespace:
        return SimpleNamespace(update_weights_from_disk=Remote(calls, "update", result))

    group = SimpleNamespace(all_engines=[weights_engine(), weights_engine({"success": True})])
    worker = engine.worker(group)
    backend = engine.backend(worker)
    # A repeated load of the same files reaches every engine again.
    files = WeightFiles(Path("/ckpt/hf"), "full")
    with pytest.raises(ValueError, match="adapter name is given exactly for adapter weight files"):
        backend.load_weight_files(files, adapter_name="wrong", runtime_load_id="inc:3")
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    assert calls == [("update", (), {"model_path": "/ckpt/hf", "runtime_load_id": "inc:3"})] * 4
    group.all_engines = [weights_engine({"success": False})]
    with pytest.raises(RuntimeError, match=f"{engine.name} refused weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:3")
    group.all_engines = []
    with pytest.raises(RuntimeError, match=f"no {engine.name} engines can load weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:3")


def test_worker_pauses_in_the_configured_mode_and_recovers_only_dead_engines(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, ray_get: None
) -> None:
    events: list[Any] = []
    monkeypatch.setattr("ray.wait", lambda refs, **_: (list(refs), []))

    def control_engine(name: str) -> SimpleNamespace:
        return SimpleNamespace(
            check_health=SimpleNamespace(remote=lambda: object()),
            pause_generation=SimpleNamespace(remote=lambda mode: events.append((name, "pause", mode))),
            continue_generation=SimpleNamespace(remote=lambda: events.append((name, "resume"))),
        )

    def restart_dead_engines() -> None:
        events.append("recover")
        group.all_engines = [slot or control_engine("new") for slot in group.all_engines]

    group = SimpleNamespace(all_engines=[control_engine("a"), None, None], recover=restart_dead_engines)
    slots = EngineSlots(engine.worker(group, pause_mode="retract"))
    slots.pause()
    slots.resume()
    assert events == [("a", "pause", "retract"), ("a", "resume")]
    assert slots.recover() == 2
    assert events[-1] == "recover"
    assert slots.recover() == 0
    assert events.count("recover") == 1, "nothing dead: no second recovery"


def test_worker_check_health_and_recover_replace_dead_and_hung_server_processes(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    healthy_ref = ("ok",)
    dead_ref = ("dead",)
    hung_ref = ("hung",)
    retired: list[Any] = []
    relaunch_calls = 0

    def fake_get(refs: list[Any], **_: Any) -> list[Any]:
        values = []
        for ref in refs:
            if ref == dead_ref:
                raise RuntimeError("server process is not running")
            values.append(ref)
        return values

    def fake_wait(refs: list[Any], **_: Any) -> tuple[list[Any], list[Any]]:
        ready = [ref for ref in refs if ref != hung_ref]
        pending = [ref for ref in refs if ref == hung_ref]
        return ready, pending

    def raise_submit() -> Any:
        raise RuntimeError("actor unreachable")

    monkeypatch.setattr("ray.get", fake_get)
    monkeypatch.setattr("ray.wait", fake_wait)
    monkeypatch.setattr(engine_worker, "retire_engines", retired.extend)

    healthy = SimpleNamespace(name="healthy", check_health=SimpleNamespace(remote=lambda: healthy_ref))
    dead = SimpleNamespace(name="dead", check_health=SimpleNamespace(remote=lambda: dead_ref))
    hung = SimpleNamespace(name="hung", check_health=SimpleNamespace(remote=lambda: hung_ref))
    unreachable = SimpleNamespace(name="unreachable", check_health=SimpleNamespace(remote=raise_submit))

    def restart_dead_engines() -> None:
        nonlocal relaunch_calls
        relaunch_calls += 1
        group.all_engines = [slot or healthy for slot in group.all_engines]

    group = SimpleNamespace(all_engines=[healthy, dead], recover=restart_dead_engines)
    worker = engine.worker(group)
    with pytest.raises(RuntimeError, match="server process is not running"):
        worker.check_health()
    group.all_engines = [healthy, dead, hung, unreachable]
    with pytest.raises(RuntimeError, match="actor unreachable"):
        worker.check_health()
    slots = EngineSlots(worker)
    assert slots.recover() == 3
    assert retired == [dead, hung, unreachable]
    assert relaunch_calls == 1
    assert group.all_engines == [healthy, healthy, healthy, healthy]
    worker.check_health()
    assert slots.recover() == 0
    assert relaunch_calls == 1


def test_engine_control_reaches_only_the_live_engines(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, ray_get: None
) -> None:
    calls: list[tuple[str, tuple, dict]] = []
    live = SimpleNamespace(
        check_health=SimpleNamespace(remote=lambda: object()),
        pause_generation=Remote(calls, "pause_generation"),
        continue_generation=Remote(calls, "continue_generation"),
        get_runtime_load_id=Remote(calls, "get_runtime_load_id", "weights:1"),
    )
    group = SimpleNamespace(all_engines=[None, live])
    retired = []
    monkeypatch.setattr("ray.wait", lambda refs, **_: (list(refs), []))
    monkeypatch.setattr(engine_worker, "retire_engines", retired.extend)
    worker = engine.worker(group, pause_mode="retract")

    assert worker.get_runtime_load_ids() == ["weights:1"]
    worker.pause_generation_for_update()
    worker.continue_generation_after_update()
    assert worker.updatable_engines() == [live]
    assert worker.terminate_updatable_engines() == 1
    assert group.all_engines == [None, None]
    assert retired == [live]
    assert [name for name, _, _ in calls] == ["get_runtime_load_id", "pause_generation", "continue_generation"]


@pytest.mark.property
@pytest.mark.parametrize("mode", ["in_place", "retract"])
def test_paused_recovery_retains_the_live_slots_and_repauses_exactly_when_replacing(
    engine: Engine, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    retired = []
    events = []

    def fake_get(refs, **kwargs):
        if any(ref[0] == "dead" for ref in refs):
            raise RuntimeError("server process is not running")
        return list(refs)

    def slot(name, failed=False):
        def pause(selected):
            if failed:
                raise ConnectionError("server process exited")
            events.append((name, selected))
            return "paused", name

        return SimpleNamespace(
            name=name,
            check_health=SimpleNamespace(remote=lambda: ("dead" if failed else "ok", name)),
            pause_generation=SimpleNamespace(remote=pause),
        )

    def recover():
        group.all_engines = [current or slot(f"replacement-{i}") for i, current in enumerate(group.all_engines)]

    monkeypatch.setattr("ray.get", fake_get)
    monkeypatch.setattr("ray.wait", lambda refs, **_: (list(refs), []))
    monkeypatch.setattr(engine_worker, "retire_engines", retired.extend)
    for failed in product((False, True), repeat=3):
        events.clear()
        retired.clear()
        initial = [slot(f"initial-{i}", dead) for i, dead in enumerate(failed)]
        live = [item.name for i, item in enumerate(initial) if not failed[i]]
        group = SimpleNamespace(all_engines=initial.copy(), recover=recover)
        worker = engine.worker(group, pause_mode=mode)
        assert worker.pause_generation_for_update() == [("paused", name) for name in live]
        assert retired == [item for i, item in enumerate(initial) if failed[i]]
        assert group.all_engines == [None if failed[i] else item for i, item in enumerate(initial)]
        assert worker.control.paused and worker.control.pause_confirmed
        assert events == [(name, mode) for name in live]

        assert worker.recover_updatable_engines() == sum(failed)
        final = [f"replacement-{i}" if dead else f"initial-{i}" for i, dead in enumerate(failed)]
        assert [item.name for item in group.all_engines] == final
        assert worker.control.paused and worker.control.pause_confirmed
        expected = live + final if any(failed) else live
        assert events == [(name, mode) for name in expected]


def test_worker_refuses_to_load_adapters_or_weights_onto_partial_engines(engine: Engine, ray_get: None) -> None:
    calls: list[tuple[str, tuple, dict]] = []
    live = SimpleNamespace(
        load_lora_adapter_from_disk=Remote(calls, "load"),
        set_runtime_load_id=Remote(calls, "version"),
        update_weights_from_disk=Remote(calls, "update"),
    )
    group = SimpleNamespace(all_engines=[live, None])
    worker = engine.worker(group)

    with pytest.raises(RuntimeError, match=f"1 of 2 {engine.name} engines are down and cannot load an adapter"):
        worker.load_adapter_from_disk("math", "/ckpt/adapter", "inc:1")
    with pytest.raises(RuntimeError, match=f"1 of 2 {engine.name} engines are down and cannot load weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:1")
    assert calls == []


@pytest.mark.parametrize("mode", ["in_place", "retract"])
def test_recovery_stays_paused_across_missing_and_failed_replacements_until_the_group_is_live(
    mode: str, engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    class UnusedHandler(InferenceHandler):
        async def inference(self, artifact, path, payload):
            raise AssertionError("unused")

    events: list[tuple[str, str]] = []
    retired: list[Any] = []
    resume_restored_calls = 0

    def fake_get(refs: list[Any], **_: Any) -> list[Any]:
        for ref in refs:
            if isinstance(ref, tuple) and ref[0] == "dead":
                raise RuntimeError("server process is not running")
        return list(refs)

    def make_engine(name: str, *, healthy: bool) -> SimpleNamespace:
        tag = "ok" if healthy else "dead"
        return SimpleNamespace(
            name=name,
            check_health=SimpleNamespace(remote=lambda: (tag, name)),
            pause_generation=SimpleNamespace(remote=lambda mode: events.append((name, mode)) or ("paused", name)),
            continue_generation=SimpleNamespace(remote=lambda: events.append((name, "resume")) or ("resumed", name)),
        )

    healthy = make_engine("healthy", healthy=True)
    initial_dead = make_engine("initial-dead", healthy=False)
    dying_replacement = make_engine("dying-replacement", healthy=False)
    healthy_replacement = make_engine("healthy-replacement", healthy=True)
    replacements = iter([None, dying_replacement, healthy_replacement])

    def restart_dead_engines() -> None:
        group.all_engines = [slot or next(replacements) for slot in group.all_engines]

    monkeypatch.setattr("ray.get", fake_get)
    monkeypatch.setattr("ray.wait", lambda refs, **_: (list(refs), []))
    monkeypatch.setattr(engine_worker, "retire_engines", retired.extend)
    monkeypatch.setattr(
        RayExecutor, "from_workers", lambda workers: SimpleNamespace(collective_rpc=lambda *args, **kwargs: None)
    )
    group = SimpleNamespace(all_engines=[healthy, initial_dead], recover=restart_dead_engines)
    worker = engine.worker(group, pause_mode=mode)
    worker.inference_url = lambda: "http://inference:8000"
    serving = AdapterServingRuntime(
        RunningEngines(engine.backend(worker)), UnusedHandler(), adapter_capacity=2, health_interval_s=3600.0
    )
    serving.open()
    try:
        assert serving.residency.current_adapters() == ()
        original_resume_restored = serving.resume_restored

        def record_resume_restored() -> None:
            nonlocal resume_restored_calls
            resume_restored_calls += 1
            original_resume_restored()

        serving.resume_restored = record_resume_restored
        events.clear()

        # Recovery first returns an empty slot, then a replacement that dies before it can pause.
        for failed in ([initial_dead], [initial_dead, dying_replacement]):
            with pytest.raises(RuntimeError, match=f"1 of 2 {engine.name} engine slots are empty after recovery"):
                serving.recover_engines()
            assert retired == failed
            assert group.all_engines == [healthy, None]
            assert worker.control.paused is True
            assert worker.control.pause_confirmed is False
            assert serving.recovery_pending is True
            assert resume_restored_calls == 0
            assert events and all(event == ("healthy", mode) for event in events)
            if len(failed) == 1:
                assert events == [("healthy", mode)]

        serving.recover_engines()
        assert group.all_engines == [healthy, healthy_replacement]
        assert worker.control.paused is False
        assert worker.control.pause_confirmed is False
        assert serving.recovery_pending is False
        assert resume_restored_calls == 1
        assert [event for event in events if event[1] == "resume"] == [
            ("healthy", "resume"),
            ("healthy-replacement", "resume"),
        ]
    finally:
        serving.shutdown()

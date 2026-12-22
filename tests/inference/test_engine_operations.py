"""The engine operations that SGLang and vLLM share: ``EngineInferenceBackend`` and ``EngineWorker``.

Each test runs once for each engine, because each engine's backend and worker are thin subclasses of the shared
classes. A test checks the engine-specific part only where the engines differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from tests.support.stub_engine import bare_worker

from reef.core.weight_layout import WeightFiles
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import UniProcExecutor
from reef.inference.deployment import InferenceConnection
from reef.inference.engines import worker as engine_worker
from reef.inference.engines.control import EngineInferenceBackend, EngineInferenceService
from reef.inference.engines.sglang.backend import SGLangInferenceBackend
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.service import SGLangInferenceService
from reef.inference.engines.sglang.worker import SGLangWorker
from reef.inference.engines.vllm.backend import VLLMInferenceBackend
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.service import VLLMInferenceService
from reef.inference.engines.vllm.worker import VLLMWorker
from reef.inference.engines.worker import EngineSlots, EngineWorker


@dataclass(frozen=True)
class Engine:
    """One serving engine's classes. ``name`` is its display name in errors."""

    name: str
    backend_class: type[EngineInferenceBackend]
    worker_class: type[EngineWorker]

    def backend(self, *workers: Any) -> EngineInferenceBackend:
        return self.backend_class(UniProcExecutor.from_workers(list(workers)))

    def service(self) -> EngineInferenceService:
        if self.name == "SGLang":
            return SGLangInferenceService(SGLangSettings("model", 1, 1, 1))
        return VLLMInferenceService(VLLMSettings("model", 1, 1, 1))

    def worker(self, group: SimpleNamespace, pause_mode: str = "in_place") -> EngineWorker:
        """A worker whose engine slots are ``group.all_engines``."""
        if self.name == "SGLang":
            return bare_worker(self.worker_class, self.name, pause_mode, cluster=SimpleNamespace(group=group))
        return bare_worker(self.worker_class, self.name, pause_mode, group=group)


ENGINES = [Engine("SGLang", SGLangInferenceBackend, SGLangWorker), Engine("vLLM", VLLMInferenceBackend, VLLMWorker)]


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


@pytest.mark.parametrize("versions", ["weights:1", [None], [1], [""], {"engine": "weights:1"}])
def test_receiver_rejects_malformed_versions_before_publication(engine: Engine, versions: Any) -> None:
    with pytest.raises(RuntimeError, match="invalid runtime load IDs"):
        engine.backend(Receiver(versions)).runtime_load_ids()


def test_receiver_preserves_mixed_versions_for_coordinator_consistency_check(engine: Engine) -> None:
    assert engine.backend(Receiver(["weights:1", "weights:2"])).runtime_load_ids() == ("weights:1", "weights:2")


def test_receiver_preserves_pause_failure_without_attempting_resume(engine: Engine) -> None:
    class UncertainReceiver(Receiver):
        def pause_generation_for_update(self) -> None:
            self.paused = True
            raise TimeoutError("pause acknowledgement lost")

    receiver = UncertainReceiver()
    with pytest.raises(TimeoutError, match="acknowledgement lost"):
        engine.backend(receiver).pause()
    assert receiver.paused


@pytest.mark.parametrize("replaced", [0, 2])
def test_receiver_recovery_returns_the_refilled_engine_count(engine: Engine, replaced: int) -> None:
    receiver = Receiver()
    receiver.recover_updatable_engines = lambda: replaced
    assert engine.backend(receiver).recover() == replaced


@pytest.mark.parametrize("replaced", [-1, True, None, [object()]])
def test_receiver_recovery_rejects_a_malformed_engine_count(engine: Engine, replaced: Any) -> None:
    receiver = Receiver()
    receiver.recover_updatable_engines = lambda: replaced
    with pytest.raises(RuntimeError, match="invalid replaced-engine count"):
        engine.backend(receiver).recover()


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
    accepted = last_result == {"success": True} or (
        last_result is None and engine.backend_class.unload_result_optional
    )
    if accepted:
        operations.unload_adapter("scenario/weights:2")
    else:
        with pytest.raises(RuntimeError, match="engine kept adapter"):
            operations.unload_adapter("scenario/weights:2")
    assert unloaded == ["scenario/weights:2", "scenario/weights:2"]


@pytest.mark.parametrize(
    ("files", "adapter_name", "call"),
    [
        (WeightFiles(Path("/ckpt/hf"), "full"), None, ("load_weights_from_disk", ("/ckpt/hf", "inc:4"))),
        (
            WeightFiles(Path("/ckpt/adapter"), "adapter"),
            "math@inc:4",
            ("load_adapter_from_disk", ("math@inc:4", "/ckpt/adapter", "inc:4")),
        ),
    ],
)
def test_receiver_loads_each_weight_file_layout_through_its_control_call(
    engine: Engine, files: WeightFiles, adapter_name: str | None, call: tuple
) -> None:
    backend = engine.backend(object())
    calls = []
    backend._call = lambda method, *args, **kwargs: calls.append((method, args))
    backend.load_weight_files(files, adapter_name=adapter_name, runtime_load_id="inc:4")
    assert calls == [call]
    with pytest.raises(ValueError, match="adapter name is given exactly for adapter weight files"):
        backend.load_weight_files(files, adapter_name=None if adapter_name else "x", runtime_load_id="inc:4")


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
    worker.load_adapter_from_disk("reef-adapter-math.v1", "/ckpt/adapter", "inc:1")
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
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    assert calls == [("update", (), {"model_path": "/ckpt/hf", "runtime_load_id": "inc:3"})] * 4
    group.all_engines = [weights_engine({"success": False})]
    with pytest.raises(RuntimeError, match=f"{engine.name} refused weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:3")
    group.all_engines = []
    with pytest.raises(RuntimeError, match=f"no {engine.name} engines can load weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:3")


def test_worker_pauses_in_the_configured_mode_and_recovers_only_dead_engines(engine: Engine, ray_get: None) -> None:
    events: list[Any] = []

    def control_engine(name: str) -> SimpleNamespace:
        return SimpleNamespace(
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


def test_engine_control_reaches_only_the_live_engines(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, ray_get: None
) -> None:
    calls: list[tuple[str, tuple, dict]] = []
    live = SimpleNamespace(
        pause_generation=Remote(calls, "pause_generation"),
        continue_generation=Remote(calls, "continue_generation"),
        get_runtime_load_id=Remote(calls, "get_runtime_load_id", "weights:1"),
    )
    group = SimpleNamespace(all_engines=[None, live])
    retired = []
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

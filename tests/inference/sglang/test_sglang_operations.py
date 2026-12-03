"""SGLang receiver results and failures crossing the runtime control boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.core.weight_layout import WeightFiles
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import UniProcExecutor
from reef.inference.deployment import InferenceConnection
from reef.inference.sglang.backend import SGLangInferenceBackend
from reef.inference.sglang.config import SGLangSettings
from reef.inference.sglang.service import SGLangInferenceService


class Receiver:
    def __init__(self, versions=("weights:1", "weights:1")):
        self.versions = versions
        self.paused = False
        self.closed = False

    def inference_url(self):
        return "http://inference:8000"

    def get_runtime_load_ids(self):
        return self.versions

    def pause_generation_for_update(self):
        self.paused = True

    def continue_generation_after_update(self):
        self.paused = False

    def shutdown(self):
        self.closed = True


def test_service_adapts_only_connections_with_a_control_executor_without_owning_workers():
    receiver = Receiver()
    executor = UniProcExecutor.from_workers([receiver])
    service = SGLangInferenceService(SGLangSettings("model", 1, 1, 1))
    operations = service.backend(InferenceConnection(executor))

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

    with pytest.raises(ValueError, match="SGLang inference connection has no control executor"):
        service.backend(InferenceConnection(None))


@pytest.mark.parametrize("versions", ["weights:1", [None], [1], [""], {"engine": "weights:1"}])
def test_receiver_rejects_malformed_versions_before_publication(versions):
    operations = SGLangInferenceBackend(UniProcExecutor.from_workers([Receiver(versions)]))
    with pytest.raises(RuntimeError, match="invalid runtime load IDs"):
        operations.runtime_load_ids()


def test_receiver_preserves_mixed_versions_for_coordinator_consistency_check():
    operations = SGLangInferenceBackend(UniProcExecutor.from_workers([Receiver(["weights:1", "weights:2"])]))
    assert operations.runtime_load_ids() == ("weights:1", "weights:2")


def test_receiver_preserves_pause_failure_without_attempting_resume():
    class UncertainReceiver(Receiver):
        def pause_generation_for_update(self):
            self.paused = True
            raise TimeoutError("pause acknowledgement lost")

    receiver = UncertainReceiver()
    operations = SGLangInferenceBackend(UniProcExecutor.from_workers([receiver]))
    with pytest.raises(TimeoutError, match="acknowledgement lost"):
        operations.pause()
    assert receiver.paused


@pytest.mark.parametrize("replaced", [0, 2])
def test_receiver_recovery_returns_the_refilled_engine_count(replaced):
    receiver = Receiver()
    receiver.recover_updatable_engines = lambda: replaced
    assert SGLangInferenceBackend(UniProcExecutor.from_workers([receiver])).recover() == replaced


@pytest.mark.parametrize("replaced", [-1, True, None, [object()]])
def test_receiver_recovery_rejects_a_malformed_engine_count(replaced):
    receiver = Receiver()
    receiver.recover_updatable_engines = lambda: replaced
    with pytest.raises(RuntimeError, match="invalid replaced-engine count"):
        SGLangInferenceBackend(UniProcExecutor.from_workers([receiver])).recover()


def test_worker_recovery_counts_the_dead_engines_it_refilled():
    from reef.inference.sglang import worker as worker_module

    restarts = []

    def restart_dead_engines():
        restarts.append(len(group.all_engines))
        group.all_engines = [engine or object() for engine in group.all_engines]

    group = SimpleNamespace(all_engines=[object(), None, None], recover=restart_dead_engines)
    worker = worker_module.SGLangWorker.__new__(worker_module.SGLangWorker)
    worker.cluster = SimpleNamespace(group=group)
    engines = worker_module._SGLangEngineGroup(worker)

    assert engines.recover() == 2
    assert engines.recover() == 0, "no dead engine: nothing to restart"
    assert restarts == [3]


@pytest.mark.parametrize("fail_second", [False, True])
def test_initial_version_stamping_keeps_receiver_paused_on_partial_failure(monkeypatch, fail_second):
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
    operations = SGLangInferenceBackend(UniProcExecutor.from_workers([receiver]))
    operations.pause()
    if fail_second:
        with pytest.raises(TimeoutError, match="acknowledgement lost"):
            operations.initialize_version("reef:initial")
        assert operations.runtime_load_ids() == ("reef:initial", "native:0")
    else:
        operations.initialize_version("reef:initial")
        assert operations.runtime_load_ids() == ("reef:initial", "reef:initial")
    assert receiver.paused


@pytest.mark.parametrize("last_result", [{"success": False}, {"success": True}, None])
def test_adapter_eviction_requires_every_engine_acknowledgement(monkeypatch, last_result):
    unloaded = []

    class Engine:
        def __init__(self, result):
            self.result = result

        def unload_lora_adapter(self, *, lora_name):
            unloaded.append(lora_name)
            return self.result

    engines = [Engine({"success": True}), Engine(last_result)]
    receiver = SimpleNamespace(updatable_engines=lambda: engines)

    class EngineGroup:
        def collective_rpc(self, method, *, kwargs, timeout):
            assert method == "unload_lora_adapter"
            return [engine.unload_lora_adapter(**kwargs) for engine in engines]

    monkeypatch.setattr(RayExecutor, "from_workers", lambda workers: EngineGroup())
    operations = SGLangInferenceBackend(UniProcExecutor.from_workers([receiver]))
    if last_result == {"success": False}:
        with pytest.raises(RuntimeError, match="engine kept adapter"):
            operations.unload_adapter("scenario/weights:2")
    else:
        operations.unload_adapter("scenario/weights:2")
    assert unloaded == ["scenario/weights:2", "scenario/weights:2"]


def test_worker_loads_an_adapter_directory_into_every_engine_then_stamps_the_version(monkeypatch):
    from reef.inference.sglang import worker as worker_module

    calls = []

    class Remote:
        def __init__(self, name, result=None):
            self.name, self.result = name, result

        def remote(self, *args, **kwargs):
            calls.append((self.name, args, kwargs))
            return self.result

    def engine(result=None):
        return SimpleNamespace(
            load_lora_adapter_from_disk=Remote("load", result), set_runtime_load_id=Remote("version")
        )

    monkeypatch.setattr(worker_module.ray, "get", lambda refs: list(refs))
    worker = worker_module.SGLangWorker.__new__(worker_module.SGLangWorker)
    worker.cluster = SimpleNamespace(group=SimpleNamespace(all_engines=[engine(), engine()]))
    worker.load_adapter_from_disk("reef-adapter-math.v1", "/ckpt/adapter", "inc:1")
    assert [name for name, _, _ in calls] == ["load", "load", "version", "version"]
    assert calls[0][2] == {"lora_name": "reef-adapter-math.v1", "lora_path": "/ckpt/adapter"}
    assert calls[2][1] == ("inc:1",)
    calls.clear()
    worker.load_adapter_from_disk("reef-adapter-math.v1", "/ckpt/adapter")
    assert [name for name, _, _ in calls] == ["load", "load"]
    worker.cluster = SimpleNamespace(
        group=SimpleNamespace(all_engines=[engine({"success": False, "message": "rank"})])
    )
    with pytest.raises(RuntimeError, match="refused adapter"):
        worker.load_adapter_from_disk("x", "/p", "inc:2")
    worker.cluster = SimpleNamespace(group=SimpleNamespace(all_engines=[None]))
    with pytest.raises(RuntimeError, match="no SGLang engines"):
        worker.load_adapter_from_disk("x", "/p", "inc:2")


def test_worker_reloads_full_weights_into_every_engine(monkeypatch):
    from reef.inference.sglang import worker as worker_module

    calls = []

    class Remote:
        def __init__(self, result):
            self.result = result

        def remote(self, *args, **kwargs):
            calls.append(kwargs)
            return self.result

    def engine(result=None):
        return SimpleNamespace(update_weights_from_disk=Remote(result or {"success": True}))

    monkeypatch.setattr(worker_module.ray, "get", lambda refs: list(refs))
    worker = worker_module.SGLangWorker.__new__(worker_module.SGLangWorker)
    worker.config = SimpleNamespace(weight_push=False)
    worker.cluster = SimpleNamespace(group=SimpleNamespace(all_engines=[engine(), engine()]))
    backend = SGLangInferenceBackend(UniProcExecutor.from_workers([worker]))
    # A repeated load of the same files reaches every engine again.
    files = WeightFiles(Path("/ckpt/hf"), "full")
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    backend.load_weight_files(files, adapter_name=None, runtime_load_id="inc:3")
    assert calls == [{"model_path": "/ckpt/hf", "runtime_load_id": "inc:3"}] * 4
    worker.cluster = SimpleNamespace(group=SimpleNamespace(all_engines=[engine({"success": False})]))
    with pytest.raises(RuntimeError, match="refused weights"):
        worker.load_weights_from_disk("/ckpt/hf", "inc:3")


def test_engine_control_reaches_live_engines_and_a_retracting_pause_flushes_their_cache(monkeypatch):
    from reef.inference.recovery import InferenceControl
    from reef.inference.sglang import worker as worker_module
    from reef.inference.sglang.launch import SGLangEngineGroup

    calls = []

    class Remote:
        def __init__(self, engine_name, method, result=None):
            self.engine_name, self.method, self.result = engine_name, method, result

        def remote(self, *args, **kwargs):
            calls.append((self.engine_name, self.method))
            return self.result

    def engine(name):
        methods = ("pause_generation", "flush_cache", "continue_generation")
        handle = SimpleNamespace(**{method: Remote(name, method) for method in methods})
        handle.get_runtime_load_id = Remote(name, "get_runtime_load_id", "weights:1")
        return handle

    config = SGLangSettings("model", 2, 1, 2, pause_mode="retract")
    group = SGLangEngineGroup(config, None, ("router", 3000))
    live = engine("live")
    group.all_engines = [None, live]
    monkeypatch.setattr(worker_module.ray, "get", lambda refs, **_: list(refs))
    monkeypatch.setattr(worker_module, "retire_engines", lambda engines: None)
    worker = worker_module.SGLangWorker.__new__(worker_module.SGLangWorker)
    worker.config = config
    worker.cluster = SimpleNamespace(group=group)
    worker._control = InferenceControl(worker_module._SGLangEngineGroup(worker))

    assert worker.get_runtime_load_ids() == ["weights:1"]
    worker.pause_generation_for_update()
    worker.continue_generation_after_update()
    assert worker.updatable_engines() == [live]
    assert worker.terminate_updatable_engines() == 1
    assert group.all_engines == [None, None]
    assert calls == [
        ("live", "get_runtime_load_id"),
        ("live", "pause_generation"),
        ("live", "flush_cache"),
        ("live", "continue_generation"),
    ]


def test_same_weight_files_holds_only_for_links_of_the_same_files(tmp_path):
    from reef.inference.sglang.worker import same_weight_files

    export, served, copied = tmp_path / "export", tmp_path / "served", tmp_path / "copied"
    for directory in (export, served, copied):
        directory.mkdir()
    for name in ("model-1.safetensors", "model-2.safetensors"):
        (export / name).write_bytes(b"weights")
        (served / name).hardlink_to(export / name)
        (copied / name).write_bytes(b"weights")
    (served / "config.json").write_text("{}")
    assert same_weight_files(served, export)
    # A copy has the same bytes but other inodes.
    assert not same_weight_files(copied, export)
    (served / "model-3.safetensors").write_bytes(b"more")
    assert not same_weight_files(served, export)
    assert not same_weight_files(tmp_path / "empty", tmp_path / "empty")


def test_a_matching_weight_offer_is_one_in_the_offer_namespace_whose_export_holds_the_files(tmp_path, monkeypatch):
    from reef.core.weight_push import WEIGHT_OFFER_NAMESPACE
    from reef.inference.sglang import worker as worker_module

    export, other = tmp_path / "export", tmp_path / "other"
    for directory in (export, other):
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(b"weights")

    class Offer:
        def __init__(self, export):
            self.export_directory = SimpleNamespace(remote=lambda: export)

    offers = {"ended": None, "other": Offer(str(other)), "idle": Offer(""), "job": Offer(str(export))}

    def get_actor(name, namespace):
        assert namespace == WEIGHT_OFFER_NAMESPACE
        if offers[name] is None:
            raise ValueError(f"no actor {name}")
        return offers[name]

    named = [{"name": "engine", "namespace": "reef-remote-inference"}] + [
        {"name": name, "namespace": WEIGHT_OFFER_NAMESPACE} for name in offers
    ]
    monkeypatch.setattr(worker_module.ray.util, "list_named_actors", lambda all_namespaces: named)
    monkeypatch.setattr(worker_module.ray, "get_actor", get_actor)
    monkeypatch.setattr(worker_module.ray, "get", lambda ref, timeout: ref)
    assert worker_module.matching_weight_offer(export) is offers["job"]
    assert worker_module.matching_weight_offer(tmp_path) is None


def test_a_worker_with_weight_push_takes_the_offered_weights_and_reads_the_files_when_the_push_fails(monkeypatch):
    from ray.exceptions import RayTaskError

    from reef.inference.sglang import worker as worker_module

    loads, pushes = [], []

    class Offer:
        def __init__(self, error):
            self.push = SimpleNamespace(remote=lambda *args: pushes.append(args) or error)

    def engine():
        load = SimpleNamespace(remote=lambda **kwargs: loads.append(kwargs) or {"success": True})
        return SimpleNamespace(update_weights_from_disk=load)

    def get(value, timeout=None):
        if isinstance(value, Exception):
            raise value
        return value

    offer = Offer(None)
    monkeypatch.setattr(worker_module.ray, "get", get)
    monkeypatch.setattr(worker_module, "matching_weight_offer", lambda directory: offer)
    worker = worker_module.SGLangWorker.__new__(worker_module.SGLangWorker)
    worker.config = SimpleNamespace(weight_push=True, gpus_per_engine=2, request_timeout=60)
    engines = [engine(), engine()]
    worker.cluster = SimpleNamespace(group=SimpleNamespace(all_engines=engines))
    worker.load_weights_from_disk("/ckpt/hf", "inc:3")
    # The offer pushed the weights to both engines, which read no file.
    assert pushes == [(engines, [2, 2], "inc:3")] and loads == []
    offer = Offer(RayTaskError("push", "traceback", RuntimeError("NCCL timeout")))
    worker.load_weights_from_disk("/ckpt/hf", "inc:4")
    assert loads == [{"model_path": "/ckpt/hf", "runtime_load_id": "inc:4"}] * 2
    # Without an offer of the same files the engines read them.
    offer = None
    worker.load_weights_from_disk("/ckpt/hf", "inc:5")
    assert len(pushes) == 2 and len(loads) == 4

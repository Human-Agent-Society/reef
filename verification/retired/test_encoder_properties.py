"""Replay the encoder contracts before 85a14def0 removed disaggregated SGLang workers.

The pinned Reef functions run in process. The multiprocessing, Ray and SGLang calls are local fakes.
"""

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from verification.retired.snapshot import functions

START = "5ce71782b6114eb59657146f0dcca5deb1a4297c"
CONTROL = "bdb81e864a573f8b0db5af438797cb6214d68558"
ROOT = "reef/inference/sglang/"


# Fixes: 5ce71782b
@given(st.sampled_from([True, False, None]), st.integers(1, 65535), st.booleans(), st.booleans())
@example(True, 30500, True, True)
@example(False, 30000, False, True)
def test_spawned_server_matches_the_worker_and_clears_training_allocators(encoder, port, cuda, generic):
    options = {"port": port}
    if encoder is not None:
        options["encoder_only"] = encoder
    env = {"OTHER": "kept"}
    if cuda:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if generic:
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    spawned, servers = [], []

    def process(*, target, args):
        return SimpleNamespace(start=lambda: spawned.append((target, args)))

    modules = {
        "sglang.srt.server_args": SimpleNamespace(ServerArgs=dict),
        "sglang.srt.disaggregation.encode_server": SimpleNamespace(
            launch_server=lambda args: servers.append(("encoder", args))
        ),
        "sglang.srt.entrypoints.http_server": SimpleNamespace(
            launch_server=lambda args: servers.append(("http", args))
        ),
    }
    code = functions(
        START,
        ROOT + "process.py",
        ("_run_engine", "launch_engine"),
        os=SimpleNamespace(environ=env),
        multiprocessing=SimpleNamespace(get_context={"spawn": SimpleNamespace(Process=process)}.__getitem__),
    )
    with pytest.MonkeyPatch.context() as patch:
        for name, module in modules.items():
            patch.setitem(sys.modules, name, module)
        child = code.launch_engine(dict(options))
        assert child and not servers
        ((target, args),) = spawned
        assert target is code._run_engine and args == (options,)
        target(*args)
    assert env == {"OTHER": "kept"}
    assert servers == [("encoder" if encoder else "http", options)]


@pytest.fixture(scope="module")
def topology():
    bindings = {"dataclass": dataclass, "field": field}
    config = functions(
        CONTROL, ROOT + "config.py", ("SGLangConfig", "SGLangModelConfig", "SGLangGroupConfig"), **bindings
    )
    launch = functions(
        CONTROL, ROOT + "launch.py", ("SGLangEngineGroup", "SGLangModel"), EngineGroup=object, **bindings
    )
    control = functions(CONTROL, "reef/runtime/recovery.py", ("InferenceControl",))
    return config, launch, control


# Fixes: bdb81e864
@given(
    st.lists(st.tuples(st.booleans(), st.integers(1, 3), st.sampled_from([1, 2, 4])), min_size=1, max_size=6),
    st.booleans(),
)
@example([(True, 1, 1), (False, 1, 1)], True)
@example([(False, 2, 2), (True, 3, 1), (False, 1, 4)], False)
def test_control_retirement_and_weight_transfer_address_the_same_generation_engines(topology, layout, retract):
    config, launch, control = topology
    retired, calls = [], []
    worker_types = functions(
        CONTROL,
        ROOT + "worker.py",
        ("SGLangWorker", "_SGLangEngineGroup", "_SGLangWeightUpdateConnection", "_SGLangInferenceMonitor"),
        ray=SimpleNamespace(get=list),
        retire_engines=retired.extend,
        InferenceEngineGroup=object,
        InferenceControl=control.InferenceControl,
        InferenceMonitor=object,
        WeightUpdateConnection=object,
    )
    specs = tuple(
        config.SGLangGroupConfig("encoder" if enc else "regular", count * width, width) for enc, count, width in layout
    )
    settings = config.SGLangConfig(
        "m",
        sum(group.num_gpus for group in specs),
        1,
        4,
        models=(config.SGLangModelConfig("m", specs),),
        pause_mode="retract" if retract else "in_place",
    )

    def actor(gpu):
        def method(name):
            def remote(*args, **kwargs):
                calls.append((name, gpu))
                return gpu

            return SimpleNamespace(remote=remote)

        names = ("get_runtime_load_id", "pause_generation", "flush_cache", "continue_generation", "check_weights")
        return SimpleNamespace(**{name: method(name) for name in names})

    groups, offsets, counts, generating = [], [], [], []
    base = 0
    for spec, (encoder, count, width) in zip(specs, layout, strict=True):
        group = launch.SGLangEngineGroup(settings, spec, None, base, ("router", 3000))
        starts = list(range(base, base + count * width, width))
        group.all_engines = [actor(offset) for offset in starts]
        group.num_new_engines = count
        groups.append(group)
        if not encoder:
            offsets.extend(starts)
            counts.extend([width] * count)
            generating.extend(group.all_engines)
        base += width * count
    worker = worker_types.SGLangWorker.__new__(worker_types.SGLangWorker)
    worker.config = settings
    worker.servers = {"m": launch.SGLangModel(groups)}
    worker._health_monitors = []
    worker.rollout_engine_lock = object()
    worker._control = worker._create_control()
    assert worker.get_runtime_load_ids() == offsets
    worker.pause_generation_for_update()
    worker.continue_generation_after_update()
    worker.check_weights("snapshot")
    actions = ["get_runtime_load_id", "pause_generation"]
    if retract:
        actions.append("flush_cache")
    actions.extend(["continue_generation", "check_weights"])
    assert calls == [(action, gpu) for action in actions for gpu in offsets]
    targets, lock, new, sizes, positions, parallel = worker.get_updatable_engines_and_lock()
    assert lock is worker.rollout_engine_lock and targets == generating
    assert (new, sizes, positions) == (len(offsets), counts, offsets)
    assert [entry["tp_size"] for entry in parallel] == counts
    worker.clear_updatable_num_new_engines()
    assert worker.terminate_updatable_engines() == len(generating)
    assert retired == generating
    for group, (encoder, count, _) in zip(groups, layout, strict=True):
        assert group.num_new_engines == (count if encoder else 0)
        assert all((engine is not None) == encoder for engine in group.all_engines)

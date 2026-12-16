"""The serving engines' input that Reef builds from the inference settings and the training component's snapshot
format."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.weight_layout import ArtifactFormat
from reef.inference.engines.cpu_model_cache import CPU_MODEL_CACHE_HOOK_ENV
from reef.inference.engines.sglang import config as sglang_config
from reef.inference.engines.sglang.launch import engine_environment
from reef.inference.engines.sglang.plugin import REEF_SGLANG_PLUGIN_ENV
from reef.inference.engines.sglang.service import SGLangInferenceService
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.engine import ReefVLLMEngine
from reef.inference.engines.vllm.launch import engine_environment as vllm_engine_environment
from reef.inference.remote.runtime import serving_engine_config

FULL = ArtifactFormat("full")
ADAPTER = ArtifactFormat("adapter", 8, ("q_proj", "v_proj"))
SWITCH = "REEF_CPU_MODEL_CACHE"


def engine_input(
    engine: str = "sglang",
    *,
    artifact_format: ArtifactFormat = FULL,
    options: dict | None = None,
    prefix_sharing: bool = False,
    adapter_capacity: int = 1,
    num_gpus: int = 1,
    tensor_parallel_size: int = 1,
    environ: dict | None = None,
) -> dict:
    return serving_engine_config(
        engine,
        model_path="Qwen/Qwen3-8B",
        num_gpus=num_gpus,
        tensor_parallel_size=tensor_parallel_size,
        options=options or {},
        artifact_format=artifact_format,
        adapter_capacity=adapter_capacity,
        prefix_sharing=prefix_sharing,
        executor="auto",
        executor_options={},
        environ=environ or {},
    )


def test_sglang_input_loads_the_model_with_the_flags_reef_serving_relies_on(monkeypatch):
    monkeypatch.setenv("SGLANG_PLUGINS", "telemetry")
    monkeypatch.setenv("REEF_CPU_MODEL_CACHE", "0")
    values = engine_input(options={"mem-fraction-static": 0.7}, num_gpus=4, tensor_parallel_size=2)
    config = SGLangInferenceService.from_config(values).config
    assert (config.model_path, config.num_gpus, config.gpus_per_engine, config.gpus_per_node) == (
        "Qwen/Qwen3-8B",
        4,
        2,
        4,
    )
    assert config.options["mem_fraction_static"] == 0.7
    for flag in ("trust_remote_code", "skip_server_warmup", "enable_metrics", "incremental_streaming_output"):
        assert config.options[flag] is True
    assert "enable_lora" not in config.options
    # An in-place pause keeps in-flight KV across a load, so no prefix is shared.
    assert config.pause_mode == "in_place" and config.options["disable_radix_cache"] is True
    environment = engine_environment(config)
    assert environment["REEF_CPU_MODEL_CACHE"] == "0"
    assert environment[REEF_SGLANG_PLUGIN_ENV] == "1"
    assert environment["SGLANG_PLUGINS"] == "telemetry,reef"
    assert os.environ["SGLANG_PLUGINS"] == "telemetry"


def test_sglang_input_enables_reefs_plugin_without_other_plugins(monkeypatch):
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    assert engine_environment(SGLangInferenceService.from_config(engine_input()).config)["SGLANG_PLUGINS"] == "reef"
    assert "SGLANG_PLUGINS" not in os.environ


def test_sglang_shares_prefixes_only_when_each_load_retracts_the_requests_in_flight():
    sharing = SGLangInferenceService.from_config(engine_input(prefix_sharing=True)).config
    assert sharing.pause_mode == "retract" and sharing.options["disable_radix_cache"] is False
    opted_out = SGLangInferenceService.from_config(
        engine_input(prefix_sharing=True, options={"disable-radix-cache": True})
    ).config
    assert opted_out.options["disable_radix_cache"] is True, "a deployment may always opt out of sharing"
    with pytest.raises(ValueError, match="disable_radix_cache=true"):
        SGLangInferenceService.from_config(engine_input(options={"disable-radix-cache": False}))


def test_adapter_artifacts_size_the_engines_adapter_table_from_the_artifact_format_and_capacity():
    config = SGLangInferenceService.from_config(engine_input(artifact_format=ADAPTER, adapter_capacity=4)).config
    assert {
        name: config.options[name]
        for name in (
            "enable_lora",
            "max_lora_rank",
            "max_loaded_loras",
            "max_loras_per_batch",
            "lora_target_modules",
            "tokenizer_worker_num",
        )
    } == {
        "enable_lora": True,
        "max_lora_rank": 8,
        "max_loaded_loras": 4,
        "max_loras_per_batch": 4,
        "lora_target_modules": ["q_proj", "v_proj"],
        "tokenizer_worker_num": 1,
    }


@pytest.mark.parametrize("adapter_scoped", [True, False])
def test_retracting_adapter_engines_share_prefixes_only_when_sglang_keys_them_by_adapter(monkeypatch, adapter_scoped):
    """One engine holds several scenarios' adapters; the engine must keep their prefix-cache entries apart."""
    monkeypatch.setattr(sglang_config, "adapter_scoped_prefix_cache_supported", lambda: adapter_scoped)
    config = SGLangInferenceService.from_config(engine_input(artifact_format=ADAPTER, prefix_sharing=True)).config
    assert config.options["disable_radix_cache"] is not adapter_scoped
    values = engine_input(artifact_format=ADAPTER, prefix_sharing=True, options={"disable-radix-cache": False})
    if adapter_scoped:
        SGLangInferenceService.from_config(values)
    else:
        with pytest.raises(ValueError, match="does not key prefix-cache entries by adapter"):
            SGLangInferenceService.from_config(values)


def test_only_sglang_variables_and_the_cpu_model_cache_switch_reach_the_engines_on_the_component_host():
    environ = {
        "SGLANG_ENABLE_X": "1",
        "REEF_CPU_MODEL_CACHE": "0",
        "REEF_UNRELATED": "1",
        "SLIME_HOST_IP": "10.0.0.5",
        "HTTP_PROXY": "http://proxy",
    }
    assert engine_input(environ=environ)["env_vars"] == {"SGLANG_ENABLE_X": "1", "REEF_CPU_MODEL_CACHE": "0"}
    assert engine_input("vllm", environ=environ)["env_vars"] == {"REEF_CPU_MODEL_CACHE": "0"}
    assert engine_input("vllm", environ={"SGLANG_ENABLE_X": "1"})["env_vars"] == {}


def set_cache_switch(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@pytest.mark.parametrize(
    ("component", "control", "expected"),
    [
        (None, None, None),
        ("1", None, "1"),
        (None, "off", "0"),
        ("0", "1", "0"),
        ("yes", "0", "0"),
        ("", "1", "0"),
        ("1", "maybe", "0"),
        (" On ", "TRUE", "1"),
    ],
)
def test_either_host_can_disable_the_cpu_model_cache(monkeypatch, engine, component, control, expected):
    """The control plane's switch reaches the component's engines; an opt-out of either host wins."""
    set_cache_switch(monkeypatch, component)
    values = engine_input(engine, environ={} if control is None else {SWITCH: control})
    if engine == "sglang":
        switch = engine_environment(SGLangInferenceService.from_config(values).config).get(SWITCH)
    else:
        config = VLLMSettings(**values)
        # The engine actor runs with its runtime environment over the component's environment.
        set_cache_switch(monkeypatch, vllm_engine_environment(config).get(SWITCH, os.environ.get(SWITCH)))
        server = ReefVLLMEngine(config, rank=0, gpu_ids=(0,)).server_environment()
        assert server[CPU_MODEL_CACHE_HOOK_ENV] == "1" and "VLLM_PLUGINS" not in server
        # The server process gets the actor's environment, under the server's variables.
        switch = server.get(SWITCH, os.environ.get(SWITCH))
    assert switch == expected


def test_router_options_configure_the_router_and_router_port_binds_it():
    values = engine_input(options={"router-policy": "cache_aware", "router-port": 30000, "context-length": 4096})
    config = SGLangInferenceService.from_config(values).config
    assert config.router_options == {"policy": "cache_aware"}
    assert config.router_port == 30000
    assert config.options["context_length"] == 4096
    assert not [name for name in config.options if name.startswith("router")]
    assert engine_input()["router_port"] is None
    # A deployment file quotes the port, as it quotes the other options.
    assert engine_input(options={"router-port": "23000"})["router_port"] == 23000


def test_another_engine_name_gets_the_sglang_input():
    values = engine_input("my.engines:create", artifact_format=ADAPTER)
    assert values["options"]["enable_lora"] is True
    assert values["env_vars"] == {} and values["router_options"] == {}


def test_vllm_input_keeps_vllm_option_names_and_the_pause_mode():
    values = engine_input("vllm", options={"max-model-len": 4096, "gpu-memory-utilization": 0.5})
    assert values["options"] == {"max_model_len": 4096, "gpu_memory_utilization": 0.5, "trust_remote_code": True}
    config = VLLMSettings(**values)
    assert config.pause_mode == "in_place"
    assert VLLMSettings(**engine_input("vllm", prefix_sharing=True)).pause_mode == "retract"
    assert engine_input("vllm", options={"trust-remote-code": False})["options"]["trust_remote_code"] is False


def test_vllm_refuses_adapter_artifacts():
    # The serving assembly refuses more than one vLLM engine (tests/deploy/test_training_startup.py).
    with pytest.raises(ValueError, match="vllm serves full weights only"):
        engine_input("vllm", artifact_format=ADAPTER)


def test_the_engine_input_imports_no_engine_implementation_or_training_framework():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
sys.modules.update(dict.fromkeys(('sglang', 'torch', 'megatron', 'slime', 'reef.train.slime_backend')))
from reef.inference.remote.runtime import serving_engine_config
from reef.train.component import ArtifactFormat
values = serving_engine_config('sglang', model_path='model', num_gpus=1, tensor_parallel_size=1, options={},
    artifact_format=ArtifactFormat('adapter', 8, ('all',)), adapter_capacity=1, prefix_sharing=False,
    executor='auto', executor_options={}, environ={})
json.dumps(values)
assert 'ray' not in sys.modules
assert {name for name in sys.modules if name.startswith('reef.inference.engines.sglang.')} <= {'reef.inference.engines.sglang.chat'}
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

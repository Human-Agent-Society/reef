"""The serving engines' input that Reef builds from the inference settings and the training component's snapshot format."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.weight_layout import ArtifactFormat
from reef.inference.engines.sglang import config as sglang_config
from reef.inference.engines.sglang.plugin import REEF_SGLANG_PLUGIN_ENV
from reef.inference.engines.sglang.service import SGLangInferenceService
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.remote.runtime import serving_engine_config

FULL = ArtifactFormat("full")
ADAPTER = ArtifactFormat("adapter", 8, ("q_proj", "v_proj"))


def engine_input(
    engine: str = "sglang",
    *,
    artifact_format: ArtifactFormat = FULL,
    options: dict | None = None,
    prefix_sharing: bool = False,
    adapter_capacity: int = 1,
    num_gpus: int = 1,
    tensor_parallel_size: int = 1,
    inference_timeout_s: float = 300,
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
        inference_timeout_s=inference_timeout_s,
        environ=environ or {},
    )


def test_sglang_input_loads_the_model_with_the_flags_reef_serving_relies_on(monkeypatch):
    monkeypatch.setenv("SGLANG_PLUGINS", "telemetry")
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
    environment = config.engine_environment()
    assert environment[REEF_SGLANG_PLUGIN_ENV] == "1"
    assert environment["SGLANG_PLUGINS"] == "telemetry,reef"
    assert os.environ["SGLANG_PLUGINS"] == "telemetry"


def test_sglang_input_enables_reefs_plugin_without_other_plugins(monkeypatch):
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    assert SGLangInferenceService.from_config(engine_input()).config.engine_environment()["SGLANG_PLUGINS"] == "reef"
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


@pytest.mark.property
@given(
    st.sampled_from([1, 2, 4, 8, 16, 32, 64]),
    st.integers(1, 32),
    st.lists(st.sampled_from(["q_proj", "k_proj", "v_proj", "o_proj"]), min_size=1, unique=True),
)
@example(8, 4, ["q_proj", "v_proj"])
def test_adapter_artifacts_size_the_engines_adapter_table_from_the_artifact_format_and_capacity(
    rank, capacity, targets
):
    artifact = ArtifactFormat("adapter", rank, tuple(targets))
    config = SGLangInferenceService.from_config(
        engine_input(artifact_format=artifact, adapter_capacity=capacity)
    ).config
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
        "max_lora_rank": rank,
        "max_loaded_loras": capacity,
        "max_loras_per_batch": capacity,
        "lora_target_modules": targets,
        "tokenizer_worker_num": 1,
    }
    with pytest.raises(ValueError, match="vllm serves full weights only"):
        engine_input("vllm", artifact_format=artifact)
    assert engine_input("my.engines:create", artifact_format=artifact) == engine_input(artifact_format=artifact)


@pytest.mark.property
@given(st.integers(1, 16), st.integers(0, 16), st.booleans())
@example(1, 2, True)
def test_sglang_batch_limit_does_not_resize_the_adapter_table(limit, extra, quoted):
    options = {"max-loras-per-batch": str(limit) if quoted else limit, "enable-lora-overlap-loading": "false"}
    values = engine_input(artifact_format=ADAPTER, adapter_capacity=limit + extra, options=options)
    config = SGLangInferenceService.from_config(values).config
    assert config.options["max_loaded_loras"] == limit + extra
    assert config.options["max_loras_per_batch"] == limit


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "1.5", 4])
def test_lora_batch_limit_must_fit_the_adapter_table(limit):
    with pytest.raises(ValueError, match="max-loras-per-batch"):
        engine_input(artifact_format=ADAPTER, adapter_capacity=3, options={"max-loras-per-batch": limit})


@pytest.mark.parametrize("overlap", [True, "true"])
def test_sglang_overlap_loading_caps_the_table_at_twice_the_batch_limit(overlap):
    options = {"max-loras-per-batch": 1, "enable-lora-overlap-loading": overlap}
    with pytest.raises(ValueError, match="enable-lora-overlap-loading"):
        engine_input(artifact_format=ADAPTER, adapter_capacity=3, options=options)
    values = engine_input(artifact_format=ADAPTER, adapter_capacity=2, options=options)
    assert values["options"]["max_loaded_loras"] == 2


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_full_weights_reject_the_lora_batch_limit(engine):
    with pytest.raises(ValueError, match="max-loras-per-batch"):
        engine_input(engine, options={"max-loras-per-batch": 1})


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


def test_router_options_configure_the_router_and_router_port_binds_it():
    values = engine_input(options={"router-policy": "cache_aware", "router-port": 30000, "context-length": 4096})
    config = SGLangInferenceService.from_config(values).config
    assert config.router_options["policy"] == "cache_aware"
    assert config.router_port == 30000
    assert config.options["context_length"] == 4096
    assert not [name for name in config.options if name.startswith("router")]
    assert engine_input()["router_port"] is None
    # A deployment file quotes the port, as it quotes the other options.
    assert engine_input(options={"router-port": "23000"})["router_port"] == 23000


@pytest.mark.property
@given(st.integers(1, 400_000), st.integers(1, 86400))
@example(57360, 900)
@example(57361, 900)
def test_router_budget_covers_reef_unless_the_deployment_overrides_it(quarters, override):
    timeout = quarters / 4
    default = engine_input(inference_timeout_s=timeout)["router_options"]["request_timeout_secs"]
    assert default == max(14400, (quarters + 3) // 4 + 60)
    explicit = engine_input(inference_timeout_s=timeout, options={"router-request-timeout-secs": override})
    assert explicit["router_options"]["request_timeout_secs"] == override


def test_vllm_input_keeps_vllm_option_names_and_the_pause_mode():
    values = engine_input("vllm", options={"max-model-len": 4096, "gpu-memory-utilization": 0.5})
    assert values["options"] == {"max_model_len": 4096, "gpu_memory_utilization": 0.5, "trust_remote_code": True}
    config = VLLMSettings(**values)
    assert config.pause_mode == "in_place"
    assert VLLMSettings(**engine_input("vllm", prefix_sharing=True)).pause_mode == "retract"
    assert engine_input("vllm", options={"trust-remote-code": False})["options"]["trust_remote_code"] is False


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
    executor='auto', executor_options={}, inference_timeout_s=300, environ={})
json.dumps(values)
assert 'ray' not in sys.modules
assert {name for name in sys.modules if name.startswith('reef.inference.engines.sglang.')} <= {'reef.inference.engines.sglang.chat'}
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

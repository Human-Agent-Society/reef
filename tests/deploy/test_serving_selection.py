"""How a weight-training deployment serves its snapshots: the serving mode and the serving runtime's config."""

from __future__ import annotations

import pytest

from reef.config.settings import ServiceSettings
from reef.core.errors import DeployConfigError
from reef.core.weight_layout import ArtifactFormat
from reef.deploy.server.serving import (
    ENGINES,
    NONE,
    TRAINER,
    prepare_engine_serving,
    serving_mode,
    serving_runtime_config,
)
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.train.slime_backend.launch import SlimeDeployment
from reef.train.tinker_backend.launch import TinkerDeployment

ADAPTER = ArtifactFormat("adapter", 16, ("all",))


def tinker(**changes) -> ServiceSettings:
    return ServiceSettings(training_backend="tinker", training_backend_options={"state-dir": "state"}, **changes)


def slime(**changes) -> ServiceSettings:
    return ServiceSettings(training_backend="slime", **changes)


def test_without_settings_each_backend_serves_in_its_default_mode():
    assert serving_mode(tinker(), TinkerDeployment()) == TRAINER
    assert serving_mode(slime(), SlimeDeployment()) == ENGINES
    assert serving_mode(slime(inference_backend="none"), SlimeDeployment()) == NONE


@pytest.mark.parametrize(
    "setting",
    [
        {"inference_backend": "sglang"},
        {"inference_num_gpus": 2},
        {"tensor_parallel_size": 2},
        {"inference_options": {"context-length": 4096}},
        {"inference_remote": {"url": "https://gpu-host.example"}},
        {"inference_handler_factory": "reef.inference.engines.sglang.chat:SGLangInferenceHandler"},
        {"inference_handler_config": {"tool_call_parser": "qwen25"}},
        {"inference_prefix_sharing": True},
        {"inference_max_loaded_adapters": 2},
        {"inference_max_loaded_adapters": 4},
    ],
)
def test_any_engine_setting_selects_reefs_engines(setting):
    assert serving_mode(tinker(**setting), TinkerDeployment()) == ENGINES


@pytest.mark.parametrize("mode", [None, TRAINER])
def test_one_loaded_adapter_leaves_the_serving_as_it_is(mode):
    settings = tinker(inference_serving=mode, inference_max_loaded_adapters=1)
    assert serving_mode(settings, TinkerDeployment()) == TRAINER


@pytest.mark.parametrize(("setting", "capacity"), [(None, 2), (1, 1), (2, 2)])
def test_the_engines_keep_two_adapters_loaded_unless_the_deployment_sets_another_number(setting, capacity):
    settings = slime(inference_backend="sglang", inference_max_loaded_adapters=setting)
    assert serving_runtime_config(settings, SlimeDeployment(), ADAPTER)["adapter_capacity"] == capacity


@pytest.mark.parametrize(
    ("settings", "backend", "message"),
    [
        (tinker(inference_serving=TRAINER, inference_num_gpus=2), TinkerDeployment(), "remove inference.num-gpus"),
        (
            tinker(inference_serving=TRAINER, inference_max_loaded_adapters=2),
            TinkerDeployment(),
            "remove inference.max-loaded-adapters",
        ),
        (
            tinker(inference_serving=NONE, inference_max_loaded_adapters=3),
            TinkerDeployment(),
            "remove inference.max-loaded-adapters",
        ),
        (slime(inference_serving=TRAINER), SlimeDeployment(), "serves its own snapshots"),
        (slime(inference_serving="sampler"), SlimeDeployment(), "engines, trainer, none or module:Factory"),
        (slime(inference_backend="none", inference_serving=ENGINES), SlimeDeployment(), "serves nothing"),
        (tinker(inference_serving_config={"replicas": 2}), TinkerDeployment(), "module:Factory serving runtime only"),
        (slime(inference_serving_config={"replicas": 2}), SlimeDeployment(), "module:Factory serving runtime only"),
    ],
)
def test_a_mode_that_the_settings_contradict_is_refused(settings, backend, message):
    with pytest.raises(DeployConfigError, match=message):
        serving_mode(settings, backend)


def test_engine_serving_runs_the_settings_engines_for_the_components_artifact_format():
    settings = slime(
        inference_backend="sglang",
        inference_num_gpus=4,
        tensor_parallel_size=2,
        inference_options={"context-length": 4096},
        inference_remote={"url": "https://gpu-host.example"},
        inference_max_loaded_adapters=3,
        inference_prefix_sharing=True,
        inference_handler_factory="reef.inference.engines.sglang.chat:SGLangInferenceHandler",
        inference_handler_config={"tool_call_parser": "qwen25"},
        inference_timeout_s=60.0,
        execution_config={"execution": {"rollout": {"backend": "ray", "options": {"queue": "gpu"}}}},
    )
    assert serving_runtime_config(settings, SlimeDeployment(), ADAPTER) == {
        "type": "remote_serving",
        "remote": {"url": "https://gpu-host.example"},
        "artifact_format": ADAPTER.to_dict(),
        "engine": "sglang",
        "num_gpus": 4,
        "tensor_parallel_size": 2,
        "options": {"context-length": 4096},
        "adapter_capacity": 3,
        # The cache setting reaches the runtime. The config has no switch for request protection: the runtime
        # factory always requires it.
        "prefix_sharing": True,
        # The rollout role selects the serving engines' executor.
        "executor": "ray",
        "executor_options": {"queue": "gpu"},
        "inference_timeout_s": 60.0,
        "inference_handler_config": {"tool_call_parser": "qwen25"},
        "inference_handler_factory": SGLangInferenceHandler,
        "weights": None,
    }


def test_engine_serving_refuses_an_engine_that_cannot_keep_a_request_on_its_weights():
    config: dict = {"reef": {}}
    # The component keeps a request on its weights only for its built-in engines.
    with pytest.raises(DeployConfigError, match=r"my\.engines:create cannot serve published snapshots"):
        prepare_engine_serving(config, slime(inference_backend="my.engines:create"))
    assert config == {"reef": {}}


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_engine_serving_accepts_prefix_sharing_for_both_built_in_engines(engine):
    config: dict = {"reef": {}}
    prepare_engine_serving(config, slime(inference_backend=engine, inference_prefix_sharing=True))
    assert config["reef"]["inference_backend"] == engine
    with pytest.raises(ValueError, match=r"inference\.prefix-sharing must be true or false"):
        slime(inference_backend=engine, inference_prefix_sharing="yes")


def test_a_profile_shapes_each_engine_group_and_num_gpus_counts_the_host_s_serving_gpus():
    options = {"mem-fraction-static": "0.85"}
    profile = {"num-gpus": 2, "tensor-parallel-size": 2, "options": options}
    config: dict = {"reef": {}}
    prepare_engine_serving(config, slime(inference_num_gpus=8, inference_profiles={"qwen-7b": profile}))
    resolved = {"num_gpus": 2, "tensor_parallel_size": 2, "options": options}
    assert config["reef"] == {
        "inference_backend": "sglang",
        "inference_num_gpus": 8,
        "inference_profiles": {"qwen-7b": resolved},
        "tensor_parallel_size": None,
        "inference_options": {},
    }
    # The resolved settings resolve to the same values again, and each engine group gets the profile's shape.
    settings = slime(**config["reef"])
    prepare_engine_serving(again := {"reef": {}}, settings)
    assert again == config
    serving = serving_runtime_config(settings, SlimeDeployment(), ArtifactFormat("full"))
    assert (serving["num_gpus"], serving["tensor_parallel_size"], serving["options"]) == (2, 2, options)
    # Without num-gpus the host has room for one group of the profile.
    prepare_engine_serving(single := {"reef": {}}, slime(inference_profiles={"qwen-7b": profile}))
    assert single["reef"]["inference_num_gpus"] == 2
    # Without a profile, the top-level keys describe the one group, and the host has room for it alone.
    prepare_engine_serving(top := {"reef": {}}, slime(inference_num_gpus=4, tensor_parallel_size=2))
    assert top["reef"]["inference_num_gpus"] == 4
    assert top["reef"]["inference_profiles"] == {"default": {"num_gpus": 4, "tensor_parallel_size": 2, "options": {}}}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"inference_profiles": {"a": {}, "b": {}}}, "inference.profiles names one profile"),
        ({"inference_profiles": {"a": {}}, "tensor_parallel_size": 2}, "set tensor-parallel-size and options in"),
        ({"inference_profiles": {"a": {}}, "inference_options": {"x": 1}}, "set tensor-parallel-size and options in"),
        ({"inference_profiles": {"a": {"gpus": 2}}}, r"inference\.profiles\.a has unknown fields: gpus"),
        (
            {"inference_profiles": {"a": {"num-gpus": 3, "tensor-parallel-size": 2}}},
            r"profiles\.a\.num-gpus must be div",
        ),
        ({"inference_profiles": {"a": {"num-gpus": 0}}}, r"inference\.profiles\.a\.num-gpus must be positive"),
        ({"inference_profiles": {"a": {"options": {"port": 1}}}}, r"inference\.profiles\.a\.options"),
        ({"inference_profiles": {"a": {"num-gpus": 4}}, "inference_num_gpus": 2}, "hold at least one engine group"),
        ({"inference_num_gpus": 0}, r"^inference\.num-gpus must be positive"),
        ({"inference_backend": "vllm", "inference_num_gpus": 2}, "vllm serves one engine in each group"),
    ],
)
def test_engine_serving_refuses_a_profile_that_no_engine_group_can_run(changes, message):
    with pytest.raises(DeployConfigError, match=message):
        prepare_engine_serving({"reef": {}}, slime(**changes))


def test_engines_load_tinker_snapshots_from_their_sampler_paths():
    resolved = tinker(inference_backend="sglang", inference_num_gpus=1, tensor_parallel_size=1)
    config = serving_runtime_config(resolved, TinkerDeployment(), None)
    # A Tinker artifact holds only its manifest: the engines load the adapter that TinkerSamplerWeights downloads.
    assert config["artifact_format"] == ArtifactFormat("adapter", 32, ("all",)).to_dict()
    assert config["weights"] == {
        "module": "reef.integration.tinker.weights:TinkerSamplerWeights",
        "config": {
            "cache_dir": "state/sampler-weights",
            "api_key_env": "TINKER_API_KEY",
            "base_url": None,
            "project_id": None,
            "timeout_s": 300.0,
        },
    }


def test_engines_cannot_serve_snapshots_without_weight_files_or_an_unresolved_engine():
    resolved = slime(inference_backend="sglang", inference_num_gpus=1, tensor_parallel_size=1)
    with pytest.raises(DeployConfigError, match="names no way to fetch them"):
        serving_runtime_config(resolved, SlimeDeployment(), None)
    with pytest.raises(DeployConfigError, match=r"resolved inference\.backend"):
        serving_runtime_config(tinker(inference_num_gpus=1, tensor_parallel_size=1), TinkerDeployment(), ADAPTER)


def test_trainer_and_none_serving_build_the_backends_own_and_the_null_runtime():
    assert serving_runtime_config(tinker(inference_timeout_s=30.0), TinkerDeployment(), None) == {
        "type": "tinker",
        "api_key_env": "TINKER_API_KEY",
        "project_id": None,
        "base_url": None,
        "timeout_s": 300.0,
    }
    assert serving_runtime_config(
        slime(inference_backend="none", inference_timeout_s=30.0), SlimeDeployment(), ArtifactFormat("full")
    ) == {"type": "none", "inference_timeout_s": 30.0}


@pytest.mark.parametrize("artifact_format", [ADAPTER, None])
def test_a_module_factory_gets_its_serving_config_and_the_artifact_format(artifact_format):
    settings = tinker(inference_serving="my.serving:Factory", inference_serving_config={"replicas": 2})
    assert serving_mode(settings, TinkerDeployment()) == "my.serving:Factory"
    assert serving_runtime_config(settings, TinkerDeployment(), artifact_format) == {
        "replicas": 2,
        "type": "my.serving:Factory",
        "artifact_format": None if artifact_format is None else artifact_format.to_dict(),
    }


def test_prefix_sharing_defaults_true_for_engines_and_accepts_explicit_false():
    default_config = serving_runtime_config(
        slime(inference_backend="sglang", inference_num_gpus=1, tensor_parallel_size=1),
        SlimeDeployment(),
        ArtifactFormat("full"),
    )
    assert default_config["prefix_sharing"] is True
    disabled = slime(inference_prefix_sharing=False)
    disabled_config = serving_runtime_config(
        slime(
            inference_backend="sglang", inference_num_gpus=1, tensor_parallel_size=1, inference_prefix_sharing=False
        ),
        SlimeDeployment(),
        ArtifactFormat("full"),
    )
    assert disabled_config["prefix_sharing"] is False
    with pytest.raises(DeployConfigError, match=r"remove inference\.prefix-sharing"):
        serving_mode(tinker(inference_serving=NONE, inference_prefix_sharing=False), TinkerDeployment())
    assert serving_mode(disabled, SlimeDeployment()) == ENGINES

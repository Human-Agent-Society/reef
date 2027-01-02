"""Slime's deployment and runtime factory: the flags Slime receives and the training component the Reef server builds."""

from __future__ import annotations

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.config.parsing import service_config_from_mapping
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.core.weight_layout import ArtifactFormat
from reef.deploy.server.serving import serving_runtime_config
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend.arguments import slime_arguments
from reef.train.slime_backend.launch import TEACHER_URL_ENV, SlimeDeployment, component_factory
from reef.train.slime_backend.reef_adapters.train_groups import DEFAULT_TRAIN_TIMEOUT_S
from tests.support.runtime_stubs import StubTrainingComponent
from tests.support.slime_launch import MODEL, deployment_config, settings_of


def test_native_training_options_become_slime_flags_unread():
    settings = {
        # Slime's own engine and placement options reach Slime as they are; Reef reads none of them.
        "training_backend_options": {
            "seq-length": 4096,
            "use-critic": True,
            "colocate": True,
            "sglang-mem-fraction-static": 0.5,
        },
        # The inference section configures the serving engines, never Slime.
        "inference_num_gpus": 4,
        "tensor_parallel_size": 2,
        "inference_options": {"context-length": 8192},
    }
    assert slime_arguments(settings) == [
        "--seq-length=4096",
        "--use-critic",
        "--colocate",
        "--sglang-mem-fraction-static=0.5",
        "--reef-optional-host-cache",
    ]
    # A deployment that sets the cache decides, also when it turns it off, which leaves no argument of its own.
    for enabled, flags in ((False, []), (True, ["--sglang-enable-hierarchical-cache"])):
        options = {"sglang-enable-hierarchical-cache": enabled}
        assert slime_arguments({"training_backend_options": options}) == flags


def test_relative_paths_in_the_slime_options_resolve_against_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    settings = {
        "checkpoints": "work/checkpoints",
        "training_backend_options": {
            "save-hf": "${reef.checkpoints}/hf/{rollout_id}",
            "load": "~/megatron",
            "ref-load": "/models/ref",
            "eval-config": "data/eval.yml",
            "sglang-config": "data/engines.yml",
            "eval-prompt-data": ["aime", "data/aime.jsonl", "gsm8k", "/data/gsm8k.jsonl"],
            # A dotted reference and a value of another option stay as written.
            "custom-rm-path": "recipes.demo.reward:score",
            "seq-length": 4096,
        },
    }
    assert slime_arguments(settings) == [
        f"--save-hf={tmp_path}/work/checkpoints/hf/{{rollout_id}}",
        f"--load={tmp_path}/home/megatron",
        "--ref-load=/models/ref",
        f"--eval-config={tmp_path}/data/eval.yml",
        f"--sglang-config={tmp_path}/data/engines.yml",
        "--eval-prompt-data",
        "aime",
        f"{tmp_path}/data/aime.jsonl",
        "gsm8k",
        "/data/gsm8k.jsonl",
        "--custom-rm-path=recipes.demo.reward:score",
        "--seq-length=4096",
        "--reef-optional-host-cache",
    ]


def test_slime_trains_and_the_inference_section_serves_its_checkpoints_on_an_inference_component(tmp_path):
    config = deployment_config(tmp_path)
    assert [service["name"] for service in config["processes"]] == ["inference", "reef"]
    settings = settings_of(config)
    assert SlimeDeployment().http_environment(settings) == {}
    runtime = SlimeDeployment().component_config(settings)
    assert (runtime["type"], runtime["ray_address"]) == (
        "reef.train.slime_backend.launch:component_factory",
        "ray://head:10001",
    )
    # The config names no loss family and no algorithm: each job's parameters name the job's algorithm and its
    # options.
    assert "loss_family" not in runtime
    assert "objectives" not in runtime
    assert "algorithm_options" not in runtime
    assert "loss-type" not in runtime["settings"]["training_backend_options"]
    # Slime gets no model (each job's driver gets its scenario's model) and no serving settings.
    assert "hf-checkpoint" not in runtime["settings"]["training_backend_options"]
    assert runtime["settings"]["model_path"] is None
    assert set(runtime["settings"]) == {
        "model_path",
        "training_backend_options",
        "teacher_model_path",
        "teacher_timeout",
    }
    assert not {"serving", "inference_timeout_s"} & runtime.keys()
    serving = serving_runtime_config(service_config_from_mapping(config), SlimeDeployment(), ArtifactFormat("full"))
    assert serving["remote"] == config["reef"]["inference_remote"]
    assert (serving["type"], serving["engine"], serving["num_gpus"]) == ("remote_serving", "sglang", 2)

    none = deployment_config(tmp_path, inference={"backend": "none", "num-gpus": None})
    assert [service["name"] for service in none["processes"]] == ["reef"]
    assert serving_runtime_config(service_config_from_mapping(none), SlimeDeployment(), None)["type"] == "none"


@pytest.mark.parametrize(
    ("inference", "training", "message"),
    [
        # Reef's serving shares no GPUs with training: colocation is Slime's own, for its rollout engines.
        ({}, {"colocate": True}, "unknown config fields: training.colocate"),
        ({"backend": "vllm", "num-gpus": 2, "tensor-parallel-size": 1}, {}, "vllm serves one engine"),
        # Each scenario names its model.
        ({}, {"options": {"hf-checkpoint": "/models/other"}}, "hf-checkpoint names a model"),
        # Each job's parameters carry the training hyperparameters (SLIME_JOB_OPTIONS).
        (
            {},
            {"options": {"lr": 1e-6, "global_batch_size": 4}},
            r"hyperparameters global-batch-size, lr: .*parameters\.options",
        ),
        ({}, {"options": {"use-rollout-routing-replay": True}}, "routed experts"),
    ],
)
def test_the_deployment_refuses_what_slime_cannot_train_or_serve(tmp_path, inference, training, message):
    with pytest.raises(DeployConfigError, match=message):
        deployment_config(tmp_path, inference=inference, training=training)


@pytest.fixture
def created_components(monkeypatch):
    """Replace the Slime component; record the settings the factory gives it and the components it built."""
    calls: dict = {"settings": [], "components": []}

    def create(settings):
        calls["settings"].append(settings)
        calls["components"].append(StubTrainingComponent(name="slime"))
        return calls["components"][-1]

    monkeypatch.setattr(slime_component, "SlimeTrainingComponent", create)
    return calls


def test_the_factory_builds_only_the_training_component(tmp_path, created_components):
    runtime = SlimeDeployment().component_config(settings_of(deployment_config(tmp_path)))
    component = component_factory({**runtime, "train_timeout_s": 600}, MODEL, {})
    assert component is created_components["components"][0]
    (settings,) = created_components["settings"]
    assert (settings.ray_address, settings.train_timeout_s) == ("ray://head:10001", 600)
    assert settings.teacher_options == {}
    # The deployment's execution sections select the training workers' executor.
    assert settings.execution == runtime["execution"]
    assert "--seq-length=4096" in settings.arguments
    # Without a configured timeout the component keeps its default worker timeout.
    component_factory(runtime, MODEL, {})
    assert created_components["settings"][1].train_timeout_s == DEFAULT_TRAIN_TIMEOUT_S


def test_the_factory_hands_the_drivers_the_teacher_engines_options_by_name(tmp_path, created_components) -> None:
    runtime = SlimeDeployment().component_config(settings_of(deployment_config(tmp_path)))
    runtime["settings"] = {**runtime["settings"], "teacher_model_path": "/models/teacher", "teacher_timeout": 60.0}
    component_factory(runtime, MODEL, {TEACHER_URL_ENV: "http://teacher:30000"})
    (built,) = created_components["settings"]
    # A job's driver gives each option the prefix of the job's loss family.
    assert built.teacher_options == {
        "teacher-url": "http://teacher:30000",
        "teacher-model-path": "/models/teacher",
        "teacher-timeout": 60.0,
    }


@pytest.mark.parametrize("value", [0, -1])
def test_the_factory_refuses_a_train_timeout_that_is_not_positive(tmp_path, created_components, value):
    runtime = SlimeDeployment().component_config(settings_of(deployment_config(tmp_path)))
    with pytest.raises(ValueError, match="train_timeout_s must be positive"):
        component_factory({**runtime, "train_timeout_s": value}, MODEL, {})
    assert created_components["settings"] == []


def test_the_factory_needs_a_ray_cluster(tmp_path, created_components, monkeypatch):
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    runtime = SlimeDeployment().component_config(settings_of(deployment_config(tmp_path)))
    with pytest.raises(RuntimeConfigError, match="Ray cluster"):
        component_factory({**runtime, "ray_address": ""}, MODEL, {})
    assert created_components["components"] == []

"""Shipped examples use service defaults and explicit worker placement overrides."""

from dataclasses import asdict
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import deployment_layout, resolved_recipe

from reef.config.parsing import service_config_from_mapping
from reef.deploy.execution import process_executor_selection, validate_processes
from reef.deploy.inference import INFERENCE_COMPONENT_PROCESS
from reef.execution.executor.config import role_executor_settings, select_executor
from reef.train.slime_backend.arguments import slime_arguments
from reef.train.slime_backend.launch import SlimeDeployment

ROOT = Path(__file__).resolve().parents[2]
SERVICE_CONFIGS = (
    "recipes/basic/local-sglang.yaml",
    "recipes/basic/external-provider.yaml",
    "recipes/openclawrl/examples/openclawrl/serve.yaml",
    "recipes/sao/examples/imo_answerbench/serve.yaml",
    "recipes/beta/coral/examples/coral_demo/serve.yaml",
    "recipes/beta/autoenvscaling/examples/tmax_seeds/serve.yaml",
    "recipes/beta/continual_envs/examples/terminalworld/serve.yaml",
    "recipes/tttd/examples/tttd/serve.yaml",
    "recipes/tttd/examples/guidance_ttt/serve.yaml",
    "recipes/beta/reefine/examples/configs/serve.yaml",
    "recipes/beta/reefine/examples/configs/serve-demo.yaml",
)
TRAINING_CONFIGS = (
    "recipes/sao/examples/imo_answerbench/serve.yaml",
    "recipes/beta/coral/examples/coral_demo/serve.yaml",
    "recipes/tttd/examples/tttd/serve.yaml",
    "recipes/tttd/examples/guidance_ttt/serve.yaml",
)


def slime_flags(config):
    """The ``--name=value`` arguments the Reef server gives Slime for a resolved example."""
    runtime = SlimeDeployment().component_config(asdict(service_config_from_mapping(config)))
    arguments = slime_arguments(runtime["settings"])
    return dict(argument.removeprefix("--").split("=", 1) for argument in arguments if "=" in argument)


@pytest.mark.parametrize("relative", TRAINING_CONFIGS)
def test_training_examples_start_an_inference_component_without_reserving_gpus(relative):
    path = ROOT / relative
    config = deployment_layout(yaml.safe_load(path.read_text()))
    services = validate_processes(config, relative)
    assert [service["name"] for service in services] == [INFERENCE_COMPONENT_PROCESS, "reef"]
    assert "ray_address" not in config["reef"]
    assert not {"cuda_visible_devices", "ray_port", "ray_dashboard_port"} & config["training"].keys()
    for service in services:
        assert "cuda" not in service
        assert "RAY_ADDRESS" not in service.get("env", {})
        assert "CUDA_VISIBLE_DEVICES" not in service.get("env", {})
        assert not service.get("resources")
        assert process_executor_selection(config, service).settings.backend == "uni"
    assert not services[0].get("depends_on")
    assert services[1]["depends_on"] == [INFERENCE_COMPONENT_PROCESS]
    assert not config["reef"].get("colocate")
    # Training and serving use separate GPUs of one node.
    flags = slime_flags(config)
    training_gpus = int(flags.get("actor-num-nodes", "1")) * int(flags["actor-num-gpus-per-node"])
    serving_gpus = config["reef"]["inference_num_gpus"]
    assert training_gpus + serving_gpus == int(flags["num-gpus-per-node"])
    if "coral" not in relative:
        launcher = path.with_name("run.sh").read_text().replace('"', "")
        devices = ",".join(str(device) for device in range(training_gpus + serving_gpus))
        assert f"export CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-{devices}}}" in launcher
    if "tttd" in relative:
        assert flags["actor-num-gpus-per-node"] == str(config["training"]["num_gpus"])
    elif "sao" in relative:
        assert (training_gpus, serving_gpus) == (1, 1)


def test_recipe_yamls_no_longer_launch_ray_head_services():
    for pattern in ("*.yaml", "*.yml"):
        for path in (ROOT / "recipes").rglob(pattern):
            if "work" not in path.parts:
                assert "ray start" not in path.read_text(), path


@pytest.mark.parametrize("relative", SERVICE_CONFIGS)
def test_examples_select_service_executors_from_resources_and_slime_workers_on_ray(relative):
    config = deployment_layout(yaml.safe_load((ROOT / relative).read_text()))
    assert "services" not in config.get("execution", {})
    assert "execution" not in config or config["execution"]
    assert role_executor_settings(config, "services").backend == "auto"
    services = validate_processes(config, relative)
    for service in services:
        expected = "ray" if service.get("resources") else "uni"
        assert process_executor_selection(config, service).settings.backend == expected
    if config["reef"].get("training_backend") == "slime":
        assert config["execution"]["training"] == "ray"
        assert select_executor(role_executor_settings(config, "training"), role="training").settings.backend == "ray"


def test_gepa_allows_backend_selection_without_default_resource_boilerplate():
    config = yaml.safe_load((ROOT / "recipes/gepa/examples/aime/serve.yaml").read_text())
    execution = config["execution"]["evolution"]
    assert set(execution) == {"backend", "workers"}
    assert execution["backend"] == "${REEF_GEPA_EXECUTOR}"


def test_openclawrl_isolates_external_models_from_reef_training():
    root = ROOT / "recipes/openclawrl/examples/openclawrl"
    config = deployment_layout(yaml.safe_load((root / "serve.yaml").read_text()))
    compose = yaml.safe_load((root / "docker-compose.yaml").read_text())["services"]
    component, http = validate_processes(config, "serve.yaml")
    assert [component["name"], http["name"]] == [INFERENCE_COMPONENT_PROCESS, "reef"]
    assert not component.get("resources") and not component.get("depends_on")
    assert http["depends_on"] == [INFERENCE_COMPONENT_PROCESS]
    assert compose["reef"]["environment"]["RAY_ADDRESS"] == "${RAY_ADDRESS:-}"
    pools = {
        name: set(service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"])
        for name, service in compose.items()
    }
    assert pools == {"prm": {"1"}, "user-model": {"2"}, "reef": {"3", "4", "5", "6", "7"}}
    for name in ("prm", "user-model"):
        command = compose[name]["command"]
        assert command[:3] == ["python", "-m", "sglang.launch_server"]
        assert int(command[command.index("--tp") + 1]) == len(pools[name])
        assert "RAY_ADDRESS" not in compose[name].get("environment", {})
    prm = compose["prm"]["command"]
    # The judging stage of the recipe file that each stream's scenario mounts.
    judging = resolved_recipe(root / "recipe.yaml")["pipeline"]["samples"]["config"]
    assert judging["prm-url"] == f"http://127.0.0.1:{prm[prm.index('--port') + 1]}"
    assert judging["prm-tokenizer-path"] == prm[prm.index("--model-path") + 1]
    assert compose["reef"]["depends_on"] == {"prm": {"condition": "service_healthy"}}
    flags = slime_flags(config)
    training_gpus = int(flags.get("actor-num-nodes", "1")) * int(flags["actor-num-gpus-per-node"])
    # Slime's trajectory jobs start no engine; the inference section sizes the serving engines.
    assert "rollout-num-gpus" not in flags
    rollout_gpus = int(config["reef"]["inference_num_gpus"])
    assert (training_gpus, rollout_gpus, int(flags["num-gpus-per-node"])) == (4, 1, 5)
    assert training_gpus + rollout_gpus == len(pools["reef"])


@pytest.mark.parametrize("relative", (*TRAINING_CONFIGS, "recipes/openclawrl/examples/openclawrl/serve.yaml"))
def test_examples_keep_inference_flags_in_the_inference_namespace(relative):
    raw = yaml.safe_load((ROOT / relative).read_text())
    assert not any(key.startswith(("sglang-", "rollout-num-gpus")) for key in raw["training"]["options"])
    config = deployment_layout(raw)
    assert config["reef"]["inference_num_gpus"] > 0
    # The examples serve one engine group, which the top-level keys describe as the profile "default".
    assert config["reef"]["inference_profiles"]["default"]["tensor_parallel_size"] == 1

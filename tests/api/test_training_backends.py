"""Backend selection controls both deployment topology and HTTP runtime assembly."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import connect_training_objects
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT
from tests.support.trainers import recipe_trainer
from tests.support.training_deployment import LocalDeployment

from reef.api.assembly import server as assembly
from reef.api.assembly.server import _training_recipe
from reef.config.loading import DeployConfigError
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.core import plugins
from reef.core.errors import RuntimeConfigError
from reef.deploy import training
from reef.deploy.inference import command_line_config
from reef.deploy.orchestrator import resolve_deployment_config
from reef.train.objectives import RecipeObjectives

BACKEND = "tests.support.training_deployment:LocalDeployment"
RECIPE = "recipes.sao.recipe:SAORecipe"


def deployment():
    return {
        "recipe": {"implementation": RECIPE},
        "inference": {"model-path": "/models/test"},
        "training": {"backend": BACKEND, "options": {"lora-rank": 8, "checkpoint-layers": True}},
    }


def test_cli_and_yaml_select_the_same_in_process_topology_and_runtime(tmp_path):
    overrides = {
        "recipe.implementation": RECIPE,
        "inference.model-path": "/models/test",
        "training.backend": BACKEND,
        "training.options.lora-rank": "16",
        "training.options.checkpoint-layers": "false",
        "pipeline.samples.config.realign_threshold": "2",
    }
    file_config, _ = resolve_deployment_config(deployment(), overrides, tmp_path / "serve.yaml")
    cli_config, _ = resolve_deployment_config(command_line_config({}), overrides, tmp_path / "cli")
    for config in (file_config, cli_config):
        assert [process["name"] for process in config["processes"]] == ["reef"]
        assert "execution" not in config
        assert not {"ray_address", "ray_namespace", "inference_handler_factory"} & config["reef"].keys()
        settings = service_config_from_mapping(config)
        runtime, inference = connect_training_objects(settings, model_path=settings.model_path, default_parameters={})
        assert runtime.received_model_path == "/models/test"
        assert runtime.config["lora_rank"] == 16
        assert runtime.config["checkpoint_layers"] is False
        assert runtime.config["label"] == "001"
        assert "realign_threshold" not in runtime.config
        inference.shutdown()
        runtime.close()
        assert runtime.closed


@pytest.mark.parametrize("options", [{"lora-rank": 0}, {"unknown": 1}, {"type": "ray_training"}, {"connect": "x"}])
def test_invalid_options_fail_before_constructing_runtime(tmp_path, options):
    raw = deployment()
    marker = tmp_path / "started"
    raw["training"]["options"] = {"marker": str(marker), **options}
    with pytest.raises((DeployConfigError, RuntimeConfigError)):
        resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    assert not marker.exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"training.ray-address": "auto"},
        {"execution.training.backend": "ray"},
        # The backend serves its own snapshots; Reef's engines are not that serving.
        {"inference.serving": "trainer", "inference.backend": "sglang"},
        {"inference.serving": "trainer", "inference.tensor-parallel-size": "2"},
        {"recipe.runtime.type": "ray_training"},
    ],
)
def test_in_process_backend_rejects_other_topologies(tmp_path, overrides):
    with pytest.raises(DeployConfigError):
        resolve_deployment_config(deployment(), overrides, tmp_path / "serve.yaml")


def test_installed_backend_name_and_dotted_reference_resolve_the_same_definition(monkeypatch):
    point = EntryPoint(name="test-mlx", value=BACKEND, group="reef.training_backends")
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: (point,))
    assert isinstance(training.training_deployment_for("test-mlx"), LocalDeployment)
    assert isinstance(training.training_deployment_for(BACKEND), LocalDeployment)


@pytest.mark.parametrize("points", [(), (1, 2)])
def test_missing_or_ambiguous_backend_does_not_fall_back_to_slime(monkeypatch, points):
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: points)
    with pytest.raises(DeployConfigError, match=r"unknown|ambiguous"):
        training.training_deployment_for("unavailable")


def test_a_component_factory_that_builds_no_training_component_is_refused(monkeypatch):
    from tests.support.training_deployment import component_factory

    from reef.inference.http import InferenceProxyRuntime

    runtime = InferenceProxyRuntime(base_url="http://unused")
    monkeypatch.setattr(type(component_factory), "__call__", lambda *args: runtime)
    with pytest.raises(TypeError, match="must build a TrainingComponent"):
        connect_training_objects(
            ServiceSettings(recipe=RECIPE, training_backend=BACKEND), model_path="demo", default_parameters={}
        )


def test_recipe_build_submits_jobs_to_the_backend_component_and_preserves_cleanup(tmp_path):
    from recipes.sao.recipe import SAORecipe

    config, _ = resolve_deployment_config(
        {**deployment(), "pipeline": {"sample2job": {"config": {"job_samples": 2}}}}, None, tmp_path / "serve.yaml"
    )
    recipe, live = _training_recipe(SAORecipe, service_config_from_mapping(config), {}, runs_training=True)
    records = memory_records("scenario")
    try:
        trainer = recipe_trainer(recipe, live, "scenario", records, root=STUB_ROOT)
        assert trainer.job_loop.component is live.training_component
        assert type(live.training_component).__name__ == "LocalRuntime"
        # The deployment's pipeline section sets the job size.
        assert trainer.job_samples == 2
    finally:
        live.runtime.shutdown()
        live.training_component.close()
        records.close()


def test_a_failed_recipe_build_closes_the_component_and_shuts_down_its_runtime(tmp_path, monkeypatch):
    from tests.support.runtime_stubs import StubInferenceRuntime

    from recipes.sao.recipe import SAORecipe

    raw = deployment()
    marker = tmp_path / "runtime"
    raw["training"]["options"]["marker"] = str(marker)
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    shutdowns = []
    monkeypatch.setattr(StubInferenceRuntime, "shutdown", lambda runtime: shutdowns.append(runtime))

    def refuse(*args, **kwargs):
        raise ValueError("bad recipe config")

    monkeypatch.setattr("reef.api.assembly.server.load_recipe", refuse)
    with pytest.raises(ValueError, match="bad recipe config"):
        _training_recipe(SAORecipe, service_config_from_mapping(config), {}, runs_training=True)
    assert Path(f"{marker}.closed").exists()
    assert len(shutdowns) == 1


def test_in_process_serving_boots_on_cpu_without_loading_slime_or_ray(tmp_path):
    marker = tmp_path / "runtime"
    # Supply the cookbook and test support; keep Reef resolved from the installed wheel.
    (tmp_path / "recipes").symlink_to(Path(__file__).resolve().parents[2] / "recipes", target_is_directory=True)
    (tmp_path / "tests").symlink_to(Path(__file__).resolve().parents[1], target_is_directory=True)
    distribution = tmp_path / "reef_test_backend-0.0.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Name: reef-test-backend\nVersion: 0.0.0\n")
    (distribution / "entry_points.txt").write_text(f"[reef.training_backends]\ntest-mlx = {BACKEND}\n")
    raw = deployment()
    raw["training"]["backend"] = "test-mlx"
    raw["training"]["options"]["marker"] = str(marker)
    model = tmp_path / "model"
    model.mkdir()
    raw["inference"]["model-path"] = str(model)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    raw["reef"] = {"port": port, "ready-timeout": 10}
    config_path = tmp_path / "serve.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    # The recipe names its Slime algorithm class: the service imports at most the modules of the algorithm's base
    # class and of Slime's objectives, which load no torch, and nothing else of the Slime backend.
    script = """
import sys
SLIME_OBJECTIVE_MODULES = {
    'reef.train.slime_backend.' + name
    for name in (
        'objectives', 'objectives.base', 'objectives.loss_families', 'policy_rows', 'schedule', 'signals'
    )
}
class NoGPU:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','slime','ray','sglang','megatron','mlx'} or (
            fullname.startswith('reef.train.slime_backend.') and fullname not in SLIME_OBJECTIVE_MODULES
        ):
            raise RuntimeError('unexpected execution dependency: ' + fullname)
sys.meta_path.insert(0, NoGPU())
from reef.cli import main
main(sys.argv[1:])
"""
    # The launched HTTP interpreter uses the same dependency guard.
    (tmp_path / "sitecustomize.py").write_text(script[: script.index("from reef.cli import main")])
    env = {key: value for key, value in os.environ.items() if not key.startswith("REEF_")}
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), env.get("PYTHONPATH", "")))
    log_path = tmp_path / "serve.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", script, "serve", "-c", str(config_path)],
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=log,
        )
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 20
            while True:
                assert process.poll() is None, log_path.read_text()
                try:
                    with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=1) as response:
                        assert response.status == 200
                    break
                except OSError:
                    assert time.monotonic() < deadline, log_path.read_text()
                    time.sleep(0.05)
            assert json.loads(marker.read_text())["model_path"] == str(model)
        finally:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        assert process.returncode == 0, log_path.read_text()
    assert Path(str(marker) + ".closed").exists()


def test_the_inference_service_of_a_slime_deployment_loads_no_training_framework(tmp_path):
    # Slime states its facts from its options, so the inference service builds its engines' runtime from them and
    # never builds the Slime component: the process imports none of the training stack.
    # Supply the cookbook and test support; keep Reef resolved from the installed wheel.
    (tmp_path / "recipes").symlink_to(Path(__file__).resolve().parents[2] / "recipes", target_is_directory=True)
    (tmp_path / "tests").symlink_to(Path(__file__).resolve().parents[1], target_is_directory=True)
    script = """
import asyncio, sys
from dataclasses import replace
from pathlib import Path
BLOCKED = {'torch', 'slime', 'ray', 'sglang', 'megatron', 'transformers', 'mlx'}
class NoTrainingStack:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise RuntimeError('unexpected training dependency: ' + fullname)
sys.meta_path.insert(0, NoTrainingStack())
from reef.api.assembly.services import build_service_app
from reef.deploy.orchestrator import resolve_deployment_config
from reef.config.parsing import service_config_from_mapping
directory = Path(sys.argv[1])
raw = {
    'recipe': {'implementation': 'recipes.sao.recipe:SAORecipe'},
    'inference': {'model-path': '/models/demo', 'num-gpus': 2},
    'training': {
        'backend': 'slime',
        'ray-address': 'ray://head:10001',
        'options': {'global-batch-size': 4, 'lr': 1e-6, 'megatron-lora-rank': 8},
    },
    'pipeline': {'sample2job': {'config': {'job_samples': 2}}},
}
config, _ = resolve_deployment_config(raw, None, directory / 'serve.yaml')
settings = replace(
    service_config_from_mapping(config),
    agent_record_dir=str(directory / 'records'),
    artifact_work_dir=str(directory / 'work'),
    artifact_cache_dir=str(directory / 'cache'),
    artifact_backend={'module': 'tests.support.artifact_backend_plugin:MemoryArtifactBackend', 'config': {'label': 'm'}},
)
app = build_service_app('inference', settings, environ={})
app.freeze()
asyncio.run(app.cleanup())
loaded = sorted(name for name in sys.modules if name.split('.')[0] in BLOCKED)
assert not loaded, loaded
assert 'reef.train.slime_backend.component' not in sys.modules
assert 'reef.train.slime_backend.facts' in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "stores")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


class ComponentConfigReadError(Exception):
    """Raised by ``RecordingDeployment`` with the objectives that it was given."""


class RecordingDeployment:
    """A training deployment that stops at its component config and reports the objectives it got."""

    def component_config(self, settings, *, default_parameters, objectives):
        raise ComponentConfigReadError(objectives)


def test_training_objectives_replace_the_recipe_s_objectives(monkeypatch):
    monkeypatch.setattr(assembly, "training_deployment_for", lambda name: RecordingDeployment())
    configured = {"objectives": {"mine": "my_pkg.algorithm:MyAlgorithm"}, "loss_families": {}}
    settings = ServiceSettings(recipe="recipe", model_path="model", training_objectives={"slime": configured})
    declared = {"slime": RecipeObjectives({"other": "my_pkg.algorithm:OtherAlgorithm"})}
    with pytest.raises(ComponentConfigReadError) as read:
        assembly.connect_weight_objects(
            settings, model_path="model", default_parameters={}, objectives=declared, runs_training=False
        )
    assert read.value.args[0] == {"slime": RecipeObjectives({"mine": "my_pkg.algorithm:MyAlgorithm"})}
    # Without training.objectives, the recipe's own reach the component.
    with pytest.raises(ComponentConfigReadError) as read:
        assembly.connect_weight_objects(
            ServiceSettings(recipe="recipe", model_path="model"),
            model_path="model",
            default_parameters={},
            objectives=declared,
            runs_training=False,
        )
    assert read.value.args[0] == declared
    with pytest.raises(ValueError, match=r"training\.objectives\.slime must be an object"):
        assembly.connect_weight_objects(
            ServiceSettings(recipe="recipe", model_path="model", training_objectives={"slime": "mine"}),
            model_path="model",
            default_parameters={},
            objectives=declared,
            runs_training=False,
        )

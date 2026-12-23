from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.activation_rule_plugin import ComponentRule
from tests.support.artifact_versions import inference, report
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.harness_jobs import IdleMethod, evolution_config
from tests.support.policy_recipe import TestPolicyRecipe
from tests.support.polling import written_pid
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.slime_builtin_recipe import SLIME_BUILTIN_RECIPE

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackendContext
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.loading import PROJECT_ROOT
from reef.config.parsing import mounted_recipe_settings, recipe_settings_from_mapping, service_config_from_mapping
from reef.config.recipe_settings import RecipeSettings
from reef.config.settings import ServiceSettings
from reef.config.training import training_recipe_config
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import WeightTrainingRecipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.errors import DeployConfigError
from reef.core.plugins import PluginConfigError
from reef.core.training_jobs import JobStatus
from reef.deploy.server.startup import build_dispatcher
from reef.deploy.server.startup_recipes import recipe_of
from reef.evaluation.activation import NeverActivate
from reef.samples.context import PipelineContext
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.service.job_queue import JobQueueComponent

WEIGHT_TRAINING_RECIPE = "reef.plugins.samples:WeightTrainingRecipe"


def test_configured_handler_rejects_a_function() -> None:
    from reef.deploy.server.serving import inference_handler_factory_for

    with pytest.raises(ValueError, match="must name a class that inherits InferenceHandler"):
        inference_handler_factory_for("reef.inference.http:artifact_identity_headers")
    with pytest.raises(ValueError, match=r"must be 'package\.module:ClassName'"):
        inference_handler_factory_for("reef.inference.engines.sglang.chat.SGLangInferenceHandler")


class _Process:
    """Small Popen stand-in for orchestrator lifecycle tests."""

    def __init__(self, returncode=None, stop_on_poll=None, *, pid=123):
        self.pid = pid
        self.returncode = returncode
        self._stop_on_poll = stop_on_poll

    def poll(self):
        if self._stop_on_poll is not None:
            self._stop_on_poll.set()
        return self.returncode

    def terminate(self):
        self.returncode = -signal.SIGTERM

    def wait(self, timeout=None):
        return self.returncode


def example_owned(relative_path: str):
    """An example-owned stack, skipped where the examples do not ship.

    The package job runs this suite against the installed distribution, so
    PROJECT_ROOT is site-packages and nothing under ``recipes/`` ships with
    the wheel. Absent there is correct, not broken.
    """
    return pytest.param(
        relative_path,
        marks=pytest.mark.skipif(
            not (PROJECT_ROOT / relative_path).exists(),
            reason="example-owned stack: shipped with the repo, not with the package",
        ),
    )


#: The CPU in-process training deployment, whose component records the settings it was built with.
LOCAL_TRAINING_BACKEND = "tests.support.training_deployment:LocalDeployment"


#: The fields of a recipe's settings (``RecipeSettings``), which ``load`` takes beside the deployment's.
RECIPE_FIELDS = frozenset(field.name for field in dataclasses.fields(RecipeSettings))


def service_settings(**overrides) -> ServiceSettings:
    values = {
        "host": "0.0.0.0",
        "port": 8900,
        "tokens": ("token",),
        "ray_address": "ray-head:6379",
        "ray_namespace": "reef",
        "inference_url": "http://ray-head:30000",
        "model_path": "/models/demo",
        "training_backend": LOCAL_TRAINING_BACKEND,
        "training_backend_options": {"batch-size": 4},
        "inference_timeout_s": 30.0,
        "inference_handler_factory": None,
        "inference_handler_config": {},
        "artifact_repository": "/state/artifacts.git",
        "artifact_work_dir": "/state/work",
        "artifact_cache_dir": "/state/cache",
        "agent_record_dir": "/state/agent-record",
    }
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.fixture
def stub_repository(monkeypatch):
    """Build no Git LFS repository: every scenario's backend is a placeholder."""
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )


def build(tmp_path: Path, **overrides) -> Dispatcher:
    """``build_dispatcher`` of ``service_settings(**overrides)``, with its records under ``tmp_path``."""
    return build_dispatcher(service_settings(agent_record_dir=str(tmp_path / "agent-record"), **overrides), environ={})


def load(**overrides):
    """The recipe that the ``RecipeSettings`` fields of ``overrides`` describe (``recipe_of``; ``recipe`` is
    ``SlimeBuiltinRecipe`` by default), with the deployment of ``service_settings`` and the other ``overrides``, as a scenario
    that mounts it loads it."""
    recipe = {
        "recipe": SLIME_BUILTIN_RECIPE,
        **{key: value for key, value in overrides.items() if key in RECIPE_FIELDS},
    }
    deployment = {key: value for key, value in overrides.items() if key not in RECIPE_FIELDS}
    return recipe_of(RecipeSettings(**recipe), service_settings(**deployment), {})


@pytest.mark.unit
def test_recipe_settings_expose_shared_batch_controls() -> None:
    recipe = recipe_settings_from_mapping({"reef": {"recipe": SLIME_BUILTIN_RECIPE, "batch_size": 4}})

    assert recipe.recipe == SLIME_BUILTIN_RECIPE
    assert not hasattr(recipe, "default_recipe")
    # Recipe config fields are not settings fields: they pass through raw so each
    # default lives with its recipe.
    assert not hasattr(recipe, "batch_size")
    assert not hasattr(recipe, "groups_per_step")
    assert recipe.recipe_config["batch_size"] == 4
    assert "groups_per_step" not in recipe.recipe_config
    args = service_config_from_mapping({"reef": {}})
    assert args.inference_handler_factory is None
    assert args.inference_handler_config == {}


@pytest.mark.unit
def test_service_config_preserves_inference_handler_config() -> None:
    args = service_config_from_mapping(
        {
            "reef": {
                "inference_handler_factory": "example:Factory",
                "inference_handler_config": {"tool_call_parser": "qwen25"},
            }
        }
    )

    assert args.inference_handler_config == {"tool_call_parser": "qwen25"}


@pytest.mark.unit
def test_a_recipe_file_preserves_the_activation_section() -> None:
    activation = {"module": "evaluated", "config": {"min_mean_score": 0.8}}

    recipe = recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "activation": activation})

    assert recipe.activation_settings == activation
    with pytest.raises(ValueError, match="activation must be an object"):
        recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "activation": "never"})


@pytest.mark.unit
def test_a_recipe_file_reads_the_pipeline_section() -> None:
    section = {"samples": {"module": "reef.plugins.samples:GeneratedTaskSamples", "config": {"rounds": 1}}}

    recipe = recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "pipeline": section})

    assert recipe.pipeline_settings == section
    with pytest.raises(ValueError, match="pipeline must be an object"):
        recipe_settings_from_mapping({"reef": {"recipe": WEIGHT_TRAINING_RECIPE}, "pipeline": "generated"})


@pytest.mark.unit
def test_service_config_interpolates_settings() -> None:
    args = service_config_from_mapping(
        {
            "reef": {
                "port": 9000,
                "inference_url": "http://127.0.0.1:${provider.port}",
            },
            "provider": {"port": 30000},
        }
    )

    assert not hasattr(args, "recipe")
    assert args.port == 9000
    assert args.inference_url == "http://127.0.0.1:30000"


@pytest.mark.unit
def test_a_recipe_file_names_the_record_only_recipe_by_default() -> None:
    assert mounted_recipe_settings({}).recipe == "recipe"


@pytest.mark.unit
@pytest.mark.parametrize(
    "config_name",
    [
        "recipes/basic/local-sglang.yaml",
        "recipes/basic/external-provider.yaml",
        "recipes/openclawrl/examples/openclawrl/serve.yaml",
    ],
)
def test_cookbook_configs_launch_internal_service_from_reef_settings(
    config_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = PROJECT_ROOT / config_name
    if not config_path.exists():
        pytest.skip("repo-owned stack: shipped with the repo, not with the package")
    from tests.support.config_helpers import load_deployment

    # The stacks bind every address, so they refuse to start without a token.
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    with pytest.raises(DeployConfigError, match=r"reef\.tokens is empty"):
        load_deployment(config_path)

    monkeypatch.setenv("REEF_TOKEN", "test-token")
    config = load_deployment(config_path)
    service = next(item for item in config["processes"] if item["name"] == "reef")
    args = service_config_from_mapping(config)

    assert service["command"] == [sys.executable, "-m", "reef.deploy.service_process"]
    assert "REEF_TOKEN" not in service.get("env", {})
    assert args.tokens == ("test-token",)
    # A deployment file holds no recipe: its scenarios mount theirs.
    assert "recipe" not in config["reef"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "relative_path",
    # example-owned stacks (the openclawrl config lives with its example, like recipes/tttd/examples/tttd/serve.yaml)
    (example_owned("recipes/openclawrl/examples/openclawrl/serve.yaml"),),
)
def test_training_configs_make_checkpoint_budget_mandatory(relative_path, monkeypatch) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    from tests.support.config_helpers import load_deployment

    from reef.execution.executor.arguments import native_arguments

    config = load_deployment(PROJECT_ROOT / relative_path)
    retention = config["training"]["checkpoint_retention"]
    command = " ".join(native_arguments(config["reef"]["training_backend_options"]))

    assert retention["max_storage_fraction"] == 0.8
    assert retention["min_free_space_fraction"] == 0.1
    assert retention["policy"] == "latest"
    assert "--reef-checkpoint-max-storage-fraction=0.8" in command
    assert "--reef-checkpoint-min-free-space-fraction=0.1" in command


@pytest.mark.unit
def test_build_dispatcher_builds_the_training_component(dispatcher_stack, monkeypatch, tmp_path) -> None:
    backend = {}

    def factory(config, *, context):
        backend.update(config=config, context=context)
        return InMemoryRepositoryBackend.factory()

    monkeypatch.setattr(GitLFSArtifactBackend, "from_config", factory)

    dispatcher = dispatcher_stack.enter_context(
        build_dispatcher(
            service_settings(agent_record_dir=str(tmp_path / "agent-record")),
            environ={},
        )
    )

    # A mounted recipe's trainers add their jobs to the jobs queue; the training worker runs them on the component.
    queued = dispatcher.live.training_component
    assert isinstance(queued, JobQueueComponent)
    (component,) = dispatcher.job_components
    assert component.received_model_path == "/models/demo"
    assert (component.config["inference_timeout_s"], component.config["train_timeout_s"]) == (30.0, None)
    assert component.config["batch_size"] == 4
    # The backend serves its own snapshots by default (``inference.serving: trainer``).
    assert isinstance(dispatcher.live.runtime, StubInferenceRuntime)
    assert backend == {
        "config": {"repository": "/state/artifacts.git"},
        "context": RepositoryBackendContext(work_dir=Path("/state/work"), cache_dir=Path("/state/cache")),
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    "recipe", ["recipe", "reef.control.recipe.base:Recipe"], ids=["bare-name", "dotted-reference"]
)
def test_a_recipe_that_trains_nothing_loads_under_the_recipe_name(recipe) -> None:
    assert load(recipe=recipe).name == "recipe"


@pytest.mark.unit
def test_build_dispatcher_passes_recipe_settings_to_a_dotted_reference(stub_repository, tmp_path) -> None:
    settings = {
        "harness_settings": {"adapter": "pi", "state_dir": str(tmp_path / "state")},
        # A harness deployment trains no weights.
        "training_backend": None,
    }
    with build(tmp_path, **settings) as dispatcher:
        recipe = load(
            recipe="reef.plugins.recipe_host:HarnessEvolutionRecipe", recipe_config=evolution_config(), **settings
        )
        assert isinstance(recipe, HarnessEvolutionRecipe) and recipe.adapter == "pi"
        # The dispatcher's live objects hold the jobs queue's view; the training workers hold the component that the
        # service built.
        assert isinstance(dispatcher.live.harness_component, JobQueueComponent)
        (harness,) = dispatcher.job_components
        assert isinstance(harness, HarnessTrainingComponent)
        assert isinstance(harness.job_objects(recipe.job_settings()).method, IdleMethod)
        assert recipe.configured_tasks() == ("t",)


@pytest.mark.unit
def test_a_recipe_applies_common_recipe_controls() -> None:
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings={"jobs": {"config": {"buffer_size": 4}}})
    assert TrainingPipeline.of(recipe.stages(), PipelineContext("s")).facts.buffer_size == 4


@pytest.mark.unit
def test_a_jobs_batch_size_is_an_unknown_stage_key() -> None:
    # The training backend owns the batch size; the stage config has no batch_size key and no fallback.
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings={"jobs": {"config": {"batch_size": 4}}})
    # Stage configs are checked when a scenario builds its pipeline.
    with pytest.raises(PluginConfigError, match="unknown config fields: batch_size"):
        TrainingPipeline.of(recipe.stages(), PipelineContext("s"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe", "activation", "rule_type"),
    [
        (
            SLIME_BUILTIN_RECIPE,
            {"module": "tests.support.activation_rule_plugin:ComponentRule", "config": {"component": "weights"}},
            ComponentRule,
        ),
        # A recipe that trains no weights reads the section too.
        ("reef.control.recipe.base:Recipe", {"module": "never"}, NeverActivate),
    ],
)
def test_the_activation_section_reaches_the_recipe(recipe, activation, rule_type) -> None:
    assert isinstance(load(recipe=recipe, activation_settings=activation).activation_rule(), rule_type)


@pytest.mark.unit
def test_the_pipeline_section_reaches_the_recipe() -> None:
    generator = {"module": "tests.control.recipe.test_generated_tasks:ScriptedGenerator", "config": {"count": 1}}
    pipeline = {
        "samples": {
            "module": "reef.plugins.samples:GeneratedTaskSamples",
            "config": {"generator": generator},
        },
        "jobs": {"module": "reef.plugins.samples:GeneratedTaskJobData"},
    }

    # The recipe trains task jobs, so its jobs carry the training component's rollout settings.
    recipe_config = {"job_parameters": {"rollout": {"rollouts_per_task": 2}}}
    recipe = load(recipe=WEIGHT_TRAINING_RECIPE, pipeline_settings=pipeline, recipe_config=recipe_config)

    stages = recipe.pipeline_stages
    assert stages is not None and stages.jobs.plugin_class.__name__ == "GeneratedTaskJobData"
    assert stages.jobs.config == {}
    assert stages.samples is not None and stages.samples.plugin_class.__name__ == "GeneratedTaskSamples"
    assert stages.samples.config == {"generator": generator}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe", "error", "message"),
    [
        (SLIME_BUILTIN_RECIPE, RecipeConfigError, "must name a class that inherits Samples"),
        # A recipe that trains no weights reads the section too, and refuses the same mistake.
        ("reef.control.recipe.base:Recipe", RecipeConfigError, "must name a class that inherits Samples"),
    ],
)
def test_a_recipe_rejects_a_pipeline_section_it_cannot_use(recipe, error, message) -> None:
    pipeline = {"samples": {"module": "tests.control.recipe.test_generated_tasks:ScriptedGenerator"}}
    with pytest.raises(error, match=message):
        load(recipe=recipe, pipeline_settings=pipeline)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["groups_per_step", "batch_size"])
def test_a_recipe_rejects_recipe_settings_nothing_consumes(key) -> None:
    """A recipe-shaped reef.* key no config field consumes must fail the recipe's load loudly: the alternative is a
    scenario silently running on recipe defaults. A stage setting such as batch_size belongs under its pipeline
    key, not under reef.*."""
    with pytest.raises(RecipeConfigError, match="SlimeBuiltinRecipe does not consume") as excinfo:
        load(recipe=SLIME_BUILTIN_RECIPE, recipe_config={key: 4})
    # The error names the key as a recipe file spells it, and lists what the recipe would consume.
    assert f"does not consume recipe.config.{key.replace('_', '-')};" in str(excinfo.value)
    assert "recipe.config.training-mode" in str(excinfo.value)


@pytest.mark.unit
def test_slime_runtime_config_carries_the_ray_cluster_and_serving_the_configured_inference_handler() -> None:
    from reef.config.training import training_deployment_for
    from reef.core.weight_layout import ArtifactFormat
    from reef.deploy.server.serving import serving_runtime_config
    from reef.inference.engines.sglang.chat import SGLangInferenceHandler

    settings = service_settings(
        training_backend="slime",
        inference_backend="sglang",
        inference_num_gpus=1,
        tensor_parallel_size=1,
        inference_remote={"url": "http://inference:8000"},
        inference_handler_factory="reef.plugins.inference_runtime:SGLangInferenceHandler",
        inference_handler_config={"tool_call_parser": "qwen25"},
    )
    backend = training_deployment_for("slime")

    config = backend.component_config(dataclasses.asdict(settings))
    assert (config["ray_address"], config["namespace"]) == ("ray-head:6379", "reef")
    assert config["settings"]["model_path"] == "/models/demo"
    serving = serving_runtime_config(settings, backend, ArtifactFormat("full"))
    assert serving["inference_handler_factory"] is SGLangInferenceHandler
    assert serving["inference_handler_config"] == {"tool_call_parser": "qwen25"}


@pytest.mark.unit
def test_a_weight_recipe_loads_as_a_training_recipe_and_the_deployment_builds_its_component(
    stub_repository, tmp_path
) -> None:
    # A training recipe loads through the weight-recipe branch.
    assert isinstance(load(recipe=WEIGHT_TRAINING_RECIPE), WeightTrainingRecipe)
    # The deployment's training backend built the component.
    with build(tmp_path) as dispatcher:
        (component,) = dispatcher.job_components
        assert component.received_model_path == "/models/demo"


@pytest.mark.unit
def test_a_stage_key_reaches_the_record_to_sample_stage_only(stub_repository, tmp_path) -> None:
    pipeline = {"samples": {"config": {"realign_threshold": 2}}}
    recipe = load(recipe=SLIME_BUILTIN_RECIPE, pipeline_settings=pipeline)

    # The key belongs to the samples class; the training component never receives it.
    with build(tmp_path) as dispatcher:
        assert "realign_threshold" not in dispatcher.job_components[0].config
    assert recipe.stages().samples.config == {"realign_threshold": 2}
    TrainingPipeline.of(recipe.stages(), PipelineContext("s")).close()


@pytest.mark.unit
def test_a_weight_recipe_of_a_deployment_that_names_no_model_loads_without_one(stub_repository, tmp_path) -> None:
    # Each scenario names its model (RFC #1972): the deployment's recipes load with no model of their own.
    assert load(recipe=WEIGHT_TRAINING_RECIPE, model_path="") is not None
    assert training_recipe_config(WeightTrainingRecipe, {}, model_path=None) == {"data": {}}


class HeldJobComponent(StubTrainingComponent):
    """A component whose submitted jobs run until :meth:`finish_jobs` ends them.

    A job enters ``submitted`` after its status: the test waits on ``submitted`` from another thread and then calls
    :meth:`finish_jobs`, which reads the status and would otherwise find it missing or see a late ``running`` undo it.
    """

    def submit(self, job: TrainingJob) -> None:
        if job.job_id not in self.statuses:
            self.statuses[job.job_id] = JobStatus(job.job_id, "running")
            self.submitted.append(job)

    def finish_jobs(self) -> None:
        for job in self.submitted:
            if self.statuses[job.job_id].state == "running":
                self.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.train(job))


class AdapterInference(StubInferenceRuntime):
    """Serve each snapshot under its ``model.txt`` version; ``per_scenario_adapters`` reports a version per scenario."""

    def __init__(self, *, per_scenario_adapters: bool) -> None:
        super().__init__(per_scenario_adapters=per_scenario_adapters)

    def serving_adapter_runtime_load_id(self, scenario: str) -> str | None:
        return f"adapter:{scenario}:{self.served}"

    def served_model_name(self, scenario: str) -> str:
        return f"adapter:{scenario}:{self.served}"

    def serve(self, artifact: Artifact) -> str:
        return super().serve(artifact.materialize())


@pytest.mark.unit
@pytest.mark.parametrize("per_scenario_adapters", [False, True], ids=["shared-weights", "per-scenario-adapters"])
def test_status_reports_the_running_job_the_finished_jobs_and_the_served_adapter(
    tmp_path, monkeypatch, per_scenario_adapters
) -> None:
    synchronization_timeout_seconds = 30
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = HeldJobComponent(tmp_path / "checkpoints")
    runtime = AdapterInference(per_scenario_adapters=per_scenario_adapters)
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live_objects(component, runtime),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=SQLiteScenarioStorage(tmp_path / "agent-record"),
        coordination=memory_coordination(),
        recipes=FixedRecipe(TestPolicyRecipe()),
    ).start()

    async def math_status(client: TestClient) -> dict:
        response = await client.get("/reef/status")
        assert response.status == 200
        return (await response.json())["scenarios"]["math"]

    async def wait_for(client: TestClient, finished_jobs: int, running: bool) -> dict:
        deadline = time.monotonic() + synchronization_timeout_seconds
        while time.monotonic() < deadline:
            block = await math_status(client)
            if (
                block["finished_jobs"] == finished_jobs
                and bool(block["training_jobs"]) == running
                and block["served_artifact_id"]
                == dispatcher.lifecycle.registry.get_or_create("math").artifact_status()["weights"]["active"]
            ):
                return block
            await asyncio.sleep(0.01)
        pytest.fail(f"status did not reach {finished_jobs} finished jobs: {block}")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            dispatcher.lifecycle.registry.get_or_create("math")
            idle = await wait_for(client, finished_jobs=0, running=False)
            assert (idle["training_jobs"], idle["finished_jobs"]) == ([], 0)
            assert "last_drain_at" not in idle and "checkpoint_storage" not in idle
            assert ("adapter_runtime_load_id" in idle) is per_scenario_adapters

            dispatcher.records.accept_record(inference(1, idle["served_artifact_id"]))
            dispatcher.records.accept_record(report(1))
            running = await wait_for(client, finished_jobs=0, running=True)
            # The training service hands the queued job to the component on its own thread.
            deadline = time.monotonic() + synchronization_timeout_seconds
            while not component.submitted and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            (job,) = component.submitted
            assert running["training_jobs"] == [
                {
                    "job_id": job.job_id,
                    # Control's trainer names the root snapshot; the component got its own start of it.
                    "start": running["training_jobs"][0]["start"],
                    "checkpoints_handled": 0,
                    "train_from": None,
                    "backend": "stub",
                }
            ]

            component.finish_jobs()
            finished = await wait_for(client, finished_jobs=1, running=False)
            # The status names the artifact that serves the scenario: the job's checkpoint, once it is active.
            (active,) = [row["artifact_id"] for row in dispatcher.artifacts.list_artifacts("math") if row["active"]]
            assert finished["served_artifact_id"] == active != idle["served_artifact_id"]
            if per_scenario_adapters:
                assert finished["adapter_runtime_load_id"] == "adapter:math:w1"
            else:
                assert "adapter_runtime_load_id" not in finished

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_service_tokens_keep_rotation_order_and_drop_empties() -> None:
    config = {"reef": {"tokens": ["alice", "bob", "", "alice", "  carol  "]}}
    assert service_config_from_mapping(config).tokens == ("alice", "bob", "carol")
    with pytest.raises(ValueError, match=r"reef\.tokens must be a list"):
        service_config_from_mapping({"reef": {"tokens": "alice,bob"}})


@pytest.mark.parametrize("parse", [service_config_from_mapping, recipe_settings_from_mapping])
def test_retired_service_token_is_never_ignored_or_passed_to_a_recipe(parse) -> None:
    with pytest.raises(ValueError, match=r"reef\.tokens") as error:
        parse({"reef": {"token": "secret", "tokens": ["next"]}})
    assert "secret" not in str(error.value)


def test_service_tokens_never_reach_the_recipe() -> None:
    config = {"reef": {"recipe": "openclawrl", "tokens": ["next"], "batch_size": 2}}
    owned = recipe_settings_from_mapping(config).recipe_config
    assert set(owned) == {"batch_size"}


@pytest.mark.unit
def test_stack_service_env_names_the_config_and_interpolates_service_values(tmp_path: Path) -> None:
    from reef.deploy.process import ProcessWorker as _Stack

    config = {"reef": {"port": 8900}}
    stack = _Stack(config, [{"name": "ray-head"}], tmp_path / "stack", 60, tmp_path / "serve.yaml")

    env = stack._process_env({"name": "ray-head", "env": {"RAY_ADDRESS": "127.0.0.1:${reef.port}"}})

    assert env["RAY_ADDRESS"] == "127.0.0.1:8900"
    assert env["REEF_CONFIG"] == str(tmp_path / "serve.yaml")


@pytest.mark.unit
def test_stack_graceful_shutdown_ignores_deliberate_child_termination(tmp_path: Path) -> None:
    from reef.deploy.process import ProcessWorker as _Stack

    stack = _Stack({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")
    process = _Process()
    stack._procs["service"] = process

    stack.shutdown(grace=0)

    assert process.returncode == -signal.SIGTERM


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_terminates_descendants_after_the_service_leader_exits(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy.process import ProcessWorker as _Stack

    run_dir = tmp_path / "stack"
    run_dir.mkdir()
    child_ready = tmp_path / "child.ready"
    child_stopped = tmp_path / "child.stopped"
    child_code = f"""
import os
import signal
import time
from pathlib import Path

def stop(signum, frame):
    Path({str(child_stopped)!r}).write_text(str(signum))
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
Path({str(child_ready)!r}).write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""
    leader_code = f"""
import subprocess
import sys

subprocess.Popen([sys.executable, "-c", {child_code!r}])
"""
    service = {
        "name": "service",
        "command": [sys.executable, "-c", leader_code],
    }
    stack = _Stack({}, [service], run_dir, 60, tmp_path / "serve.yaml")
    # This test targets lifecycle, not readiness polling.

    try:
        stack.start()
        leader = stack._procs["service"]
        child_pid = written_pid(child_ready)
        assert leader.wait(timeout=5) == 0
        assert os.getpgid(child_pid) == leader.pid

        stack.shutdown(grace=2)

        assert child_stopped.read_text() == str(int(signal.SIGTERM))
    finally:
        group = stack._process_groups.get("service")
        if group is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_signals_descendants_after_the_leader_exits(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import process as orchestrator
    from reef.deploy.process import ProcessWorker

    stack = ProcessWorker({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")
    stack._procs["service"] = _Process(returncode=0)
    stack._process_groups["service"] = 123
    group_alive = True
    signals = []

    def killpg(pgid, signum):
        nonlocal group_alive
        if signum == 0:
            if not group_alive:
                raise ProcessLookupError
            return
        signals.append((pgid, signum))
        group_alive = False

    monkeypatch.setattr(orchestrator.os, "killpg", killpg)
    monkeypatch.setattr(
        orchestrator.os,
        "getpgid",
        lambda pid: (_ for _ in ()).throw(ProcessLookupError),
    )
    monkeypatch.setattr(orchestrator.os, "getpgrp", lambda: 999)

    stack.shutdown(grace=1)

    assert signals == [(123, signal.SIGTERM)]


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_escalates_surviving_groups_in_reverse_dependency_order(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import process as orchestrator
    from reef.deploy.process import ProcessWorker

    stack = ProcessWorker(
        {},
        [{"name": "dependency"}, {"name": "dependent"}],
        tmp_path,
        60,
        tmp_path / "serve.yaml",
    )
    stack._procs = {
        "dependency": _Process(pid=101),
        "dependent": _Process(pid=202),
    }
    stack._process_groups = {"dependency": 101, "dependent": 202}
    alive_groups = {101, 202}
    signals = []

    def killpg(pgid, signum):
        if signum == 0:
            if pgid not in alive_groups:
                raise ProcessLookupError
            return
        signals.append((pgid, signum))
        if signum == signal.SIGKILL:
            alive_groups.remove(pgid)

    monkeypatch.setattr(orchestrator.os, "killpg", killpg)
    monkeypatch.setattr(orchestrator.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(orchestrator.os, "getpgrp", lambda: 999)

    stack.shutdown(grace=0)

    assert signals == [
        (202, signal.SIGTERM),
        (101, signal.SIGTERM),
        (202, signal.SIGKILL),
        (101, signal.SIGKILL),
    ]


@pytest.mark.unit
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_refuses_a_reused_process_group_id(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import process as orchestrator
    from reef.deploy.process import ProcessWorker

    stack = ProcessWorker({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")
    stack._procs["service"] = _Process(returncode=0, pid=123)
    stack._process_groups["service"] = 123
    signals = []

    monkeypatch.setattr(orchestrator.os, "getpgid", lambda pid: 123)
    monkeypatch.setattr(orchestrator.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(orchestrator.os, "killpg", lambda pgid, signum: signals.append((pgid, signum)))

    stack.shutdown(grace=0)

    assert signals == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("returncode", "signal_during_poll", "exit_code"),
    [
        # Any unexpected child exit is a failure.
        (0, False, 1),
        (1, False, 1),
        # A signal that arrives after the watchdog began its polling pass, before shutdown made the child exit.
        (-signal.SIGTERM, True, 0),
    ],
)
def test_the_watchdog_fails_on_an_unexpected_child_exit_only(
    tmp_path: Path, returncode: int, signal_during_poll: bool, exit_code: int
) -> None:
    from reef.deploy.stack import _Stack
    from reef.execution.executor.uniproc import UniProcExecutor

    stack = _Stack({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")

    class Worker:
        def status(self):
            if signal_during_poll:
                stack._stopping.set()
            return {"service": returncode}

        def read_log(self, *args):
            return "", 0

    stack._executors["service"] = UniProcExecutor.from_workers([Worker()])

    try:
        stack._watchdog()
        assert stack.exit_code == exit_code
    finally:
        stack._executors["service"].shutdown()


@pytest.mark.unit
def test_stack_installs_signal_handlers_before_starting_watchdog(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack

    stack_instance = stack._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
    handlers = {}
    started = []

    monkeypatch.setattr(stack.signal, "signal", lambda signum, handler: handlers.setdefault(signum, handler))

    class Watcher:
        def join(self, timeout):
            pass

        def start(self):
            assert signal.SIGINT in handlers and signal.SIGTERM in handlers
            started.append(True)
            stack_instance._stopping.set()

    monkeypatch.setattr(stack.threading, "Thread", lambda **kwargs: Watcher())

    stack_instance.block()

    assert started == [True]


@pytest.mark.unit
def test_stack_signal_during_event_wait_does_not_deadlock(tmp_path: Path) -> None:
    # Isolate the real signal and non-reentrant Event lock: a regression must
    # time out a child process, not leave the pytest runner deadlocked.
    program = textwrap.dedent(
        """
        import signal
        import threading
        from pathlib import Path
        from reef.deploy import stack as orchestrator

        class InterruptDuringWait(threading.Event):
            def wait(self, timeout=None):
                with self._cond:
                    signal.raise_signal(signal.SIGINT)
                return super().wait(0)

        class Watcher:
            def __init__(self, **kwargs):
                pass
            def start(self):
                pass
            def join(self, timeout):
                pass

        stack = orchestrator._Stack({}, [], Path.cwd(), 60, Path('unused.yaml'))
        stack._stopping = InterruptDuringWait()
        orchestrator.threading.Thread = Watcher
        stack.block()
        assert stack._stopping.is_set()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", program], cwd=tmp_path, capture_output=True, text=True, timeout=15, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("received signal, shutting down") == 1


@pytest.mark.unit
def test_second_stack_signal_skips_shutdown_grace(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module
    from reef.execution.executor.uniproc import UniProcExecutor

    stack = stack_module._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
    handlers = {}
    stopped = []
    monkeypatch.setattr(stack_module.signal, "signal", lambda signum, handler: handlers.setdefault(signum, handler))

    class Watcher:
        def start(self):
            handlers[signal.SIGINT](signal.SIGINT, None)

        def join(self, timeout):
            pass

    class Worker:
        def request_stop(self):
            stopped.append("requested")

        def tree_alive(self):
            handlers[signal.SIGINT](signal.SIGINT, None)
            return True

        def shutdown(self, grace):
            stopped.append(grace)

        def read_log(self, name, offset):
            return "", offset

    def unexpected_wait(seconds):
        pytest.fail("the second signal should skip the remaining grace period")

    monkeypatch.setattr(stack_module.threading, "Thread", lambda **kwargs: Watcher())
    stack.block()
    # Restore real threads before the executor creates its RPC worker.
    monkeypatch.undo()
    monkeypatch.setattr(stack_module.time, "sleep", unexpected_wait)
    stack._executors["service"] = UniProcExecutor.from_workers([Worker()])
    stack.shutdown(grace=30)

    assert stopped == ["requested", 0]


@pytest.mark.unit
@pytest.mark.parametrize("config_path", [example_owned("recipes/opd/examples/math/serve.yaml")])
def test_opd_example_trains_an_adapter_against_the_teacher_engine(monkeypatch, config_path) -> None:
    from tests.support.config_helpers import load_deployment

    from reef.execution.executor.arguments import native_arguments

    monkeypatch.setenv("OPD_MODEL_PATH", "/models/qwen3-8b-sft")
    monkeypatch.setenv("OPD_TEACHER_PATH", "/models/qwen3-32b")
    monkeypatch.setenv("OPD_RUN_DIR", "/tmp/opd-test")
    monkeypatch.setenv("OPD_RECIPE_API_URL", "http://host.docker.internal:8900")
    # The stack binds every address, so it needs a token to start.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    config = load_deployment(PROJECT_ROOT / config_path)
    args = service_config_from_mapping(config)
    assert args.teacher_model_path == "/models/qwen3-32b"
    assert args.teacher_num_gpus == 2
    flags = native_arguments(config["reef"]["training_backend_options"])
    # The recipe's run gets the config beside the deployment file. The teacher engine takes the place of the option
    # teacher-checkpoint, so the config names no algorithm option.
    parameters = json.loads((PROJECT_ROOT / config_path).with_name("config.json").read_text())["job_parameters"]
    assert set(parameters) == {"options"}
    # Each job carries the training hyperparameters; the deployment sets the adapter.
    assert native_arguments(parameters["options"]).count("--rollout-temperature=1.0") == 1
    assert "--megatron-lora-rank=128" in flags

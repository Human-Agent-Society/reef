from __future__ import annotations

import logging
import subprocess
import sys
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import tests
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.grouped_pg import PgAlgorithm
from tests.support.recipe_files import SDFT_MOUNT, load_recipe_config, mounted_recipe
from tests.support.records import memory_records
from tests.support.runtime_stubs import (
    STUB_ROOT,
    StubInferenceRuntime,
    StubTrainingComponent,
    job_sized_stages,
    live_objects,
)
from tests.support.slime_builtin_recipe import SLIME_BUILTIN_RECIPE, SlimeBuiltinRecipe
from tests.support.step_recipe import StepJobData, StepRecipe, StepReport
from tests.support.threshold_pipeline import ThresholdJobData
from tests.support.trainers import recipe_trainer
from tests.support.trajectories import policy_trajectory

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.config import recipe_config_from_mapping
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import build_recipe, load_recipe
from reef.control.recipe.registry import recipe_class_for, warn_older_recipe_class
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.live_objects import LiveObjects, check_recipe_objects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError, PluginReference
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server.startup_recipes import DeploymentRecipes, deployment_objects
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import TrainingBackendFacts
from reef.train.jobs.base import NoJobData
from reef.train.jobs.distill import DistillJobData
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family
from reef.train.slime_backend.objectives.tttd.algorithm import TttdAlgorithm
from reef.train.tinker_backend.facts import TinkerFacts
from reef.train.tinker_backend.objectives.tttd import TttdTinkerAlgorithm
from reef.train.tinker_backend.parameters import TinkerJobDefaults


@dataclass(frozen=True, kw_only=True)
class ClassAlgorithmRecipe(WeightTrainingRecipe):
    """A recipe whose algorithm is one class for each backend, Slime and Tinker."""

    algorithm = (TttdAlgorithm, TttdTinkerAlgorithm)


def pipeline_stages(recipe_type: type[Recipe], section: dict) -> PipelineSettings:
    """The recipe's stages configured by a deployment ``pipeline`` section, with jobs of one sample."""
    return job_sized_stages(recipe_type.pipeline_spec(), section)


#: The stages that SAO's recipe files name: each scored rollout is one sample, and a job holds the samples as they
#: come.
SAO_STAGES = PipelineSpec(ScoredRolloutSamples, DistillJobData)


def sao_recipe(section: dict) -> WeightTrainingRecipe:
    """The recipe of an SAO recipe file: the generic weight recipe with the ``sao`` objective, a report of one scored
    rollout, and ``SAO_STAGES`` configured by a deployment ``pipeline`` section, with jobs of one sample."""
    return WeightTrainingRecipe(
        pipeline_stages=job_sized_stages(SAO_STAGES, section),
        job_parameters={"objective": "sao"},
        configured_report=ScoredRolloutReport,
    )


def step_grid(groups_per_step: int, rollouts_per_group: int) -> PipelineSettings:
    return pipeline_stages(
        StepRecipe,
        {"samples": {"config": {"groups_per_step": groups_per_step, "rollouts_per_group": rollouts_per_group}}},
    )


@pytest.mark.unit
def test_a_pipeline_section_that_sets_max_staleness_is_refused_with_what_to_do() -> None:
    for key in ("max_staleness", "max-staleness"):
        with pytest.raises(
            PluginConfigError, match=r"max_staleness was removed.*Remove the key.*recipe\.algorithm\.max-artifact-lag"
        ):
            job_sized_stages(SAO_STAGES, {"samples": {"config": {key: 0}}})


@pytest.mark.unit
def test_an_sao_recipe_file_takes_its_lag_bound_from_its_algorithm_section() -> None:
    def config(algorithm: dict, samples: dict) -> dict:
        pipeline = {
            "samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples", "config": samples},
            "jobs": {"config": {"job_samples": 1}},
        }
        return {
            "data": {"job_parameters": {"objective": "sao"}},
            "pipeline": pipeline,
            **({"algorithm": algorithm} if algorithm else {}),
        }

    def bound(algorithm: dict, samples: dict) -> int | None:
        recipe = load_recipe(WeightTrainingRecipe, config(algorithm, samples), {})
        return recipe_trainer(
            recipe, live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT
        ).pipeline.recipe.max_artifact_lag

    # A recipe that names no algorithm class has the default bound of WeightAlgorithm.max_artifact_lag.
    assert bound({}, {}) == 0
    assert bound({"max-artifact-lag": 18}, {}) == 18
    # The older key in the samples config still gives the bound, and the samples class never sees it.
    assert bound({}, {"max-artifact-lag": 18}) == 18
    saved = load_recipe(WeightTrainingRecipe, config({}, {"max-artifact-lag": "18"}), {})
    updated = saved.with_samples_config({"threshold": 2})
    assert updated.stages().max_artifact_lag == 18
    assert updated.stages().samples.config == {"threshold": 2}
    assert updated.with_samples_config({"max_artifact_lag": 3}).stages().max_artifact_lag == 3
    for algorithm, samples in (({"max-artifact-lag": -1}, {}), ({}, {"max_artifact_lag": -1})):
        with pytest.raises(RecipeConfigError, match="max-artifact-lag must be a non-negative int"):
            load_recipe(WeightTrainingRecipe, config(algorithm, samples), {})


@pytest.mark.unit
def test_control_keeps_the_lag_bound_out_of_the_jobs() -> None:
    recipe = load_recipe(SlimeBuiltinRecipe, {"algorithm": {"max-artifact-lag": 4, "lambda-alpha": "1.5"}}, {})
    parameters = recipe.parameters_by_kind("slime")
    assert parameters["trajectory"]["algorithm_options"] == {"lambda-alpha": "1.5"}


def test_recipe_class_resolver_has_no_method_short_names() -> None:
    assert recipe_class_for("recipe") is Recipe
    assert recipe_class_for("sao") is None
    assert recipe_class_for("tttd") is None
    assert recipe_class_for("openclawrl") is None
    assert recipe_class_for("harness_evolve") is None


def test_dotted_reference_resolves_an_external_recipe_class() -> None:
    assert recipe_class_for("reef.control.recipe.base:Recipe") is Recipe
    assert recipe_class_for(SLIME_BUILTIN_RECIPE) is SlimeBuiltinRecipe


@pytest.mark.unit
def test_older_recipe_reference_warns_once_and_resolves_current_class(caplog: pytest.LogCaptureFixture) -> None:
    older_recipe = "reef.control.recipe:Recipe"
    current_recipe = "reef.control.recipe.base:Recipe"
    older_weight_recipe = "reef.control.recipe:WeightTrainingRecipe"
    current_weight_recipe = "reef.control.recipe.base:WeightTrainingRecipe"
    warn_older_recipe_class.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="reef.control.recipe.registry"):
            assert recipe_class_for(older_recipe) is Recipe
            assert recipe_class_for(older_recipe) is Recipe
            assert len(caplog.records) == 1
            first = caplog.records[0]
            assert first.levelno == logging.WARNING
            assert older_recipe in first.getMessage()
            assert current_recipe in first.getMessage()

            assert recipe_class_for(older_weight_recipe) is WeightTrainingRecipe
            assert len(caplog.records) == 2
            second = caplog.records[1]
            assert second.levelno == logging.WARNING
            assert older_weight_recipe in second.getMessage()
            assert current_weight_recipe in second.getMessage()

            caplog.clear()
            assert recipe_class_for(current_recipe) is Recipe
            assert caplog.records == []
    finally:
        warn_older_recipe_class.cache_clear()


@pytest.mark.parametrize(
    ("reference", "match"),
    [
        ("nowhere.to.be:Found", "cannot import recipe reference"),
        ("reef.control.recipe.base:missing", "cannot import recipe reference"),
        ("reef.control.recipe.base:config_field", "is not a Recipe class"),
        (":Recipe", "must be 'package.module:ClassName'"),
    ],
)
def test_dotted_recipe_rejects_bad_references(reference: str, match: str) -> None:
    with pytest.raises(RecipeConfigError, match=match):
        recipe_class_for(reference)


@pytest.mark.parametrize(
    ("recipe", "name", "jobs_type", "objective", "report_type"),
    [
        (Recipe(), "recipe", NoJobData, None, None),
        (
            SlimeBuiltinRecipe(
                pipeline_stages=pipeline_stages(SlimeBuiltinRecipe, {"jobs": {"config": {"buffer_size": 3}}}),
            ),
            "slime_builtin",
            ThresholdJobData,
            "openclawrl",
            None,
        ),
        (
            sao_recipe({"jobs": {"config": {"buffer_size": 4}}}),
            "recipe",
            DistillJobData,
            "sao",
            ScoredRolloutReport,
        ),
        (
            StepRecipe(pipeline_stages=step_grid(2, 3)),
            "step",
            StepJobData,
            "tttd",
            StepReport,
        ),
    ],
)
def test_concrete_recipe_builds_its_processor_objective_and_report_type(
    recipe, name, jobs_type, objective, report_type
) -> None:
    trainer = recipe_trainer(recipe, live_objects(), "math", memory_records("math"), root=STUB_ROOT)

    assert recipe.name == name
    assert recipe.report_type is report_type
    assert type(trainer.pipeline) is TrainingPipeline
    assert isinstance(trainer.pipeline.classic_recipe.jobs, jobs_type)
    if objective is None:
        assert trainer.job_loop is None
    else:
        assert trainer.job_loop is not None
        assert trainer.pipeline.context.job_parameters["trajectory"]["objective"] == objective
    assert trainer.pipeline.context.report_type is report_type


def test_recipe_build_resolves_its_declared_objective_in_a_fresh_process() -> None:
    # A service process never imports the Slime driver: the objective resolves through the recipe class's
    # declaration alone. In-process tests cannot pin this (a sibling test may have imported the objective's module
    # for the whole session), hence the subprocess.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(Path(tests.__file__).parent.parent)!r})\n"
                "from tests.support.step_recipe import StepRecipe\n"
                "from tests.support.records import memory_records\n"
                "from reef.control.recipe.stages import PipelineSettings\n"
                "from tests.support.runtime_stubs import STUB_ROOT, live_objects\n"
                "grid = {'samples': {'config': {'groups_per_step': 1, 'rollouts_per_group': 3}},"
                " 'jobs': {'config': {'job_samples': 3}}}\n"
                "stages = PipelineSettings.from_setting(grid, spec=StepRecipe.pipeline_spec(), environ={})\n"
                "from tests.support.trainers import recipe_trainer\n"
                "recipe = StepRecipe(pipeline_stages=stages)\n"
                "trainer = recipe_trainer(recipe, live_objects(), 'math', memory_records('math'), root=STUB_ROOT)\n"
                "objective = trainer.pipeline.context.job_parameters['trajectory']['objective']\n"
                "assert objective == 'tttd'\n"
                "from reef.train.slime_backend.objectives import resolve_objective\n"
                "assert resolve_objective(objective).loss_family == 'tttd'\n"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _turn_inference(agent_record_id: str, tokens: list[int], log_prob: float) -> AgentRecord:
    return AgentRecord.create(
        scenario="math",
        request_type=RequestType.INFERENCE,
        agent_record_id=agent_record_id,
        payload={
            "response": {
                "training": {
                    "tokens": tokens,
                    "loss_mask": [1],
                    "rollout_log_probs": [log_prob],
                    "artifact_id": "artifact-1",
                }
            }
        },
    )


@pytest.mark.parametrize(
    ("recipe", "metadata"),
    [
        (sao_recipe({}), {}),
        (
            StepRecipe(pipeline_stages=step_grid(1, 3)),
            {"step": 0, "group": 0, "rollout": 0},
        ),
    ],
)
def test_cookbook_recipes_reject_multi_turn_policy_samples(recipe, metadata) -> None:
    # Unsupported multi-turn training fails explicitly and preserves its inputs.
    trainer = recipe_trainer(recipe, live_objects(), "math", memory_records("math"), root=STUB_ROOT)
    pipeline = trainer.pipeline
    pipeline.push(_turn_inference("i1", [10, 20], -0.1))
    pipeline.push(_turn_inference("i2", [10, 20, 11, 21], -0.2))
    with pytest.raises(ValueError, match="accept_multi_turn"):
        pipeline.push(
            AgentRecord.create(
                scenario="math",
                request_type=RequestType.REPORT,
                agent_record_id="r1",
                payload={"score": 1.0, "references": ["i1", "i2"], "metadata": metadata},
                references=("i1", "i2"),
            )
        )

    assert not pipeline.ready(1)
    assert "r1" not in pipeline.classic_recipe.stage.releasable_record_ids()


def test_training_recipe_requires_its_training_component() -> None:
    with pytest.raises(RecipeConfigError, match="requires the facts of its training backend"):
        check_recipe_objects(build_recipe("tests.support.step_recipe:StepRecipe", {}), LiveObjects())


@dataclass(frozen=True, kw_only=True)
class SlimeOnlyRecipe(WeightTrainingRecipe):
    """A weight recipe whose algorithm is one Slime class (``PgAlgorithm``), and no class of another backend."""

    algorithm = PgAlgorithm


@pytest.mark.parametrize(
    ("recipe", "algorithm_backend", "message"),
    [
        # The test recipe's algorithm has a Slime class only.
        (SlimeOnlyRecipe, "tinker", r"has a class for slime \(PgAlgorithm\), and none for tinker"),
        # A backend that runs only its built-in algorithms runs no class of a recipe.
        (f"{__name__}:ClassAlgorithmRecipe", None, "and none for a backend that runs only its built-in algorithms"),
        (f"{__name__}:ClassAlgorithmRecipe", "tinker", None),
        # A recipe that names no algorithm class runs on such a backend: the test recipe names the built-in tttd.
        ("tests.support.step_recipe:StepRecipe", "tinker", None),
        ("tests.support.step_recipe:StepRecipe", None, None),
        ("reef.plugins.samples:WeightTrainingRecipe", None, None),
    ],
)
def test_a_recipe_whose_algorithm_has_no_class_for_the_backend_is_refused_at_mount(
    recipe: str | type[Recipe], algorithm_backend: str | None, message: str | None
) -> None:
    live = live_objects(StubTrainingComponent(algorithm_backend=algorithm_backend))
    built = build_recipe(recipe, {}) if isinstance(recipe, str) else load_recipe(recipe, {}, {})
    if message is None:
        check_recipe_objects(built, live)
        return
    with pytest.raises(RecipeConfigError, match=f"cannot train on the stub training backend: .*{message}"):
        check_recipe_objects(built, live)


#: The facts of a Slime and of a Tinker deployment, which state the built-in algorithm names of their backends.
SLIME_FACTS = SlimeFacts("/models/base")
TINKER_FACTS = TinkerFacts("org/base", None, 8, TinkerJobDefaults(1, 1e-4, 0.0))
SLIME_NAMES = "opd, openclawrl, opsd, sao, sdft, sdpo, sft, slime_dataset, tttd"


@pytest.mark.parametrize(
    ("facts", "recipe", "objective", "message"),
    [
        # The recipe names the built-in openclawrl, which only Slime has.
        (
            TINKER_FACTS,
            SLIME_BUILTIN_RECIPE,
            None,
            (
                r"SlimeBuiltinRecipe cannot train on the tinker training backend: unknown tinker objective "
                r"'openclawrl': the built-in ones are group_mean_baseline, sft, tttd;"
            ),
        ),
        (SLIME_FACTS, SLIME_BUILTIN_RECIPE, None, None),
        # SDPO's recipe file (None) with another job-parameters.objective.
        (
            TINKER_FACTS,
            None,
            "sdpo",
            r"WeightTrainingRecipe cannot train on the tinker training backend: unknown tinker objective 'sdpo'",
        ),
        (SLIME_FACTS, None, "sdpo", None),
        (SLIME_FACTS, None, "sdpoo", f"unknown slime objective 'sdpoo': the built-in ones are {SLIME_NAMES};"),
        # The built-in tttd is on both backends.
        (TINKER_FACTS, "tests.support.step_recipe:StepRecipe", None, None),
        (SLIME_FACTS, "tests.support.step_recipe:StepRecipe", None, None),
        # Mount imports no class reference: the backend imports it when it checks the job.
        (TINKER_FACTS, None, "my_methods.losses:MyLoss", None),
    ],
)
def test_mount_refuses_an_algorithm_name_that_the_training_backend_does_not_have(
    facts: TrainingBackendFacts, recipe: str | None, objective: str | None, message: str | None
) -> None:
    built = (
        build_recipe(recipe, {})
        if recipe is not None
        else mounted_recipe(SDFT_MOUNT, {"data": {"job_parameters": {"objective": objective}}})
    )
    live = LiveObjects(runtime=StubInferenceRuntime(), training=facts)
    if message is None:
        check_recipe_objects(built, live)
        return
    with pytest.raises(RecipeConfigError, match=message):
        check_recipe_objects(built, live)


@pytest.mark.parametrize("objective", ["sft", "a_name_of_some_image", "my_methods.losses:MyLoss"])
def test_mount_checks_no_name_on_a_backend_that_checks_each_jobs_objective(objective: str) -> None:
    # A backend whose names depend on each job, such as one whose jobs each name a training image, states no names:
    # it checks the objective when it admits the job.
    live = live_objects(StubTrainingComponent(algorithm_backend=None, builtin_algorithms=None))
    check_recipe_objects(mounted_recipe(SDFT_MOUNT, {"data": {"job_parameters": {"objective": objective}}}), live)


def test_recipe_config_routes_sections_to_their_consumers() -> None:
    settings = recipe_config_from_mapping(
        {
            "implementation": SLIME_BUILTIN_RECIPE,
            "pipeline": {"jobs": {"config": {"buffer_size": 4}}},
            "model": {"path": "/models/qwen"},
        }
    )
    recipe = build_recipe(settings["implementation"], {}, config=settings)

    assert recipe.stages().jobs.config == {"buffer_size": 4}


def test_recipe_config_requires_implementation(tmp_path) -> None:
    path = tmp_path / "recipes.yaml"
    path.write_text("recipe:\n  config:\n    training_mode: auto\n")

    with pytest.raises(RecipeConfigError, match=r"recipe\.implementation must name a recipe class"):
        load_recipe_config(path)


def deployment_settings(tmp_path, inference):
    """The settings of a deployment whose ``inference`` section is ``inference``."""
    config, _ = resolve_deployment_config({"inference": inference}, None, tmp_path / "serve.yaml")
    return service_config_from_mapping(config)


def test_a_weight_recipe_on_a_deployment_that_trains_no_weights_requires_a_training_backend(tmp_path) -> None:
    settings = deployment_settings(tmp_path, {"upstream-url": "http://127.0.0.1:30000"})
    recipe = DeploymentRecipes(settings, {}).load({"implementation": "reef.plugins.samples:WeightTrainingRecipe"})
    live = deployment_objects(settings, {}, runs_training=False)

    with pytest.raises(RecipeConfigError, match="requires the facts of its training backend"):
        check_recipe_objects(recipe, live)


def test_the_deployment_runtime_resolves_a_provider_by_its_section(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-minimax-key")
    # A local proxy: the deployment's own endpoint. It names no model: each scenario names its own.
    local = deployment_settings(
        tmp_path, {"runtime": {"type": "inference_proxy", "base_url": "http://127.0.0.1:30000", "timeout_s": 300}}
    )
    local_runtime = deployment_objects(local, {}, runs_training=False).runtime
    assert isinstance(local_runtime, InferenceProxyRuntime)
    assert (local_runtime.base_url, local_runtime.model_path) == ("http://127.0.0.1:30000", "")

    # A hosted provider reads its key from the variable that api_key_env names.
    hosted = deployment_settings(
        tmp_path,
        {
            "runtime": {
                "type": "inference_proxy",
                "base_url": "https://api.minimax.io/anthropic",
                "api_key_env": "ANTHROPIC_AUTH_TOKEN",
                "timeout_s": 300,
            },
        },
    )
    runtime = deployment_objects(hosted, {"ANTHROPIC_AUTH_TOKEN": "test-minimax-key"}, runs_training=False).runtime
    assert isinstance(runtime, InferenceProxyRuntime)
    assert runtime.base_url == "https://api.minimax.io/anthropic"
    assert runtime.provider_key == "test-minimax-key"


@pytest.mark.parametrize(
    ("recipe_type", "group_id", "loss_family"),
    [(SlimeBuiltinRecipe, None, "openclawrl"), (StepRecipe, "0", "tttd")],
)
def test_a_recipes_objective_prepares_its_jobs_for_its_loss_family(
    recipe_type: type[WeightTrainingRecipe], group_id: str | None, loss_family: str
) -> None:
    # Both driver selection and batch preparation use the same method binding.
    sample = replace(policy_trajectory("i1", (5, 1), (1,), (-0.1,), 0.5), group_id=group_id)
    others = (("i2", 1.5), ("i3", 1.0))
    more = tuple(sample.with_metadata(source_agent_record_id=name, reward=reward) for name, reward in others)
    batch = JobData("b", (sample, *more))
    algorithm = resolve_objective(recipe_type.default_parameters("slime")["trajectory"]["objective"])
    assert algorithm.loss_family == loss_family
    assert resolve_loss_family(loss_family_reference(algorithm)).loss_family == loss_family
    assert algorithm.prepare_job(batch, {}).action == "train"


def test_a_recipe_file_uses_the_configured_job_size() -> None:
    recipe = mounted_recipe(SDFT_MOUNT, {"pipeline": {"jobs": {"config": {"job_samples": 4, "buffer_size": 16}}}})
    jobs = TrainingPipeline.of(recipe.stages(), PipelineContext("math")).classic_recipe.jobs
    assert (jobs.job_samples, jobs.buffer_size) == (4, 16)


@pytest.mark.unit
def test_a_stage_that_refuses_its_config_fails_the_scenario_with_a_recipe_config_error(tmp_path: Path) -> None:
    """The scenario factory builds the trainers from the recipe's stages, and reports a stage's refusal as an error
    of the recipe's config."""
    stages = PipelineSettings(samples=PluginReference(NoSamples, {"typo": 1}), jobs=PluginReference(NoJobData, {}))
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        recipes=FixedRecipe(Recipe(pipeline_stages=stages)),
    ).start()
    try:
        with pytest.raises(RecipeConfigError, match="typo"):
            dispatcher.lifecycle.registry.get_or_create("math")
        assert dispatcher.lifecycle.registry.get_optional("math") is None
    finally:
        dispatcher.close()


class ServedRecipeSamples(NoSamples):
    """A samples class that only the recipe of one test names, so the test can tell whose stages a trainer
    runs."""


@pytest.mark.unit
def test_the_dispatcher_builds_a_scenarios_trainers_from_the_served_recipe(tmp_path) -> None:
    stages = PipelineSettings.from_setting(None, spec=PipelineSpec(samples=ServedRecipeSamples), environ={})
    with closing(
        assemble_dispatcher(
            InMemoryRepositoryBackend.factory(),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            recipes=FixedRecipe(Recipe(name="tttd", pipeline_stages=stages)),
        ).start()
    ) as dispatcher:
        scenario = dispatcher.lifecycle.registry.get_or_create("discovery")

        # The scenario's one trainer runs the stages that the served recipe names.
        [component_trainer] = scenario.trainers
        assert type(component_trainer.trainer.pipeline.classic_recipe.samples) is ServedRecipeSamples

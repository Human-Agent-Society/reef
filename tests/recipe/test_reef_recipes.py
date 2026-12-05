from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import tests
from tests.support.records import memory_records
from tests.support.runtime_stubs import STUB_ROOT, StubTrainingComponent, job_sized_stages, live_objects
from tests.support.trainers import recipe_trainer
from tests.support.trajectories import policy_trajectory

from recipes.openclawrl import OpenClawRLJobData, OpenClawRLRecipe
from recipes.sao import SAOJobData, SAORecipe
from recipes.tttd import TTTDGroupedRolloutReport, TTTDJobData, TTTDRecipe
from reef.api.assembly.server import load_named_recipe
from reef.control.scenario.live_objects import LiveObjects, check_recipe_objects
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core import AgentRecord, RequestType
from reef.core.plugins import PluginConfigError
from reef.core.reports import ScoredRolloutReport
from reef.inference.http import InferenceProxyRuntime
from reef.recipe import Recipe, RecipeConfigError, load_recipe_config
from reef.recipe.config import recipe_config_from_mapping
from reef.recipe.loading import build_recipe
from reef.recipe.registry import recipe_class_for
from reef.recipe.stages import PipelineSettings
from reef.samples.context import PipelineContext
from reef.train.jobs import NoJobData
from reef.train.slime_backend.objectives import resolve_objective
from reef.train.types import JobData


def pipeline_stages(recipe_type: type[Recipe], section: dict) -> PipelineSettings:
    """The recipe's stages configured by a deployment ``pipeline`` section, with jobs of one sample."""
    return job_sized_stages(recipe_type.pipeline_spec(), section)


def tttd_grid(groups_per_step: int, rollouts_per_group: int) -> PipelineSettings:
    return pipeline_stages(
        TTTDRecipe,
        {"record2sample": {"config": {"groups_per_step": groups_per_step, "rollouts_per_group": rollouts_per_group}}},
    )


@pytest.mark.unit
@pytest.mark.parametrize("recipe_type", [OpenClawRLRecipe, SAORecipe, TTTDRecipe])
def test_a_pipeline_section_that_sets_max_staleness_is_refused_with_what_to_do(recipe_type) -> None:
    for key in ("max_staleness", "max-staleness"):
        with pytest.raises(PluginConfigError, match=r"max_staleness was removed.*Remove the key.*max_artifact_lag"):
            pipeline_stages(recipe_type, {"record2sample": {"config": {key: 0}}})


@pytest.mark.unit
def test_sao_takes_its_lag_bound_in_its_own_settings() -> None:
    def stage(config: dict):
        recipe = SAORecipe(pipeline_stages=pipeline_stages(SAORecipe, {"record2sample": {"config": config}}))
        return recipe_trainer(
            recipe, live_objects(), "scenario", memory_records("scenario"), root=STUB_ROOT
        ).pipeline.samples

    assert stage({}).settings.max_artifact_lag == 0
    assert stage({"max_artifact_lag": 18}).settings.max_artifact_lag == 18
    with pytest.raises(PluginConfigError, match="max_artifact_lag must be a non-negative int"):
        stage({"max_artifact_lag": -1})


def test_recipe_class_resolver_has_no_method_short_names() -> None:
    assert recipe_class_for("recipe") is Recipe
    assert recipe_class_for("sao") is None
    assert recipe_class_for("tttd") is None
    assert recipe_class_for("openclawrl") is None
    assert recipe_class_for("harness_evolve") is None


def test_cookbook_weight_training_recipe_loss_family_mappings() -> None:
    mappings = {
        recipe_type.__name__: resolve_objective(
            recipe_type.default_parameters("slime")["trajectory"]["objective"]
        ).loss_family
        for recipe_type in (OpenClawRLRecipe, SAORecipe, TTTDRecipe)
    }

    assert mappings == {
        "OpenClawRLRecipe": "openclawrl",
        "SAORecipe": "sao",
        "TTTDRecipe": "tttd",
    }


def test_dotted_reference_resolves_an_external_recipe_class() -> None:
    assert recipe_class_for("reef.recipe.base:Recipe") is Recipe
    assert recipe_class_for("recipes.sao.recipe:SAORecipe") is SAORecipe


@pytest.mark.parametrize(
    ("reference", "match"),
    [
        ("nowhere.to.be:Found", "cannot import recipe reference"),
        ("reef.recipe.base:missing", "cannot import recipe reference"),
        ("reef.recipe.base:config_field", "is not a Recipe class"),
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
            OpenClawRLRecipe(
                pipeline_stages=pipeline_stages(OpenClawRLRecipe, {"sample2job": {"config": {"buffer_size": 3}}}),
            ),
            "openclawrl",
            OpenClawRLJobData,
            "recipes.openclawrl.slime.algorithm:OpenclawrlAlgorithm",
            None,
        ),
        (
            SAORecipe(
                pipeline_stages=pipeline_stages(SAORecipe, {"sample2job": {"config": {"buffer_size": 4}}}),
            ),
            "sao",
            SAOJobData,
            "recipes.sao.slime.algorithm:SaoAlgorithm",
            ScoredRolloutReport,
        ),
        (
            TTTDRecipe(pipeline_stages=tttd_grid(2, 3)),
            "tttd",
            TTTDJobData,
            "recipes.tttd.slime.algorithm:TttdAlgorithm",
            TTTDGroupedRolloutReport,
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
    assert isinstance(trainer.pipeline.jobs, jobs_type)
    if objective is None:
        assert trainer.job_loop is None
    else:
        assert trainer.job_loop is not None
        assert trainer.pipeline.context.job_parameters["trajectory"]["objective"] == objective
    assert trainer.pipeline.context.report_type is report_type


def test_tttd_build_resolves_its_declared_objective_in_a_fresh_process() -> None:
    # A service process never imports the Slime driver: the objective resolves through the recipe class's
    # declaration alone. In-process tests cannot pin this (a sibling test may have imported the objective's module
    # for the whole session), hence the subprocess.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(Path(tests.__file__).parent.parent)!r})\n"
                "from recipes.tttd import TTTDRecipe\n"
                "from tests.support.records import memory_records\n"
                "from reef.recipe.stages import PipelineSettings\n"
                "from tests.support.runtime_stubs import STUB_ROOT, live_objects\n"
                "grid = {'record2sample': {'config': {'groups_per_step': 1, 'rollouts_per_group': 3}},"
                " 'sample2job': {'config': {'job_samples': 3}}}\n"
                "stages = PipelineSettings.from_setting(grid, spec=TTTDRecipe.pipeline_spec(), environ={})\n"
                "from tests.support.trainers import recipe_trainer\n"
                "recipe = TTTDRecipe(pipeline_stages=stages)\n"
                "trainer = recipe_trainer(recipe, live_objects(), 'math', memory_records('math'), root=STUB_ROOT)\n"
                "objective = trainer.pipeline.context.job_parameters['trajectory']['objective']\n"
                "assert objective == 'recipes.tttd.slime.algorithm:TttdAlgorithm'\n"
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
        (SAORecipe(pipeline_stages=pipeline_stages(SAORecipe, {})), {}),
        (
            TTTDRecipe(pipeline_stages=tttd_grid(1, 3)),
            {
                "algorithm": "tttd",
                "step": 0,
                "group": 0,
                "rollout": 0,
                "groups_per_step": 1,
                "rollouts_per_group": 3,
                "comparison_set": "tttd-step-0-group-0",
            },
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
    assert "r1" not in pipeline.stage.releasable_record_ids()


def test_openclawrl_recipe_never_trains_on_reports() -> None:
    # The judging lives inside the pipeline's record2sample stage: a report is consumed
    # held for retention only — terminal on sight, releasable, never a candidate.
    trainer = recipe_trainer(
        OpenClawRLRecipe(pipeline_stages=pipeline_stages(OpenClawRLRecipe, {})),
        live_objects(),
        "math",
        memory_records("math"),
        root=STUB_ROOT,
    )
    pipeline = trainer.pipeline
    pipeline.push(
        AgentRecord.create(
            scenario="math",
            request_type=RequestType.REPORT,
            agent_record_id="r1",
            payload={"score": 1.0, "references": ["i1"]},
            references=("i1",),
        )
    )
    assert not pipeline.ready(1)
    decision = pipeline.stage.releasable_record_ids()
    assert "r1" in decision
    assert "r1" in decision
    trainer.close()


def test_recipe_factory_keeps_method_configuration_inside_recipe() -> None:
    recipe = build_recipe(
        "recipes.tttd.recipe:TTTDRecipe",
        {"REEF_TRAINER_URL": "http://trainer:8901", "REEF_TRAINER_TOKEN": "secret"},
        config={"pipeline": {"record2sample": {"config": {"groups_per_step": 2, "rollouts_per_group": 3}}}},
    )

    assert isinstance(recipe, TTTDRecipe)
    samples = TrainingPipeline.of(recipe.stages(), PipelineContext("math")).samples
    assert (samples.settings.groups_per_step, samples.settings.rollouts_per_group) == (2, 3)


def test_recipe_factory_refuses_a_stage_setting_in_the_recipe_config() -> None:
    # The step grid is the record2sample stage's config, not the recipe's.
    with pytest.raises(RecipeConfigError, match="does not consume"):
        build_recipe(
            "recipes.tttd.recipe:TTTDRecipe",
            {},
            config={"data": {"groups_per_step": 2}},
        )


def test_training_recipe_requires_its_training_component() -> None:
    with pytest.raises(RecipeConfigError, match="requires the facts of its training backend"):
        check_recipe_objects(build_recipe("recipes.tttd.recipe:TTTDRecipe", {}), LiveObjects())


@pytest.mark.parametrize(
    ("recipe", "algorithm_backend", "message"),
    [
        # SDFT has a Slime class only.
        ("recipes.sdft.recipe:SDFTRecipe", "tinker", r"has a class for slime \(SdftAlgorithm\), and none for tinker"),
        # A backend that runs only its built-in algorithms runs no class of a recipe.
        ("recipes.tttd.recipe:TTTDRecipe", None, "and none for a backend that runs only its built-in algorithms"),
        ("recipes.tttd.recipe:TTTDRecipe", "tinker", None),
        ("reef.recipe.sft:SFTRecipe", None, None),
    ],
)
def test_a_recipe_whose_algorithm_has_no_class_for_the_backend_is_refused_at_mount(
    recipe: str, algorithm_backend: str | None, message: str | None
) -> None:
    live = live_objects(StubTrainingComponent(algorithm_backend=algorithm_backend))
    built = build_recipe(recipe, {})
    if message is None:
        check_recipe_objects(built, live)
        return
    with pytest.raises(RecipeConfigError, match=f"cannot train on the stub training backend: .*{message}"):
        check_recipe_objects(built, live)


def test_recipe_config_routes_sections_to_their_consumers() -> None:
    settings = recipe_config_from_mapping(
        {
            "implementation": "recipes.openclawrl.recipe:OpenClawRLRecipe",
            "pipeline": {"sample2job": {"config": {"buffer_size": 4}}},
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


def test_named_recipe_resolves_preset_from_filename(tmp_path) -> None:
    path = tmp_path / "thorough.yaml"
    path.write_text(
        """recipe:
  implementation: recipe
  runtime:
    type: inference_proxy
    base_url: http://provider
    api_key: secret
inference:
  upstream-model: Qwen/Qwen3.5-27B
"""
    )

    recipe, runtime = load_named_recipe("thorough", config_directory=tmp_path)

    assert isinstance(recipe, Recipe)
    assert isinstance(runtime, InferenceProxyRuntime)


def test_config_backed_training_recipe_requires_an_injected_training_component(tmp_path) -> None:
    path = tmp_path / "sao-qwen.yaml"
    path.write_text(
        """recipe:
  implementation: recipes.sao.recipe:SAORecipe
inference:
  model-path: Qwen/Qwen3.5-27B
"""
    )
    with pytest.raises(RecipeConfigError, match="requires the facts of its training backend"):
        load_named_recipe("sao-qwen", config_directory=tmp_path)


def test_named_recipe_without_config_directory_resolves_core_recipe_only() -> None:
    assert isinstance(load_named_recipe("recipe", {})[0], Recipe)
    with pytest.raises(RecipeConfigError, match="unknown deployment recipe 'thorough'"):
        load_named_recipe("thorough", {})


def test_named_recipe_reads_the_config_directory_from_the_environment(tmp_path) -> None:
    (tmp_path / "thorough.yaml").write_text(
        "recipe:\n  implementation: recipe\ninference:\n  upstream-model: Qwen/Qwen3.5-27B\n"
    )

    recipe, _ = load_named_recipe("thorough", {"REEF_RECIPE_CONFIG_DIR": str(tmp_path)})

    assert isinstance(recipe, Recipe)


def test_named_recipes_never_import_implementation_references() -> None:
    with pytest.raises(RecipeConfigError, match="invalid recipe name"):
        load_named_recipe("reef.recipe.base:Recipe", {})


def test_named_recipe_configs_resolve_by_name(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-minimax-key")
    # A local proxy preset: the core recipe pinned to a deployment's
    # own endpoint and model.
    (tmp_path / "local-proxy.yaml").write_text(
        "recipe:\n"
        "  implementation: recipe\n"
        "  runtime:\n"
        "    type: inference_proxy\n"
        "    base_url: http://127.0.0.1:30000\n"
        "    timeout_s: 300\n"
        "inference:\n"
        "  upstream-model: Qwen/Qwen3.6-27B\n"
    )
    _, local_runtime = load_named_recipe("local-proxy", config_directory=tmp_path)

    settings = load_recipe_config(tmp_path / "local-proxy.yaml")
    assert settings["model"]["path"] == "Qwen/Qwen3.6-27B"
    assert isinstance(local_runtime, InferenceProxyRuntime)
    assert local_runtime.model_path == "Qwen/Qwen3.6-27B"

    # The hosted-provider shape (api_key_env) needs no built-in example: any
    # directory of named YAMLs resolves the same way.
    (tmp_path / "hosted-proxy.yaml").write_text(
        "recipe:\n"
        "  implementation: recipe\n"
        "  runtime:\n"
        "    type: inference_proxy\n"
        "    base_url: https://api.minimax.io/anthropic\n"
        "    api_key_env: ANTHROPIC_AUTH_TOKEN\n"
        "    timeout_s: 300\n"
        "inference:\n"
        "  upstream-model: MiniMax-M3\n"
    )
    _, runtime = load_named_recipe("hosted-proxy", config_directory=tmp_path)
    assert isinstance(runtime, InferenceProxyRuntime)
    assert runtime.model_path == "MiniMax-M3"
    assert runtime.base_url == "https://api.minimax.io/anthropic"
    assert runtime.provider_key == "test-minimax-key"


def test_cookbook_objectives_signal_their_recipes_loss_family() -> None:
    # Both driver selection and batch preparation use the same method binding.
    from dataclasses import replace

    from reef.train.slime_backend.objectives.loss_families import loss_family_reference, resolve_loss_family

    first = policy_trajectory("i1", (5, 1), (1,), (-0.1,), 0.5)
    second = first.with_metadata(source_agent_record_id="i2", reward=1.5)
    third = first.with_metadata(source_agent_record_id="i3", reward=1.0)
    checked = set()
    for recipe_type in (OpenClawRLRecipe, SAORecipe, TTTDRecipe):
        objective = recipe_type.default_parameters("slime")["trajectory"]["objective"]
        expected_family = resolve_objective(objective).loss_family
        assert recipe_type.pipeline_spec().jobs is not NoJobData
        if recipe_type is TTTDRecipe:
            batch = JobData(
                "b",
                tuple(
                    replace(sample, group_id=str(index))
                    for index, group in enumerate(((first, second, third),))
                    for sample in group
                ),
            )
        else:
            batch = JobData(
                "b",
                (
                    first,
                    second,
                ),
            )
        algorithm = resolve_objective(objective)
        signal = algorithm.prepare_job(batch, {})
        assert signal.action == "train"
        assert algorithm.loss_family == expected_family, recipe_type.__name__
        assert resolve_loss_family(loss_family_reference(algorithm)).loss_family == expected_family
        checked.add(recipe_type.__name__)
    assert checked == {"OpenClawRLRecipe", "SAORecipe", "TTTDRecipe"}


def test_opd_recipe_uses_configured_runtime() -> None:
    from recipes.opd import OPDRecipe

    recipe = build_recipe(
        "recipes.opd.recipe:OPDRecipe",
        {},
        config={
            "pipeline": {"sample2job": {"config": {"job_samples": 4, "buffer_size": 16}}},
        },
    )
    assert isinstance(recipe, OPDRecipe)
    jobs = TrainingPipeline.of(recipe.stages(), PipelineContext("math")).jobs
    assert (jobs.job_samples, jobs.buffer_size) == (4, 16)

"""CoralRecipe: deployment wiring for the CORAL example.

Requires the reef checkout (recipe base + the tttd algorithm classes); skipped
otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

reef_recipe = pytest.importorskip("reef.recipe.base", reason="requires a reef checkout")

from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.plugins import PluginConfigError
from reef.recipe.config import stage_config_in_pipeline
from reef.recipe.errors import RecipeConfigError
from reef.recipe.loading import load_recipe
from reef.samples.context import PipelineContext
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.slime_backend.objectives import loss_families as slime_loss_families
from reef.train.tinker_backend import objectives as tinker_objectives


def _recipe_cls():
    from recipes.beta.coral.recipe import CoralRecipe

    return CoralRecipe


EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "beta" / "coral" / "examples" / "coral_demo" / "serve.yaml"


def coral_recipe(config):
    return load_recipe(_recipe_cls(), config, {})


def test_the_recipe_binds_processor_and_grouped_machinery():
    recipe_cls = _recipe_cls()
    stages = recipe_cls.pipeline_spec()
    from recipes.beta.coral.jobs import CoralJobData
    from recipes.beta.coral.samples import CoralSamples

    assert (stages.samples, stages.sample2job) == (CoralSamples, CoralJobData)
    assert recipe_cls.default_parameters()["trajectory"] == {"objective": "tttd"}


def test_the_recipe_declares_the_reused_tttd_algorithm_on_both_backends():
    from recipes.tttd.recipe import TTTDRecipe
    from recipes.tttd.slime.algorithm import TttdAlgorithm
    from recipes.tttd.tinker import TttdTinkerAlgorithm

    objectives = _recipe_cls().objectives
    # CORAL names TTTD's classes, as TTTD's own recipe does.
    assert objectives == TTTDRecipe.objectives
    slime, tinker = objectives["slime"], objectives["tinker"]
    assert isinstance(slime_objectives.resolve_objective("tttd", slime), TttdAlgorithm)
    assert isinstance(slime_loss_families.resolve_loss_family("tttd", slime), TttdAlgorithm)
    assert isinstance(tinker_objectives.resolve_objective("tttd", tinker), TttdTinkerAlgorithm)


def test_example_pipeline_section_builds_the_coral_stages():
    from recipes.beta.coral.jobs import CoralJobData
    from recipes.beta.coral.samples import CoralGrouping, CoralSamples

    deployment = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    stages = stage_config_in_pipeline(deployment)["pipeline"]
    pipeline = TrainingPipeline.of(coral_recipe({"pipeline": stages}).stages(), PipelineContext("coral-demo"))

    assert isinstance(pipeline.samples, CoralSamples)
    assert isinstance(pipeline.samples.grouping, CoralGrouping)
    assert pipeline.samples.grouping.group_size == 2
    assert pipeline.samples.exclusive_sources, "each attempt owns its inference records"
    assert pipeline.samples.settings.accept_multi_turn_policy_samples
    assert isinstance(pipeline.sample2job, CoralJobData)
    # Each stage keeps its parsed settings.
    assert pipeline.samples.settings.group_size == 2
    assert pipeline.sample2job.settings.job_samples == pipeline.sample2job.job_samples == 4


def test_default_group_size_is_four():
    pipeline = TrainingPipeline.of(coral_recipe({}).stages(), PipelineContext("coral-demo"))

    assert pipeline.samples.grouping.group_size == 4


@pytest.mark.parametrize("key", ["group_size", "group-size"])
def test_group_size_in_the_recipe_config_is_refused(key):
    with pytest.raises(RecipeConfigError, match="does not consume"):
        coral_recipe({"data": {key: 2}})


@pytest.mark.parametrize(
    ("pipeline", "message"),
    [
        ({"record2sample": {"config": {"group_size": 1}}}, "at least two"),
        ({"sample2job": {"config": {"group_size": 2}}}, "CoralJobData: unknown config fields: group_size"),
    ],
)
def test_bad_stage_config_is_refused_when_the_pipeline_builds(pipeline, message):
    recipe = coral_recipe({"pipeline": pipeline})
    with pytest.raises(PluginConfigError, match=message):
        TrainingPipeline.of(recipe.stages(), PipelineContext("coral-demo"))

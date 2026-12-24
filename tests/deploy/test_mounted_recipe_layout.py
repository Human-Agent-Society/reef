"""The layout of the recipe object that a scenario mounts. These tests end with the recipe classes."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from reef.config.layout import component_config_arguments, name_recipe_classes
from reef.config.parsing import mounted_recipe_settings
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.core.activation import ActivationRule
from reef.core.errors import DeployConfigError
from reef.core.plugins import import_plugin_class
from reef.deploy import orchestrator
from reef.deploy.cli import _apply_overrides
from reef.evaluation.activation import (
    AlwaysActivate,
    EvaluationActivation,
    activation_reference,
    build_activation_rule,
)
from reef.protocol.reports import Report

REPO_ROOT = Path(__file__).resolve().parents[2]


REPO_ROOT = Path(__file__).resolve().parents[2]


def mounted(recipe):
    """The settings of the recipe object ``recipe`` that a scenario mounts."""
    return mounted_recipe_settings(recipe)


def test_a_mounted_recipe_refuses_null_for_a_field_that_takes_no_null():
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "config": {"training-mode": None}}
    with pytest.raises(DeployConfigError, match="does not accept null"):
        mounted(recipe)


def test_recipe_config_refuses_a_stage_setting():
    # The training backend owns batch_size; the recipe config has no such field.
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "config": {"batch-size": 4}}
    with pytest.raises(DeployConfigError, match=r"unknown recipe\.config field: batch_size"):
        mounted(recipe)


def test_the_recipe_object_holds_the_settings_of_the_recipe_s_stages_and_algorithm():
    recipe = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "samples": {"max-artifact-lag": 2},
        "jobs": {"job-samples": 4},
        "algorithm": {"lambda-alpha": 0.5},
        "pipeline": {"samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples"}},
    }
    settings = mounted(recipe)
    # The pipeline section names the samples class; the jobs stage names the recipe's own class (RFC #1861).
    assert settings.pipeline_settings == {
        "samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples", "config": {"max-artifact-lag": 2}},
        "jobs": {"module": "reef.train.jobs.distill:DistillJobData", "config": {"job-samples": 4}},
    }
    assert settings.algorithm_options == {"lambda-alpha": 0.5}

    recipe["pipeline"] = {"jobs": {"config": {"job-samples": 2}}}
    with pytest.raises(DeployConfigError, match=r"recipe\.jobs and pipeline\.jobs\.config both set"):
        mounted(recipe)


def test_a_mounted_recipe_refuses_the_older_key_recipe_objective():
    # recipe.objective was the older key of recipe.algorithm (removed by RFC #1918).
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "objective": {"lambda-alpha": 0.5}}
    with pytest.raises(DeployConfigError, match=r"recipe\.objective"):
        mounted(recipe)


def test_declared_recipe_sections_support_leaf_overrides():
    config = {
        "reef": {
            "recipe": "reef.control.recipe.harness:HarnessEvolutionRecipe",
            "data": {"training_mode": "auto"},
            "evolution": {"adapter": "pi", "evaluation": {"tasks": ["one"], "repeats": 2}},
        }
    }
    arguments = component_config_arguments(config)
    result = _apply_overrides(
        config,
        {"recipe.config.evolution.evaluation.repeats": "4", "recipe.config.training-mode": "manual"},
        arguments=arguments,
    )
    assert result["reef"]["evolution"] == {"adapter": "pi", "evaluation": {"tasks": ["one"], "repeats": 4}}
    assert result["reef"]["data"]["training_mode"] == "manual"
    assert config["reef"]["evolution"]["evaluation"]["repeats"] == 2


def recipe_classes_of_the_repository() -> list[type[Recipe]]:
    """The recipe classes of ``reef.control.recipe.harness`` and of each cookbook ``recipe.py``."""
    modules = [
        "reef.control.recipe.harness",
        *(
            ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            for path in (REPO_ROOT / "recipes").rglob("recipe.py")
        ),
    ]
    classes: list[type[Recipe]] = []
    for name in modules:
        module = importlib.import_module(name)
        classes.extend(
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Recipe) and value.__module__ == name
        )
    return classes


@pytest.mark.parametrize("recipe_type", recipe_classes_of_the_repository(), ids=lambda recipe: recipe.__qualname__)
def test_the_named_classes_and_rule_are_the_ones_the_recipe_builds(recipe_type):
    named = name_recipe_classes({"reef": {"recipe": f"{recipe_type.__module__}:{recipe_type.__qualname__}"}})
    stages = PipelineSettings.from_setting(named["pipeline"], spec=recipe_type.pipeline_spec(), environ={})
    assert stages == PipelineSettings.from_setting(None, spec=recipe_type.pipeline_spec(), environ={})
    report = named.get("report")
    assert (None if report is None else import_plugin_class(report, Report, setting="report")) is recipe_type.report
    rule = build_activation_rule(activation_reference(named["activation"]))
    evaluation = recipe_type.evaluation if issubclass(recipe_type, WeightTrainingRecipe) else AlwaysActivate
    if issubclass(evaluation, ActivationRule):
        assert type(rule) is evaluation
    else:
        assert isinstance(rule, EvaluationActivation) and type(rule.evaluation) is evaluation
    # The deployment names no algorithm: each job's parameters name it.
    assert "training_objectives" not in named["reef"]


def test_each_component_of_a_composite_names_its_stage_classes_and_a_deployment_names_none(tmp_path):
    recipe = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.plugins.samples:WeightTrainingRecipe",
                    "report": "reef.plugins.samples:TeacherContextReport",
                    "config": {"pipeline": {"jobs": {"config": {"job_samples": 8}}}},
                },
                "records": {"implementation": "recipe"},
            }
        },
    }
    components = mounted(recipe).recipe_config["components"]
    assert components["weights"]["report"] == "reef.plugins.samples:TeacherContextReport"
    assert "report" not in components["records"]
    # A stage that the component leaves out is its class's own: a weight recipe's are NoSamples and DistillJobData.
    assert components["weights"]["config"]["pipeline"] == {
        "samples": {"module": "reef.samples.base:NoSamples"},
        "jobs": {"module": "reef.train.jobs.distill:DistillJobData", "config": {"job_samples": 8}},
    }
    assert components["records"]["config"]["pipeline"] == {
        "samples": {"module": "reef.samples.base:NoSamples"},
        "jobs": {"module": "reef.train.jobs.base:NoJobData"},
    }
    # A deployment holds no recipe, so it names no stage.
    inference = {"upstream-url": "http://127.0.0.1:9"}
    assert (
        "pipeline" not in orchestrator.resolve_config({"inference": inference}, None, tmp_path / "config.yaml").config
    )


def test_recipe_report_names_the_report_type_that_replaces_the_recipe_s():
    recipe = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "report": "reef.plugins.samples:ScoredRolloutReport",
    }
    assert mounted(recipe).report_setting == "reef.plugins.samples:ScoredRolloutReport"

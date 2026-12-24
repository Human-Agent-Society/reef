"""A scenario stores its mounted recipe and the samples config over it. These tests end with the recipe classes."""

from __future__ import annotations

from contextlib import closing

import pytest

from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.scenario.schema import SCENARIO_FIRST_VERSION, SCENARIO_SCHEMA_STEPS


def test_settings_keep_a_recipe_and_a_samples_config(durable):
    settings = ScenarioSettings(
        samples_config={"records": {"window": 2, "steps": [{"keep_score": {"min": 1.0}}]}},
        recipe={
            "implementation": "reef.plugins.samples:WeightTrainingRecipe",
            "config": {"job_parameters": {"marker": "mounted"}},
            "jobs": {"job_samples": 2},
            "activation": {"module": "never"},
        },
    )
    with closing(durable.open()) as storage:
        storage.write_settings("math", settings)
    with closing(durable.open()) as storage:
        assert storage.read_settings("math") == settings


def test_opening_a_database_of_version_23_moves_the_older_samples_config_name(durable):
    config = {"records": {"window": 2}}
    with closing(durable.open()) as storage:
        storage.write_settings("math", ScenarioSettings(samples_config=config))
        storage.write_settings("code", ScenarioSettings(samples_config={"records": {"window": 3}}))
    # A Reef before RFC #1918 stored the setting as record2sample_config; a Reef of its expand step wrote both names.
    durable.execute(
        "INSERT INTO {prefix}scenario_setting ({scope}name, value_json) "
        "SELECT {scope}'record2sample_config', '{}' FROM {prefix}scenario_setting WHERE value_json LIKE '%3%'"
    )
    durable.execute("UPDATE {prefix}scenario_setting SET name = 'record2sample_config' WHERE value_json LIKE '%2%'")
    durable.set_version(SCENARIO_FIRST_VERSION)

    with closing(durable.open()) as storage:
        assert storage.read_settings("math").samples_config == config
        assert storage.read_settings("code").samples_config == {"records": {"window": 3}}
    names = {name for rows in durable.execute("SELECT name FROM {prefix}scenario_setting") for (name,) in rows}
    assert names == {"samples_config"}
    assert durable.versions() == {SCENARIO_FIRST_VERSION + len(SCENARIO_SCHEMA_STEPS)}


def test_opening_a_database_of_version_24_moves_the_older_recipes(durable):
    # A Reef before the recipe package moved into reef.control stored its class references under reef.recipe, and a
    # Reef before the removal of the built-in recipes stored their classes.
    older_composite = {
        "implementation": "reef.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.recipe.sft:SFTRecipe",
                    "config": {
                        "job_parameters": {"save_interval": 50},
                        "pipeline": {
                            "samples": {"module": "my_cell:SetSFTSamples"},
                            "jobs": {"config": {"job_samples": 8}},
                        },
                    },
                },
                "harness": {"implementation": "recipes.gepa.recipe:GEPARecipe"},
            },
            "note": "made from reef.recipe.sft",
        },
    }
    composite = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.plugins.samples:WeightTrainingRecipe",
                    "report": "reef.plugins.samples:TeacherContextReport",
                    "config": {
                        "job_parameters": {"save_interval": 50, "objective": "sft"},
                        "job_parameter_kinds": ["trajectory"],
                        # The mount's own samples class stays; the jobs class is the class's.
                        "pipeline": {
                            "samples": {"module": "my_cell:SetSFTSamples"},
                            "jobs": {"module": "reef.train.jobs.sft:SFTJobData", "config": {"job_samples": 8}},
                        },
                    },
                },
                "harness": {"implementation": "recipes.gepa.recipe:GEPARecipe"},
            },
            "note": "made from reef.recipe.sft",
        },
    }
    older_dataset = {
        "implementation": "reef.control.recipe.dataset:DatasetRecipe",
        "config": {"training-mode": "manual"},
        "algorithm": {"eps-clip": "0.2", "max-artifact-lag": 2},
    }
    dataset = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "config": {
            "training-mode": "manual",
            # The class gave its algorithm's options to each job; the staleness bound stays for control.
            "job_parameters": {"objective": "slime_dataset", "algorithm_options": {"eps-clip": "0.2"}},
        },
        "algorithm": {"max-artifact-lag": 2},
        "pipeline": {
            "samples": {"module": "reef.plugins.samples:NoSamples"},
            "jobs": {"module": "reef.train.jobs.dataset:DatasetJobData"},
        },
    }

    custom = {
        "implementation": "custom:Recipe",
        "config": {
            "evolution": {"method": "reef.samples:NoSamples"},
            "components": {"x": {"implementation": "reef.samples:NoSamples"}},
        },
    }
    harness = {
        "implementation": "reef.plugins.recipe_host:HarnessEvolutionRecipe",
        "config": {"evolution": {"method": "reef.train.harness_backend.methods.reefine:ReefineMethod"}},
    }
    with closing(durable.open()) as storage:
        storage.write_settings("harness", ScenarioSettings(recipe=harness))
        storage.write_settings("custom", ScenarioSettings(recipe=custom))
        storage.write_settings("math", ScenarioSettings(recipe=older_composite))
        storage.write_settings("data", ScenarioSettings(recipe=older_dataset))
        storage.write_settings("code", ScenarioSettings(recipe=dataset))
    durable.set_version(24)

    for _ in range(2):
        # A store that opens again runs no step.
        with closing(durable.open()) as storage:
            assert storage.read_settings("math") == ScenarioSettings(recipe=composite)
            assert storage.read_settings("data").recipe == dataset
            assert storage.read_settings("code").recipe == dataset
            assert storage.read_settings("custom").recipe == custom
            assert storage.read_settings("harness").recipe == harness


@pytest.mark.parametrize(
    "config",
    [[], {"": {}}, {"records": "window=2"}, {"records": {"limit": float("nan")}}],
)
def test_settings_refuse_a_samples_config_that_is_not_json_objects_by_component(config):
    with pytest.raises(ValueError, match="samples_config"):
        ScenarioSettings(samples_config=config)


@pytest.mark.parametrize(
    ("recipe", "message"),
    [
        ([], "an object or null"),
        ({"config": {}}, "implementation must be a non-empty string"),
        ({"implementation": " "}, "implementation must be a non-empty string"),
        ({"implementation": "recipe", "runtime": {}}, "takes the keys"),
        ({"implementation": "recipe", "report": {}}, "report must be a string"),
        ({"implementation": "recipe", "jobs": [1]}, "jobs must be an object"),
        ({"implementation": "recipe", "config": {"limit": float("nan")}}, "encode as JSON"),
    ],
)
def test_settings_refuse_a_recipe_of_another_shape(recipe, message):
    with pytest.raises(ValueError, match=message):
        ScenarioSettings(recipe=recipe)


@pytest.mark.parametrize(
    "values", [{}, {"activation": {"module": "never"}, "recipe": {"implementation": "example.recipes:Recipe"}}]
)
def test_a_rule_kept_from_a_recipe_needs_an_activation_and_no_mounted_recipe(values) -> None:
    with pytest.raises(ValueError, match="requires an activation and no recipe"):
        ScenarioSettings(activation_from_recipe=True, **values)

"""The samples settings of a scenario beside its recipe. These tests end with the recipe classes."""

from __future__ import annotations


import pytest
from tests.support.runtime_stubs import DeclaredFacts, StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import UploadComponent

from reef.artifact.backend import DefaultStart
from reef.artifact.components import ScenarioComponents
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import request_components, with_samples_configs
from reef.harness.adapters import get_adapter
from reef.storage.scenario.store import ScenarioSettings
from reef.train.harness_backend.facts import HarnessFacts


@pytest.mark.unit
def test_a_samples_overlay_keeps_a_scenario_that_trains_on_requests_alone() -> None:
    live = live_objects(UploadComponent([], DefaultStart()), StubInferenceRuntime())
    assert request_components(Recipe(), live, ScenarioSettings()) == ("weights",)
    overlaid = Recipe().with_samples_config({"max_artifact_lag": 3})
    assert request_components(overlaid, live, ScenarioSettings()) == ("weights",)


@pytest.mark.unit
def test_the_samples_overlay_of_a_weights_trainer_is_the_one_under_weights() -> None:
    components = ScenarioComponents(
        {"weights": DeclaredFacts().component_spec(), "harness": HarnessFacts(get_adapter("pi")).component_spec()}
    )
    configs = {"weights": {"max_artifact_lag": 3}}
    # The record-only recipe trains no component: its keys would be those of the records component.
    assert with_samples_configs(Recipe(), components, configs).stages().max_artifact_lag is None
    # A scenario that trains on requests alone trains weights, and takes the keys under weights.
    assert with_samples_configs(Recipe(), components, configs, "weights").stages().max_artifact_lag == 3


@pytest.mark.unit
def test_an_explicitly_mounted_record_only_recipe_keeps_its_own_trainer() -> None:
    live = live_objects(UploadComponent([], DefaultStart()), StubInferenceRuntime())
    explicit = ScenarioSettings(recipe={"implementation": "recipe", "pipeline": {}})
    assert request_components(Recipe(), live, explicit) == ()

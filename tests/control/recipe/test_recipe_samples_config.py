"""A scenario's own samples config over the samples class that the deployment's recipe configures."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import pytest
from tests.support.harness_recipes import harness_dispatcher

from reef.control.recipe.base import Recipe
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.protocol.samples import SampleResult
from reef.samples.base import NoStage, Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.sets import RecordSet

STAGE = f"{__name__}:WindowSamples"


@dataclass(frozen=True)
class StateSettings(PluginSettings):
    """``window``, a non-negative int."""

    window: int = config_option(0, help="A number that the stage keeps.")

    def __post_init__(self) -> None:
        if self.window < 0:
            raise ValueError("window must be non-negative")


class WindowSamples(Samples):
    """A samples class that keeps its ``window``. It makes no sample."""

    def __init__(self, window: int) -> None:
        self.window = window

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        return cls(StateSettings.parse(config, plugin_class=cls).window)

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return NoStage(self)

    def make_samples(self, record_set: RecordSet) -> SampleResult:
        raise TypeError("WindowSamples forms no record set")


@pytest.fixture
def dispatcher(tmp_path):
    section = {"samples": {"module": STAGE, "config": {"window": 1}}}
    recipe = Recipe(pipeline_stages=PipelineSettings.from_setting(section, spec=PipelineSpec(), environ={}))
    opened = harness_dispatcher(tmp_path, recipe, LiveObjects())
    opened.lifecycle.registry.get_or_create("s")
    yield opened
    opened.close()


def window(dispatcher) -> int:
    stage = dispatcher.lifecycle.registry.require("s").trainer.pipeline.classic_recipe.samples
    assert isinstance(stage, WindowSamples)
    return stage.window


def test_a_scenario_builds_its_stage_with_its_own_keys_over_the_deployment_config(dispatcher):
    assert window(dispatcher) == 1
    dispatcher.settings.set_samples_config("s", {"records": {"window": 3}})
    assert window(dispatcher) == 3
    # An empty mapping goes back to the deployment's config.
    dispatcher.settings.set_samples_config("s", {})
    assert window(dispatcher) == 1

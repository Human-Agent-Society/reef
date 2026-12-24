"""A scenario's own samples config over the samples class that the deployment's recipe configures."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Self

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_recipes import harness_dispatcher

from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.core.config import config_option
from reef.core.plugins import PluginConfigError, PluginSettings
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
    url = "/reef/scenarios/s/update"

    async def run():
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            response = await client.post(url, json={"samples_config": {"records": {"window": 3}}})
            assert response.status == 200
            assert await response.json() == {"scenario": "s", "samples_config": {"records": {"window": 3}}}
            assert window(dispatcher) == 3
            settings = await (await client.get("/reef/scenarios/s/settings")).json()
            assert settings["samples_config"] == {"records": {"window": 3}} and "record2sample_config" not in settings

            # The older name of the setting was removed (RFC #1918): it is an unknown key.
            response = await client.post(url, json={"record2sample_config": {"records": {"window": 2}}})
            assert response.status == 400 and window(dispatcher) == 3

            # A refused config stores nothing, and the loaded instance stays.
            loaded = dispatcher.lifecycle.registry.require("s")
            for refused in (
                {"records": {"window": -1}},
                {"records": {"max_staleness": 1}},
                {"records": {"group_size": 2}},
                {"judge": {"window": 2}},
                {"records": 3},
                [],
            ):
                response = await client.post(url, json={"samples_config": refused})
                assert response.status == 400, refused
                assert dispatcher.lifecycle.registry.require("s") is loaded
            assert dispatcher.storage.read_settings("s").samples_config == {"records": {"window": 3}}

            # An empty mapping goes back to the deployment's config.
            response = await client.post(url, json={"samples_config": {}})
            assert response.status == 200
            assert window(dispatcher) == 1

    asyncio.run(run())


def test_the_setter_repairs_a_stored_config_that_no_longer_loads(dispatcher):
    # A config stored before an upgrade sets a removed key: the scenario refuses to load with it.
    settings = dispatcher.storage.read_settings("s")
    dispatcher.storage.write_settings("s", replace(settings, samples_config={"records": {"max_staleness": 1}}))
    with pytest.raises(PluginConfigError, match="max_staleness was removed"):
        dispatcher.lifecycle.registry.reload("s")

    with pytest.raises(ValueError, match="refused samples_config"):
        dispatcher.settings.set_samples_config("s", {"records": {"window": -1}})
    assert dispatcher.storage.read_settings("s").samples_config == {"records": {"max_staleness": 1}}

    assert dispatcher.settings.set_samples_config("s", {"records": {"window": 2}}) == {
        "samples_config": {"records": {"window": 2}}
    }
    assert window(dispatcher) == 2

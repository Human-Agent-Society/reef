"""The recorded traffic of a scenario fills the batch of its harness recipe, and the read channel serves the result. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from tests.api.harness.harness_channel import (
    EMPTY_SEED,
    HEADERS,
    PATCHES,
    UPDATE_POLL_S,
    UPDATE_TIMEOUT_S,
    evaluate,
    served,
)
from tests.support.harness_recipes import harness_dispatcher, harness_recipe

from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings


@pytest.mark.unit
def test_record_only_traffic_fires_a_step_and_publishes(tmp_path) -> None:
    """The report-free policy of a recipe end to end through the real service: recorded inference traffic alone fills
    the batch, one step runs on the unscored samples, and the read channel serves the winner."""
    recipe, live = harness_recipe(tmp_path, lambda workspace, services: PATCHES[0], seed=EMPTY_SEED, score=evaluate)
    stages = {"samples": {"module": "reef.samples.traces:InferenceSamples"}, "jobs": {"config": {"job_samples": 2}}}
    settings = PipelineSettings.from_setting(stages, spec=HarnessEvolutionRecipe.pipeline_spec(), environ={})
    dispatcher = harness_dispatcher(tmp_path, replace(recipe, pipeline_stages=settings), live)
    dispatcher.lifecycle.registry.get_or_create("delivery")

    async def run() -> None:
        async with served(dispatcher) as client:
            for prompt in ("first", "second"):
                response = await client.post(
                    "/v1/chat/completions", headers=HEADERS, json={"messages": [{"role": "user", "content": prompt}]}
                )
                assert response.status == 200
                await response.read()
            deadline = asyncio.get_running_loop().time() + UPDATE_TIMEOUT_S
            while True:
                response = await client.get("/reef/harness", headers=HEADERS)
                if response.status == 200:
                    manifest = await response.json()
                    assert manifest["evaluation"]["selected"] is True
                    assert "marker rules" in manifest["files"]["plugin/rules.md"]
                    break
                assert response.status == 404
                await response.read()
                if asyncio.get_running_loop().time() >= deadline:
                    pytest.fail("record-driven step did not publish")
                await asyncio.sleep(UPDATE_POLL_S)

    asyncio.run(run())

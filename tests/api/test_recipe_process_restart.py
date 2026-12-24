"""A scenario whose recipe runs in a process of its own starts it again after it died. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio
from dataclasses import replace

from aiohttp.test_utils import TestClient
from tests.support.trajectory_uploads import HEADERS, served, upload_trajectories
from tests.support.upload_recipes import UploadRecipe, dispatcher_for

AUTH = {"Authorization": HEADERS["Authorization"]}


def test_a_scenario_whose_recipe_process_dies_starts_it_again_and_trains_on(tmp_path):
    from tests.support.runtime_stubs import StubInferenceRuntime, live_objects
    from tests.support.trajectory_uploads import UploadComponent

    from reef.control.recipe.channel import RecipeChannel
    from reef.control.recipe.host import SubprocessHost

    recipe = UploadRecipe()
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    live = replace(live_objects(UploadComponent(recipe.batches, recipe.start), runtime), recipe_host=SubprocessHost())
    dispatcher = dispatcher_for(tmp_path, recipe, live=live)

    def recipe_process() -> RecipeChannel:
        channel = dispatcher.lifecycle.registry.get_or_create("s").trainer.pipeline.recipe
        assert isinstance(channel, RecipeChannel)
        return channel

    async def jobs_reach(count: int) -> None:
        async with asyncio.timeout(30):
            while len(recipe.batches) < count:
                await asyncio.sleep(0.05)

    async def check(client: TestClient) -> None:
        await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s"})
        assert (await upload_trajectories(client, HEADERS, "t1", "t2")).status == 201
        await jobs_reach(1)
        first = recipe_process()
        first.kill()
        # The next use of the recipe fails, the scenario is rebuilt, and its new recipe process replays the
        # records and trains the next uploads.
        assert (await upload_trajectories(client, HEADERS, "t3", "t4")).status == 201
        await jobs_reach(2)
        second = recipe_process()
        assert second is not first and second.alive()
        assert [sample.trajectory["session_id"] for sample in recipe.batches[1].samples] == ["t3", "t4"]

    served(dispatcher, check)

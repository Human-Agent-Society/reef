"""A recipe's samples class renders the uploaded trajectories of its jobs, and one that it refuses does not train. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio

from aiohttp.test_utils import TestClient
from tests.support.runtime_stubs import RecordedJob
from tests.support.trajectory_uploads import TOKEN, served, upload_trajectories
from tests.support.upload_recipes import RenderingSamples, UploadRecipe, dispatcher_for

AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def wait_for_batches(batches: list[RecordedJob], count: int) -> None:
    async with asyncio.timeout(20):
        while len(batches) < count:
            await asyncio.sleep(0.01)
    assert len(batches) == count


async def create_scenario(client: TestClient) -> None:
    response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
    assert response.status in (200, 201), await response.text()


def test_a_trajectory_that_cannot_train_is_skipped_and_jobs_get_the_rendered_samples(tmp_path):
    recipe = UploadRecipe(task_stage=RenderingSamples)
    dispatcher = dispatcher_for(tmp_path, recipe)

    async def check(client: TestClient) -> None:
        await create_scenario(client)
        # The write does not render the trajectories: the pipeline skips "bad" when it reads it.
        response = await upload_trajectories(client, AUTH, "t1", "bad", "t2")
        assert response.status == 201, await response.text()
        await wait_for_batches(recipe.batches, 1)

    served(dispatcher, check)
    (batch,) = recipe.batches
    assert [sample.trajectory["session_id"] for sample in batch.samples] == ["t1", "t2"]
    training = {"tokens": [1, 2], "loss_mask": [1], "rollout_log_probs": []}
    assert [sample.training for sample in batch.samples] == [training, training]

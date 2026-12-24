"""A recipe in its own process reads its generated tasks through the data service. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from aiohttp.test_utils import TestClient
from tests.support.harbor_tasks import task_for
from tests.support.trajectory_uploads import TOKEN, dispatcher_for, served, upload_live

from reef.core.tasks.harbor import write_harbor_task
from reef.storage.scenario.data_service import DataServiceReads, StaticDataServiceCredentials

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def test_a_recipe_in_its_own_process_reads_its_task_store_through_the_data_service(tmp_path: Path) -> None:
    from tests.support.recipe_files import generated_task_recipe

    from reef.control.recipe.classic import ClassicRecipe
    from reef.control.recipe.host import SubprocessHost
    from reef.samples.context import PipelineContext

    dispatcher = dispatcher_for(tmp_path, live=upload_live())
    stages = generated_task_recipe({"pipeline": {"samples": {"config": {"rounds": 0}}}}).stages()

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "math"})).status == 201
        session = dispatcher.storage.open("math")
        store = session.tasks.open("generated-tasks")
        store.begin_generation(generation=0, source_record_ids=("r1",))
        store.write_candidates(
            generation=0, directories=(write_harbor_task(task_for("task-a", "r1", 9000), tmp_path / "candidates"),)
        )
        store.publish_task(generation=0, index=0, split="train")
        store.complete_generation(generation=0)
        url = str(client.make_url("")).rstrip("/")
        asked: list[str] = []

        class CountedCredentials(StaticDataServiceCredentials):
            def credential(self, scenario: str) -> str | None:
                asked.append(scenario)
                return super().credential(scenario)

        reads = DataServiceReads(url, CountedCredentials(TOKEN))
        context = PipelineContext("math")
        local = ClassicRecipe.from_stages(stages, replace(context, task_reads=session.tasks))
        # The recipe process asks control for each credential, and reads the store through the data service. The
        # client blocks, so it runs off the server's event loop.
        channel = await asyncio.to_thread(SubprocessHost().start, stages, context, reads)
        try:
            remote_status = await asyncio.to_thread(channel.status)
        finally:
            await asyncio.to_thread(channel.close)
        assert remote_status["task_store"] == local.status()["task_store"] != {}
        assert asked and set(asked) == {"math"}

    served(dispatcher, check)

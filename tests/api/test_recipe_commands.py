"""``POST /reef/scenarios/{scenario}/recipe/commands`` gives the scenario's recipe a client's command."""

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.commanded_recipe import PausedRecipe, use_recipe
from tests.support.trajectory_uploads import dispatcher_for

from reef.api.app import create_app
from reef.control.recipe import Recipe

TOKEN = "secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUTE = "/reef/scenarios/s/recipe/commands"


@pytest.mark.integration
def test_a_command_reaches_the_recipe_and_the_answer_holds_the_recipes_status(tmp_path: Path) -> None:
    dispatcher = dispatcher_for(tmp_path, Recipe())

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
            refused = await client.post(ROUTE, headers=AUTH, json={"command": "retry"})
            assert refused.status == 400 and "takes no command 'retry'" in await refused.text()

            with dispatcher.locked_scenario("s") as current:
                pipeline = current.trainer_for(None).pipeline
                use_recipe(pipeline, PausedRecipe(pipeline.recipe))
            given = await client.post(ROUTE, headers=AUTH, json={"command": "retry", "arguments": {"restart": True}})
            assert given.status == 200, await given.text()
            command = {"command": "retry", "arguments": {"restart": True}}
            assert await given.json() == {"scenario": "s", "status": {"command": command}}
            assert pipeline.queries.state("command") == command

            for body in ({}, {"command": ""}, {"command": "stop", "arguments": []}, {"command": "stop", "now": 1}):
                assert (await client.post(ROUTE, headers=AUTH, json=body)).status == 400, body
            unknown = await client.post("/reef/scenarios/none/recipe/commands", headers=AUTH, json={"command": "stop"})
            assert unknown.status == 404
            assert (await client.post(ROUTE, json={"command": "stop"})).status == 401

    asyncio.run(run())

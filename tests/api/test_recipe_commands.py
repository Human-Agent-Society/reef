"""``POST /reef/scenarios/{scenario}/recipe/commands`` gives the scenario's recipe a client's command."""

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.commanded_recipe import PausedRecipe, use_recipe
from tests.support.runtime_stubs import job_sized_stages
from tests.support.trajectory_uploads import UploadRecipe, dispatcher_for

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


@pytest.mark.integration
def test_a_client_reads_the_step_limits_and_can_correct_a_refused_command(tmp_path: Path) -> None:
    config = {"max_steps": 3, "max_iterations": 1, "max_concurrent_rollouts": 4}
    procedure = {"module": "reef.control.recipe.directed:Directed", "config": config}
    stages = job_sized_stages(UploadRecipe.pipeline_spec(), {"procedure": procedure})
    dispatcher = dispatcher_for(tmp_path, UploadRecipe(training_mode="manual", pipeline_stages=stages))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status == 201
            restarted = await client.post(ROUTE, headers=AUTH, json={"command": "restart"})
            assert restarted.status == 200, await restarted.text()
            contract = await client.get("/reef/scenarios/s/contract", headers=AUTH)
            waiting = (await contract.json())["status"]["procedure"]
            assert waiting == (await restarted.json())["status"]["procedure"]
            assert waiting["available_commands"] == ["finish", "restart", "step", "stop"]
            assert waiting["step_options"] == {
                "kinds": ["evaluate", "process", "train"],
                "remaining_steps": 3,
                "remaining_trainings": 1,
                "max_concurrent_rollouts": 4,
            }
            request = {"artifact_id": "a0", "harness": {"name": "terminus-2"}}
            step = {"kind": "evaluate", "request": request, "expected_step": waiting["number"]}
            for bad in ({"expected_step": 0}, {"request": {**request, "start_id": "client"}}):
                body = {"command": "step", "arguments": {**step, **bad}}
                refused = await client.post(ROUTE, headers=AUTH, json=body)
                assert refused.status == 400, await refused.text()
                contract = await client.get("/reef/scenarios/s/contract", headers=AUTH)
                assert (await contract.json())["status"]["procedure"] == waiting
            finish = {"command": "finish", "arguments": {"reason": "enough data"}}
            done = await client.post(ROUTE, headers=AUTH, json=finish)
            assert done.status == 200, await done.text()
            finished = (await done.json())["status"]["procedure"]
            assert finished["status"] == "finished" and finished["procedure"]["steps"] == []
            assert finished["available_commands"] == ["restart"] and "step_options" not in finished

    asyncio.run(run())

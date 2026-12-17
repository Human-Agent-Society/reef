"""Command a scenario's recipe and read a named run from its trainer."""

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.commanded_recipe import PausedRecipe, use_recipe
from tests.support.runtime_stubs import job_sized_stages
from tests.support.trajectory_uploads import UploadRecipe, dispatcher_for

from reef.control.api.app import create_app
from reef.control.recipe import Recipe

TOKEN = "secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUTE = "/reef/scenarios/s/recipe/commands"
RUNS = "/reef/scenarios/s/recipe/runs"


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
    procedure = {
        "protocol": "reef.recipe/v1",
        "entrypoint": "reef.control.recipe.directed:Directed.run",
        "config": config,
    }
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


@pytest.mark.integration
def test_lookup_by_request_or_run_id_returns_the_public_tree_even_after_it_leaves_recent_history(
    tmp_path: Path,
) -> None:
    recipes = {
        "study": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.program:Sequence.run",
            "config": {"steps": [{"kind": "recipe", "name": "review"}]},
        },
        "review": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe.directed:Directed.run",
            "config": {"max_steps": 1},
        },
    }
    settings = {"recipes": recipes}
    stages = job_sized_stages(UploadRecipe.pipeline_spec(), settings)
    dispatcher = dispatcher_for(tmp_path, UploadRecipe(training_mode="manual", pipeline_stages=stages))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status == 201

            arguments = {"name": "study", "request_id": "r0", "inputs": {"private": "for the child"}}
            started = await client.post(ROUTE, headers=AUTH, json={"command": "run", "arguments": arguments})
            assert started.status == 200, await started.text()
            procedure = (await started.json())["status"]["procedure"]
            assert "step" in procedure["available_commands"]
            waiting = procedure["procedure"]
            root, child = (row["run_id"] for row in waiting["runs"])
            stop = {"command": "stop", "arguments": {"expected_run_id": child}}
            refused = await client.post(ROUTE, headers=AUTH, json=stop)
            assert refused.status == 400 and "child" in await refused.text()
            for route in (f"{RUNS}/{root}", f"{RUNS}/{child}", f"{RUNS}?request_id=r0"):
                response = await client.get(route, headers=AUTH)
                assert response.status == 200, await response.text()
                assert response.headers["Cache-Control"] == "no-store"
                summary = await response.json()
                assert summary == {"request_id": "r0", "source": "manual", "actions": 1, "runs": waiting["runs"]}
                fields = {"run_id", "parent_run_id", "name", "status", "result", "error"}
                assert all(row.keys() == fields for row in summary["runs"])
            assert (await client.get(f"{RUNS}/{root}")).status == 401
            assert (await client.get(f"{RUNS}?request_id=r0")).status == 401
            for query in ("", "?request_id=", "?request_id=r0&request_id=r1", f"?request_id={'x' * 257}"):
                assert (await client.get(RUNS + query, headers=AUTH)).status == 400
            assert (await client.get(f"{RUNS}/{root}?request_id=r0", headers=AUTH)).status == 400
            assert (await client.get(f"{RUNS}?request_id=missing", headers=AUTH)).status == 404
            assert (await client.get(f"{RUNS}/{root}?component=unknown", headers=AUTH)).status == 400
            for name in ("other", "missing"):
                response = await client.get(f"/reef/scenarios/{name}/recipe/runs/{root}", headers=AUTH)
                assert response.status == 404
                response = await client.get(f"/reef/scenarios/{name}/recipe/runs?request_id=r0", headers=AUTH)
                assert response.status == 404
            for unknown in ("recipe_runs", "0" * 64, root + ".0", root + ".01", root + ".2", child + ".1"):
                assert (await client.get(f"{RUNS}/{unknown}", headers=AUTH)).status == 404

            finish = {"command": "finish", "arguments": {"reason": "Done."}}
            ended = await client.post(ROUTE, headers=AUTH, json=finish)
            assert ended.status == 200, await ended.text()
            completed = (await ended.json())["status"]["procedure"]["procedure"]
            for index in range(1, 12):
                body = {"command": "run", "arguments": {"name": "study", "request_id": f"r{index}"}}
                assert (await client.post(ROUTE, headers=AUTH, json=body)).status == 200
                ended = await client.post(ROUTE, headers=AUTH, json=finish)
                assert ended.status == 200, await ended.text()
            recent = (await ended.json())["status"]["procedure"]["procedure"]["history"]
            assert len(recent) == 10 and all(row["request_id"] != "r0" for row in recent)
            dispatcher.registry.reload("s")
            for route in (f"{RUNS}/{root}", f"{RUNS}/{child}", f"{RUNS}?request_id=r0"):
                response = await client.get(route, params={"component": "weights"}, headers=AUTH)
                assert response.status == 200, await response.text()
                assert await response.json() == {
                    "request_id": "r0",
                    "source": "manual",
                    "actions": 1,
                    "runs": completed["runs"],
                }
            assert (await client.get(f"{RUNS}/{root}.2", headers=AUTH)).status == 404

    asyncio.run(run())

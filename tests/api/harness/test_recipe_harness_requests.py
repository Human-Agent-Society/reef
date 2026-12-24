"""A training request of a scenario that mounts a harness recipe. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_jobs import changed_rules
from tests.support.harness_recipes import harness_dispatcher as recipe_dispatcher
from tests.support.harness_recipes import harness_recipe, mode_mount
from tests.support.harness_service import catalog, train_request

from reef.control.api.app import create_app
from reef.control.scenario.scenario import Scenario
from reef.harness.tree.tree import TreePatch

#: A rules patch the scorer prefers (it looks for "marker"), and one it does not.
MARKER = TreePatch(changed_rules("marker rules\n"))


def request_rows(scenario) -> list[dict]:
    """The committed rows that answered a request, oldest first."""
    rows = [row for row in catalog(scenario) if row.get("metrics", {}).get("training_request")]
    return sorted(rows, key=lambda row: row["commit_number"])


async def post_request(client: TestClient, body: object, scenario: str = "agents"):
    return await client.post("/reef/train", headers={"x-reef-scenario": scenario}, json=body)


async def committed(scenario: Scenario, count: int, seconds: float = 30.0) -> list[dict]:
    """Return ``count`` request rows after the current training job finishes committing."""
    for _ in range(int(seconds / 0.05)):
        rows = request_rows(scenario)
        if len(rows) >= count and not scenario.trainer.job_running and not scenario.trainer.has_pending_commit:
            return rows
        await asyncio.sleep(0.05)
    raise AssertionError(f"{count} request step(s) did not commit in {seconds}s: {request_rows(scenario)}")


def test_a_request_commits_whatever_mode_a_mounted_recipe_was_in(tmp_path: Path) -> None:
    seen: list[tuple] = []

    def method(workspace, services):
        seen.append((workspace.traces(), workspace.request()))
        return MARKER

    # A large auto batch must not keep an explicit manual request waiting.
    dispatcher = recipe_dispatcher(tmp_path, *harness_recipe(tmp_path, method, job_samples=100))
    dispatcher.lifecycle.registry.get_or_create("agents")

    async def run():
        client = TestClient(TestServer(create_app(dispatcher)))
        await client.start_server()
        try:
            # A mount of the recipe in manual selects the mode, and loads a new instance.
            response = await client.post("/reef/scenarios/agents/update", json={"recipe": mode_mount("manual")})
            assert response.status == 200, await response.text()
            scenario = dispatcher.lifecycle.registry.get_or_create("agents")
            response = await post_request(client, train_request("run tests first", artifact_id="rel-3"))
            assert response.status == 200, await response.text()
            (row,) = await committed(scenario, 1)
            request = row["metrics"]["training_request"]
            assert request["text"] == "run tests first" and request["artifact_id"] == "rel-3"
            assert request["session"] == "3f1c2a9d0b7e"
            # A request carries its requires list everywhere it goes, empty when the person named nothing.
            assert request["requires"] == []
            [(traces, asked)] = seen
            assert traces == () and asked.id == request["id"] and asked.text == "run tests first"
            assert row["metrics"]["selected"] is True
            response = await client.post("/reef/scenarios/agents/update", json={"recipe": mode_mount("auto")})
            assert response.status == 200, await response.text()
            assert (
                dispatcher.lifecycle.registry.get_or_create("agents").trainer.pipeline.context.training_mode == "auto"
            )
        finally:
            await client.close()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()

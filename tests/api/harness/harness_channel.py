"""Shared setup for the harness route tests: a ``delivery`` scenario, a started client, and one evaluated step."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.harness_jobs import HarnessJobs, changed_rules, harness_jobs
from tests.support.harness_service import EchoInference, create_harness_scenario, harness_dispatcher, train_request

from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree, TreePatch

#: Each patch strictly raises the marker count, so every evaluated step wins and publishes.
PATCHES = (TreePatch(changed_rules("marker rules\n")), TreePatch(changed_rules("marker marker rules\n")))
#: The default seed: no files, so nothing is served before the first publish.
EMPTY_SEED = HarnessTree({})
#: The jobs of the scenario's training requests: a candidate that scores higher on one task wins.
JOBS = HarnessJobs()
HEADERS = {"x-reef-scenario": "delivery"}
UPDATE_TIMEOUT_S = 10.0
UPDATE_POLL_S = 0.01


def evaluate(task: str, result: TaskResult) -> float:
    return float(result.trajectory[-1]["rules"].count("marker"))


def channel_dispatcher(tmp_path: Path, patches, *, seed: HarnessTree = EMPTY_SEED) -> Dispatcher:
    """A ``delivery`` scenario whose method makes ``patches`` in order, then nothing; its root snapshot is ``seed``."""
    candidates = iter(patches)
    _, live = harness_jobs(tmp_path, lambda workspace, services: next(candidates, None), score=evaluate)
    dispatcher = harness_dispatcher(tmp_path, live)
    create_harness_scenario(dispatcher, "delivery", seed)
    return dispatcher


@asynccontextmanager
async def served(dispatcher: Dispatcher) -> AsyncIterator[TestClient]:
    """A started test client for the real app over ``dispatcher``, closed on exit."""
    client = TestClient(TestServer(create_app(dispatcher, inference_handler=EchoInference())))
    await client.start_server()
    try:
        deadline = asyncio.get_running_loop().time() + UPDATE_TIMEOUT_S
        while True:
            response = await client.get("/reef/scenarios/delivery/inference/status")
            status = await response.json()
            if response.status == 200 and status["state"] == "ready":
                break
            if asyncio.get_running_loop().time() >= deadline:
                pytest.fail(f"inference did not start: {status}")
            await asyncio.sleep(UPDATE_POLL_S)
        yield client
    finally:
        await client.close()
        dispatcher.close()


async def request_step(client: TestClient) -> None:
    """One training request, which wakes one step."""
    response = await client.post("/reef/train", headers=HEADERS, json=train_request("improve the rules", JOBS))
    assert response.status == 200, await response.text()


async def evaluated_step(client: TestClient) -> dict:
    """Drive one evaluated step through the wire; the manifest of the snapshot it published."""
    response = await client.get("/reef/harness", headers=HEADERS)
    previous = (await response.json())["artifact_id"] if response.status == 200 else None
    await request_step(client)
    deadline = asyncio.get_running_loop().time() + UPDATE_TIMEOUT_S
    while True:
        response = await client.get("/reef/harness", headers=HEADERS)
        if response.status == 200:
            manifest = await response.json()
            if manifest["artifact_id"] != previous:
                assert manifest["evaluation"]["selected"] is True
                return manifest
        else:
            assert response.status == 404
            await response.read()
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail("the harness update did not commit")
        await asyncio.sleep(UPDATE_POLL_S)

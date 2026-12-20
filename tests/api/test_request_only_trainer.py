"""A scenario that runs no recipe of its own trains on training requests alone (RFC #2370): a recipe run's train
action files them, and the trainer makes a job of the samples that each request names."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import TOKEN, UploadComponent, dispatcher_for, upload_trajectories

from reef.artifact import DefaultStart
from reef.control.api.app import create_app
from reef.control.recipe import Recipe

AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.mark.integration
def test_a_scenario_without_a_recipe_trains_the_samples_that_a_request_names(tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(
        tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime)
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1", "t2", "t3")).status == 201
            current = dispatcher.get_or_create_scenario("s")
            stored = [item.sample_id for item in dispatcher.storage.sample_store("s", current.store).page()]
            assert len(stored) == 3
            # No request, no job: the trainer runs in manual mode.
            await asyncio.sleep(0.2)
            assert batches == []

            # A request names its data by trajectory set: put two of the three items in one.
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1", "t2"], {"trajectory_sets": ["pick"]})
            body = {"text": "train on two of them", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            response = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=body)
            assert response.status == 200, await response.text()
            async with asyncio.timeout(20):
                while not batches:
                    await asyncio.sleep(0.02)
            assert sorted(sample.trajectory["session_id"] for sample in batches[0].samples) == ["t1", "t2"]
            settings = await (await client.get("/reef/scenarios/s/settings", headers=AUTH)).json()
            assert settings["training_mode"] == "manual" and settings["recipe"] is None

    asyncio.run(run())


@pytest.mark.integration
def test_a_scenario_binds_a_deployment_that_trains_one_scenario_at_its_first_request(tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(
        tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime)
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            # Scenarios that train nothing do not bind the deployment's training: a process holds any number.
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1")).status == 201
            current = dispatcher.get_or_create_scenario("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            first = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=body)
            assert first.status == 200, await first.text()
            # The first request bound this deployment's one training to s; another scenario's request is refused.
            other = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "other"}, json=body)
            assert other.status == 400 and "already bound to scenario 's'" in await other.text()

    asyncio.run(run())

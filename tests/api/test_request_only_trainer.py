"""A scenario that runs no recipe of its own trains on training requests alone (RFC #2370): a recipe run's train
action files them, and the trainer makes a job of the samples that each request names."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import DeclaredFacts, RecordedJob, StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import TOKEN, UploadComponent, dispatcher_for, upload_trajectories

from reef.artifact import DefaultStart, InMemoryRepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.control import ingest
from reef.control.api.app import create_app
from reef.control.recipe import Recipe
from reef.control.scenario.factory import trains_requests_only, with_samples_configs
from reef.harness.adapters import get_adapter
from reef.train.harness_backend.facts import HarnessFacts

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


@pytest.mark.integration
def test_a_refused_first_request_leaves_the_training_unbound(tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(
        tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime)
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            empty = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "no-such-set"}]}
            refused = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=empty)
            assert refused.status == 400
            # s queued nothing, so it holds nothing: other's valid request binds the training.
            assert (
                await upload_trajectories(client, AUTH, "t1", scenario="other", base="/reef/namespaces/other/data")
            ).status == 201
            current = dispatcher.get_or_create_scenario("other")
            store = dispatcher.storage.sample_store("other", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {**empty, "sets": [{"name": "pick"}]}
            accepted = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "other"}, json=body)
            assert accepted.status == 200, await accepted.text()

    asyncio.run(run())


@pytest.mark.integration
def test_a_scenario_that_trained_binds_the_training_again_when_it_loads_after_a_restart(tmp_path) -> None:
    batches: list[RecordedJob] = []
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def open_dispatcher():
        runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
        live = live_objects(UploadComponent(batches, DefaultStart()), runtime)
        return dispatcher_for(tmp_path, Recipe(), factory, live=live)

    async def train_s(dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1")).status == 201
            current = dispatcher.get_or_create_scenario("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            assert (
                await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=body)
            ).status == 200
            # The test's queue is in memory, so wait until the job's start is in the scenario's durable commits:
            # the job reached the training component, and no commit waits.
            async with asyncio.timeout(20):
                trainer = dispatcher.get_or_create_scenario("s").trainer
                while not (batches and trainer.has_trained and not trainer.has_pending_commit):
                    await asyncio.sleep(0.02)

    async def other_after_restart(dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            # s loads first and binds the training again, as its job ended before the restart.
            assert dispatcher.get_or_create_scenario("s") is not None
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            other = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "other"}, json=body)
            assert other.status == 400 and "already bound to scenario 's'" in await other.text()

    first = open_dispatcher()
    asyncio.run(train_s(first))
    first.close()
    second = open_dispatcher()
    try:
        asyncio.run(other_after_restart(second))
    finally:
        second.close()


@pytest.mark.unit
def test_a_samples_overlay_keeps_a_scenario_that_trains_on_requests_alone() -> None:
    live = live_objects(UploadComponent([], DefaultStart()), StubInferenceRuntime())
    assert trains_requests_only(Recipe(), live)
    assert trains_requests_only(Recipe().with_samples_config({"max_artifact_lag": 3}), live)


@pytest.mark.unit
def test_the_samples_overlay_of_a_weights_trainer_is_the_one_under_weights() -> None:
    components = ScenarioComponents(
        {"weights": DeclaredFacts().component_spec(), "harness": HarnessFacts(get_adapter("pi")).component_spec()}
    )
    configs = {"weights": {"max_artifact_lag": 3}}
    # The record-only recipe trains no component: its keys would be those of the records component.
    assert with_samples_configs(Recipe(), components, configs).stages().max_artifact_lag is None
    # A scenario that trains on requests alone trains weights, and takes the keys under weights.
    assert with_samples_configs(Recipe(), components, configs, "weights").stages().max_artifact_lag == 3


@pytest.mark.integration
def test_an_explicitly_mounted_record_only_recipe_keeps_its_own_trainer(tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(
        tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime)
    )
    with dispatcher.registry.lock_for("s"):
        dispatcher.get_or_create_scenario("s")
    settings = dispatcher.storage.read_settings("s")
    factory = dispatcher.registry._scenario_factory
    assert factory.requests_only("s", settings)
    assert not factory.requests_only("s", replace(settings, recipe={"implementation": "recipe", "pipeline": {}}))


@pytest.mark.integration
def test_another_first_request_waits_for_a_first_request_that_is_refused(tmp_path, monkeypatch) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(UploadComponent([], DefaultStart()), runtime))
    for name in ("s", "other"):
        dispatcher.get_or_create_scenario(name)
    filing = threading.Event()
    original = ingest.file_request

    def slow_refusal(current, request_id, payload, samples):
        if current.name != "s":
            return original(current, request_id, payload, samples)
        filing.set()
        time.sleep(0.5)
        raise ValueError("refused after a while")

    monkeypatch.setattr(ingest, "file_request", slow_refusal)
    body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
    refused: list[BaseException] = []

    def first() -> None:
        try:
            dispatcher.accept_request("s", body)
        except ValueError as exc:
            refused.append(exc)

    thread = threading.Thread(target=first)
    thread.start()
    assert filing.wait(5)
    # other's first request comes while s holds the claim. It waits for s's refusal, then claims the training and
    # reaches its own checks: its set is empty, so it is refused for that, not because the training is bound.
    with pytest.raises(ValueError, match="no training samples"):
        dispatcher.accept_request("other", body)
    thread.join(5)
    assert refused and not dispatcher.registry.holds_training("s")


@pytest.mark.unit
def test_a_reload_whose_settings_fail_claims_no_training(tmp_path, monkeypatch) -> None:
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(UploadComponent([], DefaultStart()), runtime))
    dispatcher.get_or_create_scenario("s")
    registry = dispatcher.registry
    claims: list[str] = []

    def failing_settings(current) -> None:
        raise RuntimeError("settings read failed")

    monkeypatch.setattr(registry, "apply_stored_settings", failing_settings)
    monkeypatch.setattr(registry, "claim_loaded_training", lambda current: claims.append(current.name))
    with pytest.raises(RuntimeError, match="settings read failed"):
        registry.reload("s")
    assert claims == [] and not registry.holds_training("s")

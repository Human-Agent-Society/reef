"""A scenario that runs no recipe of its own trains on training requests alone (RFC #2370): a recipe run's train
action files them, and the trainer makes a job of the samples that each request names."""

from __future__ import annotations

import asyncio
import threading

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.runtime_stubs import DeclaredFacts, RecordedJob, StubInferenceRuntime, live_objects
from tests.support.trajectory_uploads import TOKEN, UploadComponent, dispatcher_for, upload_trajectories

from reef.artifact.backend import DefaultStart
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.scenario.factory import request_component, with_samples_configs
from reef.control.trainers.training_slot import TrainingSlot
from reef.core.work.training_requests import request_failure
from reef.harness.adapters import get_adapter
from reef.protocol.base import ReefError
from reef.storage.scenario.store import ScenarioSettings
from reef.train.harness_backend.facts import HarnessFacts

AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def upload_to_set(client, dispatcher, scenario: str, *items: str) -> None:
    """Upload ``items`` to ``scenario`` and put them in its trajectory set ``pick``."""
    paths = {} if scenario == "s" else {"scenario": scenario, "base": f"/reef/namespaces/{scenario}/data"}
    assert (await upload_trajectories(client, AUTH, *items, **paths)).status == 201
    store = dispatcher.storage.sample_store(scenario, dispatcher.lifecycle.registry.get_or_create(scenario).store)
    store.data.update(store.owner, list(items), {"trajectory_sets": ["pick"]})


@pytest.mark.integration
def test_a_scenario_without_a_recipe_trains_the_samples_that_a_request_names(dispatcher_stack, tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime))
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1", "t2", "t3")).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("s")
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
def test_a_scenario_binds_a_deployment_that_trains_one_scenario_at_its_first_job(dispatcher_stack, tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime))
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            # Scenarios that train nothing do not bind the deployment's training: a process holds any number.
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1")).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            first = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=body)
            assert first.status == 200, await first.text()
            async with asyncio.timeout(20):
                while not batches:
                    await asyncio.sleep(0.02)
            # The first job bound this deployment's one training to s; another scenario's request is refused.
            await upload_to_set(client, dispatcher, "other", "t2")
            other = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "other"}, json=body)
            assert other.status == 400 and "already bound to scenario 's'" in await other.text()

    asyncio.run(run())


@pytest.mark.integration
def test_a_refused_first_request_leaves_the_training_unbound(dispatcher_stack, tmp_path) -> None:
    batches: list[RecordedJob] = []
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_stack.enter_context(
        dispatcher_for(tmp_path, Recipe(), live=live_objects(UploadComponent(batches, DefaultStart()), runtime))
    )

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            empty = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "no-such-set"}]}
            refused = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=empty)
            assert refused.status == 400
            # s submitted no job, so it holds nothing: other's request queues, and its job binds the training.
            assert (
                await upload_trajectories(client, AUTH, "t1", scenario="other", base="/reef/namespaces/other/data")
            ).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("other")
            store = dispatcher.storage.sample_store("other", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {**empty, "sets": [{"name": "pick"}]}
            accepted = await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "other"}, json=body)
            assert accepted.status == 200, await accepted.text()
            async with asyncio.timeout(20):
                while not batches:
                    await asyncio.sleep(0.02)

    asyncio.run(run())


@pytest.mark.integration
def test_a_scenario_that_trained_binds_the_training_again_when_it_loads_after_a_restart(
    dispatcher_stack, tmp_path
) -> None:
    batches: list[RecordedJob] = []
    factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def open_dispatcher():
        runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
        live = live_objects(UploadComponent(batches, DefaultStart()), runtime)
        return dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe(), factory, live=live))

    async def train_s(dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (await upload_trajectories(client, AUTH, "t1")).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("s")
            store = dispatcher.storage.sample_store("s", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            assert (
                await client.post("/reef/train", headers={**AUTH, "x-reef-scenario": "s"}, json=body)
            ).status == 200
            await upload_to_set(client, dispatcher, "other", "t2")
            # The test's queue is in memory, so wait until the job's start is in the scenario's durable commits:
            # the job reached the training component, and no commit waits.
            async with asyncio.timeout(20):
                trainer = dispatcher.lifecycle.registry.get_or_create("s").trainer
                while not (batches and trainer.has_trained and not trainer.has_pending_commit):
                    await asyncio.sleep(0.02)

    async def other_after_restart(dispatcher) -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            # s loads first and binds the training again, as its job ended before the restart.
            assert dispatcher.lifecycle.registry.get_or_create("s") is not None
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
    assert request_component(Recipe(), live, ScenarioSettings()) == "weights"
    assert (
        request_component(Recipe().with_samples_config({"max_artifact_lag": 3}), live, ScenarioSettings()) == "weights"
    )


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


@pytest.mark.unit
def test_an_explicitly_mounted_record_only_recipe_keeps_its_own_trainer() -> None:
    live = live_objects(UploadComponent([], DefaultStart()), StubInferenceRuntime())
    explicit = ScenarioSettings(recipe={"implementation": "recipe", "pipeline": {}})
    assert request_component(Recipe(), live, explicit) is None


@pytest.mark.unit
def test_one_of_two_scenarios_that_bind_at_the_same_time_holds_the_training() -> None:
    component = UploadComponent([], DefaultStart())
    slot = TrainingSlot(StubInferenceRuntime(shared_by_training_scenarios=False), component.facts.name)
    both_ready = threading.Barrier(2)
    bound: list[str] = []
    refused: list[str] = []

    def bind(scenario: str) -> None:
        both_ready.wait(5)
        try:
            slot.bind(scenario, component, 0)
        except ReefError:
            refused.append(scenario)
        else:
            bound.append(scenario)

    threads = [threading.Thread(target=bind, args=(name,)) for name in ("s", "other")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert len(bound) == 1 and len(refused) == 1
    # The holder binds again; deleting it frees the training for the other scenario.
    slot.bind(bound[0], component, 0)
    slot.release(bound[0])
    slot.bind(refused[0], component, 0)


@pytest.mark.integration
def test_a_queued_request_whose_job_meets_another_scenarios_training_fails_with_that_error(tmp_path) -> None:
    batches: list[RecordedJob] = []
    component = UploadComponent(batches, DefaultStart())
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(component, runtime))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (
                await upload_trajectories(client, AUTH, "t1", scenario="other", base="/reef/namespaces/other/data")
            ).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("other")
            store = dispatcher.storage.sample_store("other", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            with dispatcher.lifecycle.local_workers.cycle_lock("other"):
                # The scenario's worker waits for its cycle: the request queues, then s binds the training before
                # the request's job reaches the component.
                item = dispatcher.records.accept_request("other", body)
                dispatcher.lifecycle.registry.training_slot.bind("s", component, 0)

            def failure() -> str | None:
                stored = dispatcher.lifecycle.registry.get_or_create("other").training_requests.get(item.id)
                return None if stored is None else request_failure(stored)

            async with asyncio.timeout(20):
                while failure() is None:
                    await asyncio.sleep(0.02)
            assert "training is already bound to scenario 's'" in str(failure())
            assert batches == []

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_job_prepared_before_its_scenario_was_deleted_binds_nothing(tmp_path) -> None:
    component = UploadComponent([], DefaultStart())
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(component, runtime))
    try:
        job_loop = dispatcher.lifecycle.registry.get_or_create("s").trainer.job_loop_required()
        dispatcher.lifecycle.delete_scenario("s")
        # The deleted scenario's submission comes after the delete: it binds nothing, and other trains.
        job_loop.bind_training()
        dispatcher.lifecycle.registry.get_or_create("other").trainer.job_loop_required().bind_training()
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_reload_keeps_the_binding_and_a_replayed_request_returns_its_item(tmp_path) -> None:
    batches: list[RecordedJob] = []
    component = UploadComponent(batches, DefaultStart())
    runtime = StubInferenceRuntime(shared_by_training_scenarios=False)
    dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(component, runtime))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            for name in ("s", "other"):
                assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": name})).status in (200, 201)
            assert (
                await upload_trajectories(client, AUTH, "t1", scenario="other", base="/reef/namespaces/other/data")
            ).status == 201
            current = dispatcher.lifecycle.registry.get_or_create("other")
            store = dispatcher.storage.sample_store("other", current.store)
            store.data.update(store.owner, ["t1"], {"trajectory_sets": ["pick"]})
            body = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
            with dispatcher.lifecycle.local_workers.cycle_lock("other"):
                item = dispatcher.records.accept_request("other", body, request_id="r1")
                dispatcher.lifecycle.registry.get_or_create("s").trainer.job_loop_required().bind_training()
                # The request queued before s bound the training: its replay returns the queued item.
                assert dispatcher.records.accept_request("other", body, request_id="r1").id == item.id
                dispatcher.lifecycle.registry.reload("s")
                # The reloaded s keeps its binding: a new request of other is refused.
                with pytest.raises(ReefError, match="already bound to scenario 's'"):
                    dispatcher.records.accept_request("other", body, request_id="r2")

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()

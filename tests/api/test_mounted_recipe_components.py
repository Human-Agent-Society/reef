"""A mounted recipe trains one component of a scenario that trained both, and goes on with the stores of that component.
These tests end with the recipe classes."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient
from tests.support.component_deployment import (
    AUTH,
    HARNESS_REQUEST,
    Deployment,
    job_state,
    settled,
    starts,
    train,
    trained_counts,
)
from tests.support.component_recipes import WeightsRecipe, harness_recipe, two_trainer_recipe
from tests.support.fixed_recipe import FixedRecipe
from tests.support.recipe_stages import job_sized_stages

from reef.artifact.sources import DirectorySource
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoop
from reef.core.training_jobs import JobStatus
from reef.core.training_request import TrainingRequest
from reef.core.work.training_requests import request_failure
from reef.samples.base import NoSamples
from reef.storage.data.training_job import TrainingJob
from reef.train.jobs.sft import SFTJobData
from reef.train.jobs.traces import TraceJobData


@pytest.mark.integration
@pytest.mark.parametrize("mounted", ["harness", "weights", "both"])
def test_a_mounted_recipe_goes_on_with_the_stores_of_its_component(tmp_path: Path, mounted: str) -> None:
    deployment = Deployment(tmp_path)

    async def train_both(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        await train(client, **HARNESS_REQUEST)
        current = await settled(dispatcher, 2)
        assert trained_counts(current) == {"": 1, "harness": 1}

    deployment.run(train_both)
    harness = harness_recipe(job_sized_stages(PipelineSpec(NoSamples, TraceJobData)), training_mode="manual")
    weights = WeightsRecipe(
        pipeline_stages=job_sized_stages(PipelineSpec(NoSamples, SFTJobData)), training_mode="manual"
    )
    both = two_trainer_recipe(weights=weights, harness=harness, training_mode="manual")
    deployment.recipes = FixedRecipe({"harness": harness, "weights": weights, "both": both}[mounted])
    component = "weights" if mounted == "weights" else "harness"
    key = "" if component == "weights" else "harness"
    request = {"component": component}

    async def go_on(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert len(current.trainers) == (2 if mounted == "both" else 1)
        before = job_state(current, component)
        assert before.finished_jobs == 1 and before.last_job is not None
        consumed = {identifier for record in current.store.history() for identifier in record.consumed_ids}
        assert current.store.training_state.consumed_record_ids(key) <= consumed
        assert current.trainer_for(component).consumed_among(sorted(consumed))
        await train(client, **request)
        current = await settled(dispatcher, 3)
        assert trained_counts(current) == {"": 1, "harness": 1, key: 2}

    deployment.run(go_on)

    async def restarted(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert job_state(current, component).finished_jobs == 2
        assert trained_counts(current) == {"": 1, "harness": 1, key: 2}

    deployment.run(restarted)
    deployment.recipes = None

    async def unmounted(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        finished = {name: job_state(current, name).finished_jobs for name in ("weights", "harness")}
        assert finished == {"weights": 1, "harness": 1, component: 2}
        await train(client)
        await train(client, **HARNESS_REQUEST)
        current = await settled(dispatcher, 5)
        assert trained_counts(current) == {"": 2, "harness": 2, key: 3}

    deployment.run(unmounted)


class OneRecipe(RecipeLoader):
    """Loads ``recipe`` for every mounted recipe."""

    def __init__(self, recipe: Recipe) -> None:
        self.recipe = recipe

    def load(self, recipe: Mapping[str, object]) -> Recipe:
        return self.recipe


class HeldHarness:
    """The harness jobs of ``deployment``, which run until ``finish``. While ``submitting`` is clear, the trainer's
    submission waits before the job goes to the backend's queue."""

    def __init__(self, deployment: Deployment, monkeypatch: pytest.MonkeyPatch) -> None:
        self.component = deployment.harness
        self.entered = threading.Event()
        self.submitting = threading.Event()
        self.submitting.set()
        self.running: list[TrainingJob] = []
        monkeypatch.setattr(self.component, "submit", self.submit)
        submit_job = JobLoop.submit

        def held(loop: JobLoop, *args: object, **values: object) -> object:
            self.entered.set()
            assert self.submitting.wait(20)
            return submit_job(loop, *args, **values)

        monkeypatch.setattr(JobLoop, "submit", held)

    def submit(self, job: TrainingJob) -> None:
        if job.job_id not in self.component.statuses:
            self.component.statuses[job.job_id] = JobStatus(job.job_id, "running")
            self.running.append(job)

    async def finish(self) -> None:
        """End the job once the backend runs it."""
        async with asyncio.timeout(20):
            while not self.running:
                await asyncio.sleep(0.02)
        (job,) = self.running
        self.component.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.component.train(job))


async def mount_weights(client: TestClient, dispatcher: Dispatcher) -> tuple[int, str]:
    """The answer to the mount of a recipe that trains the weights alone on ``s``."""
    stages = job_sized_stages(PipelineSpec(NoSamples, SFTJobData))
    return await mount(client, dispatcher, WeightsRecipe(pipeline_stages=stages, training_mode="manual"))


async def mount_harness(client: TestClient, dispatcher: Dispatcher) -> tuple[int, str]:
    """The answer to the mount of a recipe that trains the harness alone on ``s``."""
    stages = job_sized_stages(PipelineSpec(NoSamples, TraceJobData))
    return await mount(client, dispatcher, harness_recipe(stages, seeded=False, training_mode="manual"))


async def mount(client: TestClient, dispatcher: Dispatcher, recipe: Recipe) -> tuple[int, str]:
    """The answer to the mount of ``recipe`` on ``s``."""
    dispatcher.lifecycle.registry.factory.recipes = OneRecipe(recipe)
    body = {"recipe": {"implementation": "tests.support.component_recipes:WeightsRecipe"}}
    answer = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
    return answer.status, await answer.text()


@pytest.mark.integration
@pytest.mark.parametrize("state", ["submitting", "running", "unloaded"])
def test_a_recipe_that_would_leave_a_harness_job_alone_waits_for_its_end(
    tmp_path: Path, monkeypatch, state: str
) -> None:
    deployment = Deployment(tmp_path)
    held = HeldHarness(deployment, monkeypatch)
    if state == "submitting":
        held.submitting.clear()

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        registry = dispatcher.lifecycle.registry
        await train(client, **HARNESS_REQUEST)
        # A second request waits behind the job: a refused recipe must not fail it.
        waiting = await train(client, **{**HARNESS_REQUEST, "text": "second"})
        assert await asyncio.to_thread(held.entered.wait, 20)
        if state != "submitting":
            async with asyncio.timeout(20):
                while not job_state(registry.require("s"), "harness").jobs:
                    await asyncio.sleep(0.02)
        if state == "unloaded":
            with registry.lock_for("s"):
                registry.unload("s").close()
        writes: list[object] = []
        write_settings = dispatcher.storage.write_settings
        with monkeypatch.context() as patch:
            patch.setattr(
                dispatcher.storage,
                "write_settings",
                lambda name, settings: (writes.append(settings), write_settings(name, settings)),
            )
            status, text = await mount_weights(client, dispatcher)
        assert status == 409 and "training_job_running" in text and "harness" in text
        # Reef checks before it stores anything, so a stop of control cannot leave the refused recipe.
        assert writes == [] and dispatcher.storage.read_settings("s").recipe is None
        requests = registry.get_or_create("s").training_requests
        assert request_failure(requests.get(waiting["request_id"])) is None
        held.submitting.set()
        await held.finish()
        async with asyncio.timeout(20):
            while len(held.running) < 2:
                await asyncio.sleep(0.02)
        held.running.pop(0)
        await held.finish()
        await settled(dispatcher, 2)
        status, text = await mount_weights(client, dispatcher)
        assert status == 200, text
        assert [entry.component for entry in registry.require("s").trainers] == ["weights"]

    deployment.run(check)


@pytest.mark.integration
def test_a_recipe_that_keeps_the_harness_waits_for_a_submission_alone(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)
    held = HeldHarness(deployment, monkeypatch)
    held.submitting.clear()

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        registry = dispatcher.lifecycle.registry
        await train(client, **HARNESS_REQUEST)
        assert await asyncio.to_thread(held.entered.wait, 20)
        # The new instance would not know the job: its submission is not in the log yet.
        status, text = await mount_harness(client, dispatcher)
        assert status == 409 and "submitting" in text
        config = {"samples_config": {"harness": {"max_artifact_lag": 3}}}
        refused = await client.post("/reef/scenarios/s/update", headers=AUTH, json=config)
        assert refused.status == 409 and "submitting" in await refused.text()
        assert dispatcher.storage.read_settings("s").samples_config == {}
        held.submitting.set()
        async with asyncio.timeout(20):
            while not job_state(registry.require("s"), "harness").jobs:
                await asyncio.sleep(0.02)
        status, text = await mount_harness(client, dispatcher)
        assert status == 200, text
        await held.finish()
        await settled(dispatcher, 1)
        assert len(deployment.harness.jobs) == 1

    deployment.run(check)


@pytest.mark.integration
def test_a_harness_recipe_starts_from_the_selected_tree_when_the_root_cannot_train(tmp_path: Path) -> None:
    # The python adapter needs program/main.py, which the empty default tree does not have.
    deployment = Deployment(tmp_path, adapter="python")
    tree = tmp_path / "program-tree"
    (tree / "program").mkdir(parents=True)
    (tree / "program" / "main.py").write_text("print('hello')\n")
    staged = tmp_path / "staged"
    staged.mkdir()

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        registry = dispatcher.lifecycle.registry
        registry.get_or_create("s")
        status, text = await mount_harness(client, dispatcher)
        assert status == 400, text
        imported = dispatcher.artifacts.import_artifact(
            "s",
            DirectorySource(tree, source_version="", link=False),
            "harness",
            source={"uri": tree.as_uri(), "version": ""},
            directory=staged,
        )
        dispatcher.artifacts.train_from("s", imported.artifact_id, "harness")
        start = job_state(registry.require("s"), "harness").start
        status, text = await mount_harness(client, dispatcher)
        assert status == 200, text
        assert start is not None and starts(dispatcher)["harness"] == imported.artifact_id
        await train(client, **HARNESS_REQUEST)
        await settled(dispatcher, 1)

    deployment.run(check)


@pytest.mark.integration
def test_a_refused_recipe_leaves_the_trainers_of_the_scenario_at_work(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        registry = dispatcher.lifecycle.registry
        current = registry.get_or_create("s")
        looked = threading.Event()
        next_commit = current.next_commit

        def look(component: str | None = None, *, automatic_jobs: bool = True) -> object:
            result = next_commit(component, automatic_jobs=automatic_jobs)
            if component == "harness":
                looked.set()
            return result

        def fail(*args: object, **values: object) -> Scenario:
            # A request comes while the recipe loads, and the worker looks at it before the load fails.
            queued = TrainingRequest(text="now", session="", artifact_id="", id="now", component="harness")
            current.training_requests.file(queued)
            looked.clear()
            dispatcher.lifecycle.work.local_workers.wake(current)
            assert looked.wait(20)
            assert deployment.harness.jobs == []
            mounting.append(threading.get_ident())
            raise RecipeConfigError("the load fails")

        # Control's own rounds wake the workers too, but later: the refused mount wakes them itself.
        mounting: list[int] = []
        woken: list[int] = []
        workers = dispatcher.lifecycle.work.local_workers
        wake = workers.wake

        def record_wake(instance: Scenario) -> None:
            if mounting:
                woken.append(threading.get_ident())
            wake(instance)

        with monkeypatch.context() as patch:
            patch.setattr(workers, "wake", record_wake)
            patch.setattr(current, "next_commit", look)
            patch.setattr(registry.factory, "recover_scenario", fail)
            assert (await mount_weights(client, dispatcher))[0] == 400
            assert mounting[0] in woken
        await settled(dispatcher, 1)
        assert len(deployment.harness.jobs) == 1

    deployment.run(check)


@pytest.mark.integration
def test_the_trainers_go_on_when_the_old_settings_cannot_be_stored_again(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")

        def fail(*args: object) -> None:
            raise OSError("the storage is away")

        with monkeypatch.context() as patch:
            patch.setattr(dispatcher.storage, "write_settings", fail)
            assert (await mount_weights(client, dispatcher))[0] == 500
        assert dispatcher.lifecycle.registry.require("s") is current
        await train(client, **HARNESS_REQUEST)
        await settled(dispatcher, 1)

    deployment.run(check)


@pytest.mark.integration
def test_a_running_job_of_the_only_component_refuses_a_recipe_that_trains_nothing(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)
    held = HeldHarness(deployment, monkeypatch)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        registry = dispatcher.lifecycle.registry
        await train(client, parameters={"objective": "reefine"})
        async with asyncio.timeout(20):
            while not registry.require("s").trainers[0].trainer.job_running:
                await asyncio.sleep(0.02)
        registry.factory.recipes = OneRecipe(Recipe())
        body = {"recipe": {"implementation": "reef.control.recipe.base:Recipe"}}
        for loaded in (True, False):
            if not loaded:
                with registry.lock_for("s"):
                    registry.unload("s").close()
            refused = await client.post("/reef/scenarios/s/update", headers=AUTH, json=body)
            assert refused.status == 409, await refused.text()
        registry.require("s")
        await held.finish()
        await settled(dispatcher, 1)

    deployment.run(check, "harness")

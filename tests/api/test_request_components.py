"""On a deployment that trains weights and evolves a harness, a scenario that mounts no recipe trains both components on
training requests, and each request reaches one of them (RFC #2370)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient
from tests.support.recipe_sources import tar_gz
from tests.support.round_scripts import TOKEN, bearer
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.trajectory_uploads import dispatcher_for, served, upload_trajectories

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario import factory
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.training_jobs import SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.harness.adapters import get_adapter
from reef.storage.data.training_job import TrainingJob
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.facts import HarnessFacts

AUTH = {"Authorization": f"Bearer {TOKEN}"}
SCENARIO = {**AUTH, "x-reef-scenario": "s"}
ROUND = "/reef/scenarios/s/rounds/v1"
REQUEST = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}
#: A method or an algorithm by its reference: either backend could have it.
REFERENCE = "tests.support.harness_jobs:IdleMethod"


type Check = Callable[[TestClient, Dispatcher], Awaitable[None]]


class KeptJobs(StubTrainingComponent):
    """A component that keeps each job that it ran in ``jobs``, saves one checkpoint for each, and reports metrics."""

    def __init__(self, checkpoints: Path, *, name: str = "stub") -> None:
        super().__init__(checkpoints, name=name, shares_scenarios=True)
        self.jobs: list[TrainingJob] = []

    def submit(self, job: TrainingJob) -> None:
        super().submit(job)
        self.statuses[job.job_id] = replace(self.statuses[job.job_id], metrics={"loss": 0.5})

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        self.jobs.append(job)
        return super().train(job)


class HarnessJobs(KeptJobs):
    """A harness component whose job ``n`` saves a tree with the rules ``job <n>``. The facts of its adapter check its
    starts."""

    def __init__(self, checkpoints: Path, adapter: str) -> None:
        super().__init__(checkpoints, name="harness")
        self.facts = HarnessFacts(get_adapter(adapter))

    def root_start(self, root: ScenarioRoot) -> str:
        self.facts.check_root_start(root)
        return self.base_start

    def train(self, job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        self.jobs.append(job)
        tree = self.checkpoint_root / f"tree-{job.job_id}"
        tree.mkdir(parents=True)
        (tree / "rules.md").write_text(f"job {len(self.jobs)}\n")
        return (SavedCheckpoint(0, str(tree), str(tree)),)


class Deployment:
    """A deployment whose one weights component and one harness component keep their jobs: ``weights`` and
    ``harness``."""

    def __init__(self, tmp_path: Path, *, adapter: str = "pi") -> None:
        self.tmp_path = tmp_path
        self.weights = KeptJobs(tmp_path / "checkpoints")
        self.harness = HarnessJobs(tmp_path / "trees", adapter)
        self.sources = DirectorySources(tmp_path / "sources")
        self.repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")

    def live(self, *components: str) -> LiveObjects:
        """The live objects of the deployment, with the training backends of ``components`` alone."""
        return LiveObjects(
            runtime=StubInferenceRuntime(shared_by_training_scenarios=True),
            training=self.weights if "weights" in components else None,
            harness=self.harness if "harness" in components else None,
            recipe_sources=self.sources,
            recipe_api_url="http://reef.test",
        )

    def run(self, check: Check, *components: str) -> None:
        """Run ``check`` with a client of the deployment with the backends of ``components``, or both, until it
        returns. Each call is a new process of the deployment on the same stores. The scenario ``s`` exists, and its
        trajectory set ``pick`` holds ``t1``."""
        live = self.live(*(components or ("weights", "harness")))
        dispatcher = dispatcher_for(self.tmp_path, Recipe(), self.repository, live=live)
        dispatcher.lifecycle.round_loop.stop()

        async def with_scenario(client: TestClient) -> None:
            created = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
            assert created.status in (200, 201), await created.text()
            if created.status == 201:
                await add_to_set(client, dispatcher, "t1")
            await check(client, dispatcher)

        served(dispatcher, with_scenario, token=TOKEN)


async def add_to_set(client: TestClient, dispatcher: Dispatcher, *items: str) -> None:
    """Upload the trajectories ``items`` of ``s``, and put them in its trajectory set ``pick``."""
    assert (await upload_trajectories(client, AUTH, *items)).status == 201
    store = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
    store.data.update(store.owner, list(items), {"trajectory_sets": ["pick"]})


async def first_job(jobs: list[TrainingJob], other: list[TrainingJob]) -> TrainingJob:
    """The first job of ``jobs``; no job of ``other`` starts before it."""
    async with asyncio.timeout(20):
        while not jobs:
            assert other == [], "the other component got the job"
            await asyncio.sleep(0.02)
    return jobs[0]


async def start_run(client: TestClient, dispatcher: Dispatcher, sources: DirectorySources, target: str) -> str:
    """Start a run of a recipe directory with ``target`` over the routes, open its round 0, and return its ID."""
    manifest = f"schema: reef.recipe/1\nname: demo\nversion: '1'\ntarget: {target}\nsrc: {{entry: src/run.sh, timeout_sec: 60}}\n"
    data = tar_gz(
        {
            "recipe.yml": f"{manifest}permissions: {{actions: [train]}}\n".encode(),
            "environment/Dockerfile": b"FROM python:3.12-slim\n",
            "src/run.sh": b"#!/bin/bash\n",
        }
    )
    sources.put(source_digest(data), data)
    started = await client.post("/reef/scenarios/s/recipe-runs", headers=AUTH, json={"source": source_digest(data)})
    assert started.status == 201, await started.text()
    run_id = (await started.json())["run_id"]
    with dispatcher.lifecycle.access.locked("s") as current:
        scenario_recipe_rounds(current, run_id).open(0, 1, None, None)
    return run_id


@pytest.mark.integration
@pytest.mark.parametrize("target", ["harness", "weights"])
def test_the_train_action_of_a_round_trains_the_target_of_its_recipe(tmp_path: Path, target: str) -> None:
    deployment = Deployment(tmp_path)
    jobs = {"weights": deployment.weights.jobs, "harness": deployment.harness.jobs}
    (other,) = {"weights", "harness"} - {target}

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        run_id = await start_run(client, dispatcher, deployment.sources, target)
        body = {"key": "job", "sets": [{"name": "pick"}]}
        for _ in range(2):
            filed = await client.post(f"{ROUND}/train", headers=bearer(run_id, "src"), json=body)
            assert filed.status == 200, await filed.text()
        job = await first_job(jobs[target], jobs[other])
        assert job.component == target and job.request_id == (await filed.json())["request_id"]
        assert jobs[other] == [] and len(jobs[target]) == 1
        await settled(dispatcher, 1)
        progress = await (await client.get(f"{ROUND}/train/job", headers=bearer(run_id, "src"))).json()
        # The round reads the artifact of its target, and the run did not change what the other component starts from.
        assert (progress["state"], progress["artifact_id"]) == ("finished", starts(dispatcher)[target])

    deployment.run(check)


async def train(client: TestClient, expected: int = 200, **fields: object) -> dict:
    """The answer of ``POST /reef/train`` for ``REQUEST`` with ``fields`` over it, which has the status ``expected``."""
    answer = await client.post("/reef/train", headers=SCENARIO, json={**REQUEST, **fields})
    assert answer.status == expected, await answer.text()
    return await answer.json()


async def settled(dispatcher: Dispatcher, jobs: int) -> Scenario:
    """The scenario ``s`` once ``jobs`` of its jobs, all that it submitted, finished, and no request waits."""
    async with asyncio.timeout(20):
        while True:
            current = dispatcher.lifecycle.registry.require("s")
            committed = committed_jobs(current.store.history())
            outcomes = [job.outcome for job in committed.values()]
            if len(outcomes) >= jobs and None not in outcomes and current.pending_requests() == 0:
                assert outcomes == ["finished"] * jobs, committed
                return current
            await asyncio.sleep(0.02)


def scenario_status(dispatcher: Dispatcher) -> dict:
    """The status of ``s``."""
    return dispatcher.training_status.build()["scenarios"]["s"]


def starts(dispatcher: Dispatcher) -> dict[str, str]:
    """The training start of each component of ``s``."""
    artifacts = scenario_status(dispatcher)["artifacts"]
    return {component: artifact["training_start"] for component, artifact in artifacts.items()}


def lone_trainer(monkeypatch: pytest.MonkeyPatch, component: str) -> None:
    """Have a scenario without a recipe train ``component`` alone on requests, as Reef did on a deployment with both
    backends before each component had a trainer."""
    monkeypatch.setattr(factory, "request_components", lambda recipe, live, settings: (component,))


@pytest.mark.integration
def test_a_plain_request_trains_the_component_that_it_tells(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        # Without an objective, and with one that only the training backend has: weights, as before.
        await train(client)
        await train(client, parameters={"objective": "sft"})
        # The name of a harness method, and a method by reference with the component beside it.
        await train(client, parameters={"objective": "reefine"})
        named = {"parameters": {"objective": REFERENCE}, "component": "harness", "agent_record_id": "named"}
        await train(client, **named)
        await settled(dispatcher, 4)
        assert [job.parameters.get("objective") for job in deployment.weights.jobs] == [None, "sft"]
        assert [job.parameters.get("objective") for job in deployment.harness.jobs] == ["reefine", REFERENCE]
        assert "component" not in deployment.harness.jobs[0].parameters["request"]

        # A request that does not tell its component is refused, and names the field that tells it.
        for objective, message in ((REFERENCE, "give component"), ("no-such", "no backend of the scenario has")):
            refused = await train(client, 400, parameters={"objective": objective})
            assert message in str(refused)
        assert "trains no component 'other'" in str(await train(client, 400, component="other"))
        # An artifact as the start tells the component, and another component beside it is refused.
        tree = starts(dispatcher)["harness"]
        await train(client, train_from=tree, parameters={"objective": REFERENCE})
        assert "train_from names an artifact" in str(await train(client, 400, train_from=tree, component="weights"))
        await settled(dispatcher, 5)
        assert (len(deployment.weights.jobs), len(deployment.harness.jobs)) == (2, 3)

        # The status tells the trainers apart, and the harness history has the steps of the harness alone.
        status = scenario_status(dispatcher)
        assert set(status["components"]) == {"weights", "harness"}
        steps = dispatcher.lifecycle.registry.require("s").artifact_catalog.harness_rows()
        jobs = [row["metrics"]["training_job"]["backend"] for row in steps if (row.get("metrics") or {})]
        assert jobs and set(jobs) == {"harness"}

    deployment.run(check)


@pytest.mark.integration
@pytest.mark.parametrize("component", ["weights", "harness"])
def test_a_scenario_with_one_backend_gives_it_every_request(tmp_path: Path, component: str) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        # The reference tells no component, and the scenario has one trainer.
        await train(client, parameters={"objective": REFERENCE})
        await train(client, parameters={"objective": REFERENCE}, component=component)
        await settled(dispatcher, 2)
        jobs = deployment.weights.jobs if component == "weights" else deployment.harness.jobs
        assert len(jobs) == 2
        other = {"weights": "harness", "harness": "weights"}[component]
        assert "trains no component" in str(await train(client, 400, component=other))
        assert all(record.component is None for record in dispatcher.lifecycle.registry.require("s").store.history())

    deployment.run(check, component)


@pytest.mark.integration
def test_a_scenario_that_trained_weights_alone_goes_on_beside_its_harness(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)
    before: dict[str, object] = {}

    async def train_weights(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        current = await settled(dispatcher, 1)
        before["starts"] = starts(dispatcher)
        before["state"] = dict(current.trainer.state)
        before["commit"] = current.store.history()[-1].commit_number
        before["counts"] = current.store.training_state.train_counts(["t1"])

    with monkeypatch.context() as patch:
        lone_trainer(patch, "weights")
        deployment.run(train_weights)
    assert before["counts"] == {"t1": {"": 1}}

    async def go_on(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        # The weights trainer has the state, the start, the finished jobs and the train counts from before.
        assert dict(current.trainer_for("weights").state) == before["state"]
        assert starts(dispatcher)["weights"] == before["starts"]["weights"]
        status = scenario_status(dispatcher)
        assert status["finished_jobs"] == 1
        assert status["components"]["weights"]["last_training_commit"]["commit_number"] == before["commit"]
        assert status["components"]["harness"]["last_training_commit"] is None

        # A request that was queued before the component existed names none: weights trains it, as it would have.
        current.training_requests.file(
            TrainingRequest(text="queued", session="", artifact_id="", id="queued", samples=("t1",))
        )
        await train(client, parameters={"objective": "reefine"})
        current = await settled(dispatcher, 3)
        assert [job.request_id for job in deployment.weights.jobs][1:] == ["queued"]
        assert len(deployment.harness.jobs) == 1
        # The weights trainer keeps its key, so the counts of before and after are one number.
        assert current.store.training_state.train_counts(["t1"]) == {"t1": {"": 2, "harness": 1}}

    deployment.run(go_on)

    async def restarted(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        # Each trainer recovers from its own commits, and builds on its own newest artifact.
        for component in ("weights", "harness"):
            start = JobLoopState.from_dict(current.trainer_for(component).state).start
            jobs = deployment.weights if component == "weights" else deployment.harness
            assert start is not None and start.startswith(str(jobs.checkpoint_root)), (component, start)
        await train(client)
        await train(client, parameters={"objective": "reefine"})
        await settled(dispatcher, 5)
        # A weights commit between two harness jobs does not move the tree that the next one builds on.
        await train(client)
        current = await settled(dispatcher, 6)
        files = ScenarioArtifactFiles(
            name="s", store=current.store, repository=current.repository, components=current.components
        )
        assert files.head("harness").files["rules.md"] == "job 2\n"

    deployment.run(restarted)


@pytest.mark.integration
def test_a_scenario_that_trained_its_harness_alone_keeps_its_harness(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)

    async def train_harness(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client, parameters={"objective": "reefine"})
        await settled(dispatcher, 1)

    # An older harness recipe trained the scenario with one trainer, so its commits name no component.
    with monkeypatch.context() as patch:
        lone_trainer(patch, "harness")
        deployment.run(train_harness)

    async def go_on(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        harness = JobLoopState.from_dict(current.trainer_for("harness").state)
        weights = JobLoopState.from_dict(current.trainer_for("weights").state)
        assert (harness.finished_jobs, weights.finished_jobs) == (1, 0)
        assert harness.start.startswith(str(deployment.harness.checkpoint_root)) and weights.start.startswith(
            "snapshot:"
        )
        await train(client)
        await settled(dispatcher, 2)
        assert len(deployment.weights.jobs) == 1 and len(deployment.harness.jobs) == 1

    deployment.run(go_on)

    async def restarted(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        for component in ("weights", "harness"):
            assert JobLoopState.from_dict(current.trainer_for(component).state).finished_jobs == 1

    deployment.run(restarted)


@pytest.mark.integration
def test_a_default_tree_that_the_adapter_refuses_leaves_the_scenario_its_weights(tmp_path: Path) -> None:
    # The python adapter needs program/main.py, which the empty default tree does not have.
    deployment = Deployment(tmp_path, adapter="python")

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        await settled(dispatcher, 1)
        refused = await train(client, 400, parameters={"objective": "reefine"})
        assert "specify train_from" in str(refused)

    deployment.run(check)
    deployment.run(lambda client, dispatcher: settled(dispatcher, 1))


@pytest.mark.integration
def test_a_request_whose_component_is_gone_fails_and_holds_no_other(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        gone = TrainingRequest(text="old", session="", artifact_id="", id="gone", component="removed")
        current.training_requests.file(gone)
        filed = await train(client)
        current = await settled(dispatcher, 1)
        skipped = [record for record in current.store.history() if "gone" in record.consumed_ids]
        assert len(skipped) == 1 and "removed" in str(skipped[0].metrics)
        assert [job.request_id for job in deployment.weights.jobs] == [filed["request_id"]]

    deployment.run(check)


@pytest.mark.integration
def test_a_resend_is_the_same_request_whether_it_names_the_component_or_not(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        for fields in ({}, {"component": "weights"}, {}):
            await train(client, agent_record_id="one", **fields)
        await train(client, 409, agent_record_id="one", component="harness")
        await settled(dispatcher, 1)
        assert len(deployment.weights.jobs) == 1 and deployment.harness.jobs == []

    deployment.run(check)

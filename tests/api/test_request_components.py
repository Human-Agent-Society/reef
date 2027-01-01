"""On a deployment that trains weights and evolves a harness, a scenario that mounts no recipe trains both components on
training requests, and each request reaches one of them (RFC #2370)."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient

from reef.artifact.sources import DirectorySource
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario import factory
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.training_jobs import SavedCheckpoint
from reef.core.training_request import TrainingRequest
from reef.core.work.training_requests import request_failure, request_of
from reef.harness.tree.tree import HarnessTree
from reef.protocol.samples import TrajectorySample
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.component_deployment import (
    AUTH,
    HARNESS_REQUEST,
    Deployment,
    job_state,
    scenario_status,
    settled,
    starts,
    train,
    trained_counts,
)
from tests.support.recipe_sources import tar_gz
from tests.support.round_scripts import bearer
from tests.support.samples import store_older_samples

ROUND = "/reef/scenarios/s/rounds/v1"
#: The objective of a round's train action for each target.
OBJECTIVES = {"weights": "sft", "harness": "reefine"}
#: A method or an algorithm by its reference: either backend could have it.
REFERENCE = "tests.support.harness_jobs:IdleMethod"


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
            "recipe.yml": f"{manifest}permissions: {{actions: [train], objectives: [{OBJECTIVES[target]}]}}\n".encode(),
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
        body = {"key": "job", "sets": [{"name": "pick"}], "objective": OBJECTIVES[target]}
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


def harness_head(current: Scenario) -> dict[str, str]:
    """The files that the next harness job of ``current`` builds on, as a round of a recipe reads them."""
    return dict(
        ScenarioArtifactFiles(
            name="s",
            store=current.store,
            repository=current.repository,
            components=current.components,
            stores=current.commit_artifacts.stores,
        )
        .head("harness")
        .files
    )


def lone_trainer(monkeypatch: pytest.MonkeyPatch, component: str, *, older: bool = True) -> None:
    """Have a scenario without a recipe train ``component`` alone on requests, as Reef did on a deployment with both
    backends before each component had a trainer. With ``older``, the scenario also stores no ``TrainerStores``, as
    before."""
    monkeypatch.setattr(factory, "request_components", lambda live: (component,))
    if older:
        monkeypatch.setattr(SQLiteScenarioStorage, "keep_trainer_stores", lambda storage, name, stores: stores)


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
        assert harness_head(current)["rules.md"] == "job 2\n"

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
def test_a_request_whose_component_is_gone_fails_where_nothing_trains(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        monkeypatch.setattr(type(current.trainers[0].trainer), "trains", False)
        gone = TrainingRequest(text="old", session="", artifact_id="", id="gone", component="removed")
        item = current.training_requests.file(gone)
        current.refresh_requests()
        failure = request_failure(current.training_requests.get(item.id))
        assert failure == "the scenario does not train the component 'removed' any more"

    deployment.run(check)


@pytest.mark.integration
def test_a_resend_is_the_same_request_whether_it_names_the_component_or_not(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        for fields in ({}, {"component": "weights"}, {}):
            await train(client, agent_record_id="one", **fields)
        await train(client, 409, agent_record_id="one", component="harness")
        # Older requests named no component and carried no selection digest. Their owner still trains them.
        requests = dispatcher.lifecycle.registry.get_or_create("s").training_requests
        older = replace(request_of(requests.get("one")), id="older", component=None, selection_digest=None)
        requests.file(older)
        await train(client, agent_record_id="older", component="weights")
        await train(client, 409, agent_record_id="older", component="harness")
        await settled(dispatcher, 2)
        assert len(deployment.weights.jobs) == 2 and deployment.harness.jobs == []

    deployment.run(check)


@pytest.mark.integration
def test_a_time_with_one_trainer_leaves_the_other_one_its_stores(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)

    async def train_weights(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        assert trained_counts(await settled(dispatcher, 1)) == {"": 1}

    async def harness_alone(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert [entry.component for entry in current.trainers] == ["harness"]
        # The state of the weights trainer is not the harness trainer's.
        jobs = len(deployment.harness.jobs)
        assert job_state(current, "harness").finished_jobs == jobs
        # The scenario has one trainer, so a request needs no component, and it keeps the one that it gets.
        filed = await train(client, parameters={"objective": REFERENCE})
        current = await settled(dispatcher, 2 + jobs)
        assert deployment.harness.jobs[-1].request_id == filed["request_id"]
        assert trained_counts(current) == {"": 1, "harness": 1 + jobs}
        assert current.store.history()[-1].component == "harness"

    async def both(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert job_state(current, "weights").finished_jobs == 1
        assert job_state(current, "harness").finished_jobs == 2
        assert harness_head(current)["rules.md"] == "job 2\n"
        await train(client)
        assert trained_counts(await settled(dispatcher, 4)) == {"": 2, "harness": 2}

    deployment.run(train_weights)
    with monkeypatch.context() as patch:
        lone_trainer(patch, "harness", older=False)
        deployment.run(harness_alone)
        deployment.run(harness_alone)
    deployment.run(both)


@pytest.mark.integration
def test_a_deployment_that_lost_a_backend_refuses_the_scenario_and_changes_nothing(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def train_both(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        await train(client, **HARNESS_REQUEST)
        await settled(dispatcher, 2)

    async def refused(client: TestClient, dispatcher: Dispatcher) -> None:
        raise AssertionError("the scenario loaded")

    async def go_on(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert [job_state(current, name).finished_jobs for name in ("weights", "harness")] == [1, 1]
        await train(client)
        await train(client, **HARNESS_REQUEST)
        assert trained_counts(await settled(dispatcher, 4)) == {"": 2, "harness": 2}

    deployment.run(train_both)
    for component in ("harness", "weights"):
        with pytest.raises(AssertionError, match="a deployment that serves one component cannot reopen it"):
            deployment.run(refused, component)
    deployment.run(go_on)


@pytest.mark.integration
@pytest.mark.parametrize("older", [True, False], ids=["stored by an older release", "stored now"])
def test_a_harness_that_trained_first_keeps_the_unnamed_stores(tmp_path: Path, monkeypatch, older: bool) -> None:
    deployment = Deployment(tmp_path)
    tree = tmp_path / "tree"
    HarnessTree({"rules.md": "imported\n"}).write(tree)
    (tmp_path / "stored").mkdir()
    selected: list[str] = []

    async def select_start(client: TestClient, dispatcher: Dispatcher) -> None:
        imported = dispatcher.artifacts.import_artifact(
            "s",
            DirectorySource(tree, source_version="", link=False),
            "harness",
            source={"uri": tree.as_uri(), "version": ""},
            directory=tmp_path / "stored",
        ).artifact_id
        dispatcher.artifacts.train_from("s", imported, "harness")
        selected.append(imported)

    async def has_start(client: TestClient, dispatcher: Dispatcher) -> None:
        # No job ran yet: only the start tells what the harness trainer goes on from.
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert starts(dispatcher)["harness"] == selected[0]
        assert harness_head(current)["rules.md"] == "imported\n"

    async def first_harness_job(client: TestClient, dispatcher: Dispatcher) -> None:
        await has_start(client, dispatcher)
        assert trained_counts(await harness_trained(client, dispatcher, 1)) == {"": 1}

    async def both(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert (job_state(current, "harness").finished_jobs, job_state(current, "weights").finished_jobs) == (1, 0)
        assert harness_head(current)["rules.md"] == "job 1\n"
        await train(client, component="weights")
        assert trained_counts(await settled(dispatcher, 2)) == {"": 1, "weights": 1}

    async def harness_again(client: TestClient, dispatcher: Dispatcher) -> None:
        assert trained_counts(await harness_trained(client, dispatcher, 3)) == {"": 2, "weights": 1}

    with monkeypatch.context() as patch:
        lone_trainer(patch, "harness", older=older)
        deployment.run(select_start)
        deployment.run(has_start)
    # The start is the harness trainer's also beside a weights trainer.
    deployment.run(has_start)
    with monkeypatch.context() as patch:
        lone_trainer(patch, "harness", older=older)
        deployment.run(first_harness_job)
    deployment.run(both)
    with monkeypatch.context() as patch:
        lone_trainer(patch, "harness", older=older)
        deployment.run(harness_again)


async def harness_trained(client: TestClient, dispatcher: Dispatcher, jobs: int) -> Scenario:
    """The scenario after one more harness job, its job ``jobs`` of any trainer."""
    await train(client, **HARNESS_REQUEST)
    return await settled(dispatcher, jobs)


@pytest.mark.integration
def test_a_failed_request_does_not_hold_a_trainer_without_a_start(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path, adapter="python")

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        harness = current.trainer_for("harness")
        assert job_state(current, "harness").start is None
        gone = TrainingRequest(text="old", session="", artifact_id="", id="gone", component="harness")
        waiting = replace(gone, id="waiting")
        current.training_requests.file(gone)
        current.training_requests.mark_failed("gone", "the scenario does not train it")
        current.training_requests.file(waiting)
        async with asyncio.timeout(20):
            # A concurrent refresh may hold the failed request between take and finish.
            # Wait for the queue acknowledgement as well as the trainer's commit.
            while not harness.consumed_among(["gone"]) or not current.training_requests.get("gone").final:
                current.refresh_requests()
                dispatcher.lifecycle.work.local_workers.wake(current)
                await asyncio.sleep(0.02)
        current.refresh_requests()
        assert [request.id for request in current.training_requests.queued()] == ["waiting"]
        assert harness.consumed_among(["gone", "waiting"]) == {"gone"}
        assert job_state(current, "harness").start is None
        assert harness.job_data_ready() and not harness.job_slot_free()
        assert deployment.harness.jobs == []

    deployment.run(check)


@pytest.mark.integration
def test_an_older_control_refuses_the_job_state_of_a_trainer_beside_the_owner(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        await train(client)
        weights = (await settled(dispatcher, 1)).store.history()[-1]
        await train(client, **HARNESS_REQUEST)
        harness = (await settled(dispatcher, 2)).store.history()[-1]
        # An older release accepts these keys alone, and it restores the newest training commit whatever its component.
        assert set(weights.algorithm_state) == {"start", "jobs", "finished_jobs", "last_job"}
        assert set(harness.algorithm_state) == {"start", "jobs", "finished_jobs", "last_job", "component"}
        assert harness.algorithm_state["component"] == "harness"

    deployment.run(check)


@pytest.mark.integration
def test_a_waiting_request_does_not_keep_a_consumed_one_of_the_other_component(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)
    may_end = threading.Event()
    run_job = deployment.weights.train

    def held_job(job: TrainingJob) -> tuple[SavedCheckpoint, ...]:
        assert may_end.wait(30)
        return run_job(job)

    monkeypatch.setattr(deployment.weights, "train", held_job)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        requests = dispatcher.lifecycle.registry.get_or_create("s").training_requests
        try:
            # The job of the first request runs, so the second weights request waits for it.
            running = await train(client)
            waiting = await train(client)
            filed = [await train(client, **HARNESS_REQUEST) for _ in range(2)]
            async with asyncio.timeout(20):
                while not all(requests.get(each["request_id"]).final for each in (running, *filed)):
                    await asyncio.sleep(0.02)
            assert [request.id for request in requests.queued()] == [waiting["request_id"]]
        finally:
            may_end.set()
        await settled(dispatcher, 4)
        assert requests.get(waiting["request_id"]).final
        assert [job.request_id for job in deployment.weights.jobs] == [running["request_id"], waiting["request_id"]]

    deployment.run(check)


@pytest.mark.integration
@pytest.mark.parametrize("component", ["harness", "weights"])
def test_samples_of_an_unknown_trainer_go_to_no_trainer(tmp_path: Path, monkeypatch, component: str) -> None:
    deployment = Deployment(tmp_path)

    async def leave_samples(client: TestClient, dispatcher: Dispatcher) -> None:
        # The trainer of an older release made a sample from records, and no job trained it yet.
        store = dispatcher.lifecycle.registry.get_or_create("s").store
        samples = dispatcher.storage.sample_store("s", store)
        steps = [{"step_id": 1, "source": "agent", "message": "left"}]
        trajectory = {"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": steps}
        store_older_samples(samples, "", {"s.left": TrajectorySample(trajectory, None, ("r1",))}, group="group")

    with monkeypatch.context() as patch:
        lone_trainer(patch, "weights")
        deployment.run(leave_samples)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        current = dispatcher.lifecycle.registry.get_or_create("s")
        assert dispatcher.storage.read_trainer_stores("s") is None
        for entry in current.trainers:
            assert entry.key == entry.component
            samples = entry.trainer.samples
            assert samples.trainer == entry.key
            trained = [sample.sample_id for sample in samples.store.listing() if entry.trainer.job_data.trains(sample)]
            assert trained == ["t1"]
        jobs = len(committed_jobs(current.store.history()))
        await train(client, **(HARNESS_REQUEST if component == "harness" else {"component": "weights"}))
        assert trained_counts(await settled(dispatcher, jobs + 1)) == {component: jobs + 1}

    with monkeypatch.context() as patch:
        lone_trainer(patch, component, older=False)
        deployment.run(check)
    deployment.run(check)


@pytest.mark.integration
def test_a_deployment_that_serves_weights_always_has_their_trainer(tmp_path: Path, monkeypatch) -> None:
    deployment = Deployment(tmp_path)
    live = deployment.live("weights", "harness")
    # Control holds the facts of the weights backend, and no component: another process runs the jobs.
    monkeypatch.setattr(deployment, "live", lambda *components: replace(live, training=deployment.weights.facts))

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        trainers = dispatcher.lifecycle.registry.get_or_create("s").trainers
        assert [(entry.component, entry.key) for entry in trainers] == [("weights", ""), ("harness", "harness")]

    deployment.run(check)


@pytest.mark.integration
def test_a_training_request_chooses_no_nested_harness_settings(tmp_path: Path) -> None:
    deployment = Deployment(tmp_path)

    async def check(client: TestClient, dispatcher: Dispatcher) -> None:
        parameters = {"objective": "reefine", "harness": {"method": "reefine"}}
        refused = await train(client, 400, component="harness", parameters=parameters)
        assert "takes no parameters.harness" in str(refused)
        assert deployment.harness.jobs == []

    deployment.run(check)

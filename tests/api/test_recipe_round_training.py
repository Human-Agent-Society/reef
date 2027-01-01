"""The training of a recipe round (RFC #2370 §5) on tasks: ``train`` with a benchmark trains the scenario's train tasks
of it, and the scripts read the rewards of each task when the job ended."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient
from tests.support.harbor_tasks import task_for
from tests.support.round_scripts import TOKEN, bearer
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.trajectory_uploads import dispatcher_for, served

from reef.control.operations.recipe_rounds import ANSWERED_ROUNDS
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.training import TrainingProgress
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_jobs import JobStatus
from reef.protocol.samples import TaskSample
from reef.storage.data.training_job import TrainingJob

AUTH = {"Authorization": f"Bearer {TOKEN}"}
DATA = "/reef/namespaces/s/data"
HOLDS = "/reef/namespaces/s/scenarios/s/benchmarks"
ROUND = "/reef/scenarios/s/rounds/v1"
ROLLOUT = {"rollouts_per_task": 2}


class HeldComponent(StubTrainingComponent):
    """A training component whose jobs run until a test ends them in ``statuses``; ``tasks`` holds the task names of
    each job, in submission order."""

    def __init__(self) -> None:
        super().__init__(shares_scenarios=True)
        self.tasks: list[list[str]] = []

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.submitted.append(job)
        samples = job.data.read().samples
        assert all(isinstance(sample, TaskSample) for sample in samples)
        self.tasks.append([sample.metadata["task"]["name"] for sample in samples])
        self.statuses[job.job_id] = JobStatus(job.job_id, "running")


async def upload_tasks(client: TestClient, root: Path, benchmarks: list[str], *names: str) -> None:
    """Create the task items ``names``, which no scenario uses, as members of ``benchmarks``."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in names:
            tar.add(write_harbor_task(task_for(name, "record-1", 9000), root), arcname=name)
    created = await client.post(
        f"{DATA}/tasks",
        headers={**AUTH, "Content-Type": "application/gzip"},
        params={"metadata": json.dumps({"benchmarks": benchmarks})},
        data=buffer.getvalue(),
    )
    assert created.status == 201, await created.text()


async def training_in_state(client: TestClient, headers: dict[str, str], key: str, state: str) -> dict:
    """The answer of the training ``key`` once it is in ``state``."""
    async with asyncio.timeout(20):
        while True:
            answer = await client.get(f"{ROUND}/train/{key}", headers=headers)
            assert answer.status == 200, await answer.text()
            progress = await answer.json()
            if progress["state"] == state:
                return progress
            assert progress["state"] in ("queued", "running") and progress["metrics"] is None, progress
            await asyncio.sleep(0.05)


async def running_job(client: TestClient, component: HeldComponent, headers: dict[str, str], key: str) -> str:
    """The ID of the job of the training ``key`` once it runs in ``component``."""
    job_id = (await training_in_state(client, headers, key, "running"))["job_id"]
    async with asyncio.timeout(20):
        while job_id not in component.statuses:
            await asyncio.sleep(0.05)
    return job_id


@pytest.mark.integration
def test_a_round_trains_the_train_tasks_of_a_benchmark_and_reads_their_rewards(tmp_path: Path) -> None:
    component = HeldComponent()
    runtime = StubInferenceRuntime(shared_by_training_scenarios=True)
    dispatcher = dispatcher_for(tmp_path, live=live_objects(component, runtime))
    dispatcher.lifecycle.round_loop.stop()

    async def check(client: TestClient) -> None:
        assert (await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})).status in (200, 201)
        await upload_tasks(client, tmp_path / "tasks", ["coding"], "task-a", "task-b")
        await upload_tasks(client, tmp_path / "tasks", ["other"], "task-c")
        await upload_tasks(client, tmp_path / "tasks", ["held-out"], "task-d")
        for benchmark, split in (("coding", "train"), ("other", "train"), ("held-out", "eval")):
            held = await client.put(f"{HOLDS}/{benchmark}", headers=AUTH, json={"split": split})
            assert held.status == 200, await held.text()
        artifacts = await (await client.get("/reef/scenarios/s/artifacts", headers=AUTH)).json()
        target = next(row["component"] for row in artifacts["artifacts"] if row["active"])
        with dispatcher.lifecycle.access.locked("s") as scenario:
            started = scenario_recipe_runs(scenario).start(
                "0" * 64, target, {}, actions=("train",), objectives=("sft",)
            )
            scenario_recipe_rounds(scenario, started.run_id).open(0, 1, None, None)
        src, tests = bearer(started.run_id, "src"), bearer(started.run_id, "tests")

        train = {
            "key": "tasks-0",
            "sets": [{"benchmark": "coding"}],
            "parameters": {"objective": "sft", "rollout": ROLLOUT},
        }
        for key, benchmark in (("eval-0", "held-out"), ("none-0", "unknown")):
            refused = await client.post(
                f"{ROUND}/train", headers=src, json={**train, "key": key, "sets": [{"benchmark": benchmark}]}
            )
            assert refused.status == 400 and "no training samples" in await refused.text()
        filed = await client.post(f"{ROUND}/train", headers=src, json=train)
        assert filed.status == 200, await filed.text()
        job_id = await running_job(client, component, src, "tasks-0")
        assert (await training_in_state(client, src, "tasks-0", "running"))["metrics"] is None
        assert component.tasks == [["task-a", "task-b"]]
        assert component.submitted[0].parameters["rollout"] == ROLLOUT

        # The scripts read the numbers, the texts and the rewards of the job, and not its other lists and objects.
        reported = {
            "rollout_rewards": {"task-a": [1.0, 0.0], "task-b": []},
            "scored_share": 0.5,
            "skipped": "every group is constant",
            "rollout_tokens": {"task-a": [{"response_tokens": 3, "trained_tokens": 3}] * 2},
            "advantages": [0.5, -0.5],
        }
        read = {name: reported[name] for name in ("rollout_rewards", "scored_share", "skipped")}
        component.statuses[job_id] = JobStatus(job_id, "finished", metrics=reported)
        finished = await training_in_state(client, src, "tasks-0", "finished")
        assert (finished["metrics"], finished["error"]) == (read, None)

        # A failed job has the metrics that it reported, and a later job leaves those of the first one.
        assert (await client.post(f"{ROUND}/train", headers=src, json={**train, "key": "tasks-1"})).status == 200
        job_id = await running_job(client, component, src, "tasks-1")
        rewards = {"rollout_rewards": {"task-a": [1.0], "task-b": []}}
        component.statuses[job_id] = JobStatus(job_id, "failed", metrics=rewards, error="too many rollouts failed")
        failed = await training_in_state(client, src, "tasks-1", "failed")
        assert (failed["metrics"], failed["error"]) == (rewards, "too many rollouts failed")
        # The tests script reads the same answers.
        assert await training_in_state(client, tests, "tasks-0", "finished") == finished
        assert await training_in_state(client, tests, "tasks-1", "failed") == failed

        # A person reads in the run why the training failed for which the next round waits.
        assert (await client.post(f"{ROUND}/resume", headers=tests, json={"done": "tasks-1"})).status == 200
        run_path = f"/reef/scenarios/s/recipe-runs/{started.run_id}"
        (waiting,) = (await (await client.get(run_path, headers=AUTH)).json())["rounds"]
        assert (waiting["round"], waiting["stage"], waiting["decision"]) == (0, "tests", None)
        assert waiting["training"] == failed
        # The answer holds the newest rounds alone, each with its own decision.
        with dispatcher.lifecycle.access.locked("s") as scenario:
            rounds = scenario_recipe_rounds(scenario, started.run_id)
            for number in range(ANSWERED_ROUNDS + 1):
                if number:
                    rounds.open(number, 1, None, None)
                rounds.write_summary(RoundSummary(number, "kept", reason=f"round {number}"))
                if number < ANSWERED_ROUNDS:
                    rounds.advance(rounds.current(), "decided")
        answered = (await (await client.get(run_path, headers=AUTH)).json())["rounds"]
        assert [item["round"] for item in answered] == list(range(1, ANSWERED_ROUNDS + 1))
        assert answered[-2]["decision"]["reason"] == "round 19"
        # Control stored the summary of the newest round, and did not mark the round decided yet.
        assert (answered[-1]["stage"], answered[-1]["decision"]) == ("src", None)
        assert all(item["training"] is None for item in answered)

    served(dispatcher, check, token=TOKEN)


@pytest.mark.property
def test_a_training_has_metrics_exactly_when_its_job_ended() -> None:
    from itertools import product

    for state, job, error, metrics in product(
        ("queued", "running", "finished", "failed"), (None, "job"), (None, "refused"), (None, {})
    ):
        ended = state in ("finished", "failed")
        if (error is not None) != (state == "failed"):
            with pytest.raises(ValueError, match="error"):
                TrainingProgress("r", state, job, error=error, metrics=metrics)
        elif (metrics is not None) != (ended and job is not None):
            with pytest.raises(ValueError, match="metrics"):
                TrainingProgress("r", state, job, error=error, metrics=metrics)
        else:
            progress = TrainingProgress("r", state, job, error=error, metrics=metrics)
            assert progress.ended == ended
            assert progress.document() == {
                "request_id": "r",
                "state": state,
                "job_id": job,
                "artifact_id": None,
                "error": error,
                "metrics": metrics,
            }

"""A mounted recipe takes the train tasks that its jobs class trains, and refuses them otherwise. These tests end with
the recipe classes."""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode

import pytest
from aiohttp.test_utils import TestClient
from tests.support.harbor_tasks import task_for
from tests.support.harness_jobs import IdleMethod
from tests.support.harness_recipes import (
    configured_live,
    evolution_config,
    harness_dispatcher,
    harness_recipe,
    mode_mount,
)
from tests.support.trajectory_uploads import TOKEN, served

from reef.control.recipe.base import Recipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.recipe.stages import PipelineSettings
from reef.core.plugins import PluginReference
from reef.core.tasks.harbor import write_harbor_task
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.train.jobs.base import Jobs

AUTH = {"Authorization": f"Bearer {TOKEN}"}


GZIP = {**AUTH, "Content-Type": "application/gzip"}


class TaskReadingJobData(Jobs):
    accepts_imported_tasks = True

    @classmethod
    def from_config(cls, config, *, context, samples, environ):
        return cls(context, None, None)

    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


class RecordOnlyJobData(TaskReadingJobData):
    accepts_imported_tasks = False


def task_recipe(jobs: type[Jobs] = TaskReadingJobData) -> Recipe:
    """A recipe that trains nothing, whose jobs class is ``jobs``."""
    return Recipe(
        pipeline_stages=PipelineSettings(samples=PluginReference(NoSamples, {}), jobs=PluginReference(jobs, {}))
    )


def tasks_url(split: str | None = "train", scenario: str = "s", **metadata: object) -> str:
    """The task create route of owner ``s``, with the metadata that uses the tasks in ``split`` of ``scenario``."""
    if split is not None:
        metadata = {"scenarios": {scenario: split}, **metadata}
    return f"/reef/namespaces/s/data/tasks?{urlencode({'metadata': json.dumps(metadata)})}"


async def create_scenario(client: TestClient) -> None:
    response = await client.post("/reef/scenarios", headers=AUTH, json={"name": "s"})
    assert response.status in (200, 201), await response.text()


def archive(root: Path, *names: str, port: int = 9000) -> bytes:
    """A tar.gz of one Harbor task directory for each name."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for offset, name in enumerate(names):
            tar.add(write_harbor_task(task_for(name, "record-1", port + offset), root / str(port)), arcname=name)
    return buffer.getvalue()


def test_a_train_use_needs_a_mounted_recipe_that_reads_imported_tasks_or_no_mounted_recipe(tmp_path: Path) -> None:
    _, live = harness_recipe(tmp_path, IdleMethod())
    dispatcher = harness_dispatcher(tmp_path, task_recipe(RecordOnlyJobData), live)
    benchmarks = "/reef/namespaces/s/scenarios/s/benchmarks"

    async def check(client: TestClient) -> None:
        await create_scenario(client)
        stored = await client.post(tasks_url(None, benchmarks=["practice"]), headers=GZIP, data=archive(tmp_path, "p"))
        assert stored.status == 201, await stored.text()

        # The harness scenario mounts no recipe: the scripts of a recipe run use the tasks, and nothing trains.
        held = await client.put(f"{benchmarks}/practice", headers=AUTH, json={"split": "train"})
        assert held.status == 200, await held.text()
        direct = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "t"))
        assert direct.status == 201, await direct.text()
        samples = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
        assert [task.sample_id for task in samples.imported_tasks(split="train")] == ["p", "t"]
        current = dispatcher.lifecycle.registry.require("s")
        assert not any(each.trainer.trains for each in current.trainers)
        assert dispatcher.coordination.work_queue.items(JOBS_QUEUE, scenario="s") == ()

        dispatcher.settings.set_recipe("s", mode_mount("manual"))
        for refused in (
            await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "u")),
            await client.put(f"{benchmarks}/practice", headers=AUTH, json={"split": "train"}),
        ):
            assert refused.status == 400
            assert "does not train on imported tasks" in await refused.text()
        assert dispatcher.data.store.read("s", "u") is None
        # Artifact evaluations run the eval split, so it takes tasks whatever the recipe trains on.
        evaluated = await client.post(tasks_url("eval"), headers=GZIP, data=archive(tmp_path, "u"))
        assert evaluated.status == 201

    served(dispatcher, check)


OFFLINE_STAGE = {"pipeline": {"jobs": {"module": "reef.train.jobs.traces:TrainTaskJobData"}}}


@pytest.mark.parametrize(
    ("pipeline", "published"),
    [(OFFLINE_STAGE, ["task-a"]), ({}, [])],
    ids=["offline-runs", "traces-only"],
)
def test_a_harness_scenario_takes_a_train_upload_when_its_stage_trains_imported_tasks(
    tmp_path: Path, pipeline: dict, published: list[str]
) -> None:
    """Only the offline stage trains imported tasks, so only it takes a train upload when the scenario mounts the
    recipe, even when the evaluation reads the imported eval split. An eval upload is open to every recipe, because an evaluation runs it.
    """
    evaluation = {"tasks": [], "imported_tasks": True}
    config = {**evolution_config(evaluation=evaluation, state_dir=str(tmp_path / "state")), **pipeline}
    # In manual mode no train task starts a step while the test runs.
    recipe = load_recipe(HarnessEvolutionRecipe, config, {})
    dispatcher = harness_dispatcher(tmp_path, replace(recipe, training_mode="manual"), configured_live(recipe))

    async def check(client: TestClient) -> None:
        await create_scenario(client)
        dispatcher.settings.set_recipe("s", mode_mount("manual"))
        response = await client.post(tasks_url("train"), headers=GZIP, data=archive(tmp_path, "task-a"))
        assert response.status == (201 if published else 400), await response.text()
        held_out = archive(tmp_path, "held-out", port=9100)
        assert (await client.post(tasks_url("eval"), headers=GZIP, data=held_out)).status == 201
        samples = dispatcher.storage.sample_store("s", dispatcher.lifecycle.registry.get_or_create("s").store)
        assert [task.sample_id for task in samples.imported_tasks(split="train")] == published
        assert [task.sample_id for task in samples.imported_tasks(split="eval")] == ["held-out"]

    served(dispatcher, check)

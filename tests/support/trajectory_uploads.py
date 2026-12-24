"""A recipe that trains uploaded trajectories, and a dispatcher and request bodies for its upload tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from aiohttp import ClientResponse
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.runtime_stubs import (
    RecordedJob,
    RecordingComponent,
    StubInferenceRuntime,
    job_sized_stages,
    live_objects,
)

from reef.artifact.backend import ArtifactBackend, DefaultStart
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.artifact.sources import ArtifactSources
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.data_transfer import ArchiveWriters
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSpec
from reef.control.scenario.live_objects import LiveObjects
from reef.data.worker import DataWorker
from reef.deploy.server.startup import data_jobs
from reef.protocol.training.job_data import JobData
from reef.samples.base import NoSamples
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.jobs.base import Jobs

TOKEN = "upload-test-token"
HEADERS = {"x-reef-scenario": "s", "Authorization": f"Bearer {TOKEN}"}


def atif(text: str) -> dict[str, Any]:
    return {
        "schema_version": "ATIF-v1.4",
        "session_id": text,
        "agent": {"name": "fixture", "version": "1"},
        "steps": [{"step_id": 1, "source": "user", "message": text}],
    }


#: The data route of the owner of scenario ``s``, which is ``s`` itself.
DATA = "/reef/namespaces/s/data"


def trajectory_lines(*item_ids: str) -> bytes:
    """A JSON Lines upload body: the ATIF document of each ID, whose ``session_id`` is the ID."""
    return "".join(json.dumps(atif(item_id)) + "\n" for item_id in item_ids).encode()


def trajectory_metadata(scenario: str | None = "s") -> dict[str, Any]:
    """The metadata of a trajectory upload, used by ``scenario`` when it is given."""
    return {"kind": "trajectory", "scenarios": {} if scenario is None else {scenario: "train"}}


async def upload_trajectories(
    client: TestClient,
    headers: Mapping[str, str],
    *item_ids: str,
    scenario: str | None = "s",
    base: str = DATA,
    lines: bytes | None = None,
) -> ClientResponse:
    """Upload a trajectory item for each ID (or the JSON Lines ``lines``) to the data route ``base``."""
    return await client.post(
        f"{base}/trajectories",
        headers={**headers, "Content-Type": "application/x-ndjson"},
        params={"metadata": json.dumps(trajectory_metadata(scenario))},
        data=trajectory_lines(*item_ids) if lines is None else lines,
    )


class UploadJobData(Jobs):
    accepts_trajectories = True

    def make_job_data(self, samples, data_id):
        return JobData(data_id, samples)


class RecordOnlyJobData(UploadJobData):
    accepts_trajectories = False


class RenderingSamples(NoSamples):
    """Renders an uploaded trajectory by marking it, and refuses one whose session is ``bad``."""

    def uploaded_sample(self, trajectory):
        if trajectory.trajectory["session_id"] == "bad":
            raise ValueError("it has no agent step")
        return trajectory.with_training(tokens=[1, 2], loss_mask=[1], rollout_log_probs=[])


@dataclass(frozen=True, kw_only=True)
class UploadRecipe(WeightTrainingRecipe):
    """A weight recipe whose stages are ``task_stage`` and ``batch_stage``, with two samples in a job.

    ``dispatcher_for`` gives its scenarios an ``UploadComponent``: the jobs go into ``batches``, and a new scenario
    starts from ``start``.
    """

    batch_stage: type[Jobs] = UploadJobData
    task_stage: type[NoSamples] = NoSamples
    batches: list[RecordedJob] = field(default_factory=list)
    #: The content of a new scenario's root snapshot.
    start: DefaultStart = field(default_factory=DefaultStart)

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            # An uploaded trajectory is one sample, so two uploads make one job's data.
            stages = job_sized_stages(PipelineSpec(self.task_stage, self.batch_stage), job_samples=2)
            object.__setattr__(self, "pipeline_stages", stages)
        super().__post_init__()

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(NoSamples, UploadJobData)


class UploadComponent(RecordingComponent):
    """A recording component whose facts start a new scenario from ``start``."""

    def __init__(self, batches: list[RecordedJob], start: DefaultStart) -> None:
        super().__init__(batches)
        self.start = start

    def stub_default_start(self) -> DefaultStart:
        return self.start


def upload_live(batches: list[RecordedJob] | None = None, start: DefaultStart | None = None) -> LiveObjects:
    """A deployment that trains weights: an ``UploadComponent`` whose jobs go into ``batches`` and whose new scenarios
    start from ``start``, and a stub runtime that several training scenarios share."""
    component = UploadComponent([] if batches is None else batches, start or DefaultStart())
    return live_objects(component, StubInferenceRuntime(shared_by_training_scenarios=True))


def dispatcher_for(
    tmp_path: Path,
    recipe: Recipe | None = None,
    factory: ArtifactBackend | None = None,
    live: LiveObjects | None = None,
    *,
    keeps_history: bool = True,
) -> Dispatcher:
    """A dispatcher with a data store, as deployment assembly builds it; the scenario storage owns the task files.
    ``live`` holds the runtime and the job components; the dispatcher gets it with the data store. ``upload_live``
    makes one that trains on requests. The default is no object, or that of an ``UploadRecipe``. Without ``recipe``,
    a scenario runs no recipe, and a job starts from a training request.

    ``factory`` defaults to an in-memory repository under ``tmp_path``; a test that restarts passes its own. Without
    ``keeps_history``, the scenario storage is in memory, and keeps no commit history.
    """
    if live is None and isinstance(recipe, UploadRecipe):
        live = upload_live(recipe.batches, recipe.start)
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data = SQLiteDataStore(tmp_path / "data", task_files)
    coordination = memory_coordination()
    storage = SQLiteScenarioStorage(tmp_path / "records" if keeps_history else None, task_files=task_files, data=data)
    dispatcher = assemble_dispatcher(
        factory or InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(data_store=data) if live is None else replace(live, data_store=data),
        scenario_storage=storage,
        coordination=coordination,
        recipes=None if recipe is None else FixedRecipe(recipe),
    ).start()
    # The data service runs the data jobs, as assembly runs it.
    dispatcher.workers.add(
        DataWorker(
            dispatcher.coordination.work_queue,
            data_jobs(dispatcher, ArtifactSources.from_setting(()), ArchiveWriters()),
            worker_id="data-test",
        )
    )
    return dispatcher


def served(dispatcher: Dispatcher, check: Callable[[TestClient], Awaitable[None]], *, token: str = TOKEN) -> None:
    """Run ``check`` with a client of the service of ``dispatcher``, which takes ``token``, and then close
    ``dispatcher``."""

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=token))) as client:
            await check(client)

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()

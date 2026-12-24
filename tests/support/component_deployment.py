"""A deployment that trains weights and evolves a harness, whose components keep their jobs, and the requests and reads of
its scenario ``s``."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path

from aiohttp.test_utils import TestClient
from tests.support.round_scripts import TOKEN
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent
from tests.support.trajectory_uploads import dispatcher_for, served, upload_trajectories

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.sources import DirectorySources
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer_types import committed_jobs
from reef.core.training_jobs import SavedCheckpoint
from reef.harness.adapters import get_adapter
from reef.storage.data.training_job import TrainingJob
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.facts import HarnessFacts


AUTH = {"Authorization": f"Bearer {TOKEN}"}


SCENARIO = {**AUTH, "x-reef-scenario": "s"}


REQUEST = {"text": "train", "session": "", "artifact_id": "", "sets": [{"name": "pick"}]}


#: The fields of a request that trains the harness.
HARNESS_REQUEST = {"parameters": {"objective": "reefine"}, "component": "harness"}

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
        #: The older recipes of ``s``, None in a test of behavior that stays.
        self.recipes: RecipeLoader | None = None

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
        dispatcher = dispatcher_for(self.tmp_path, self.repository, live, recipes=self.recipes)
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


def trained_counts(current: Scenario) -> dict[str, int]:
    """How many times each trainer of ``current`` trained ``t1``, by the trainer's key."""
    return dict(current.store.training_state.train_counts(["t1"])["t1"])


def job_state(current: Scenario, component: str) -> JobLoopState:
    """The job state of the trainer of ``component``."""
    return JobLoopState.from_dict(current.trainer_for(component).state)

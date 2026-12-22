"""The recipe directory of continual environments in rounds: its script as a process, a generation service over HTTP, a
lab that gives each check its score, and a trainer whose jobs a test ends."""

from __future__ import annotations


import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from aiohttp import web
from reef_client.recipe import ScriptState
from tests.recipes.continual_envs.support import SCENARIO, MemoryGenerationService
from tests.support.artifact_evaluations import ArtifactRuntime
from tests.support.runtime_stubs import StubTrainingComponent, live_objects
from tests.support.served_app import Served
from tests.support.trajectory_uploads import dispatcher_for

from recipes.beta.continual_envs.generation_service import GenerationRefusedError, GenerationRun
from recipes.beta.continual_envs.recipe.src.progress import ProgressStore
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_loop import RoundLoop
from reef.control.recipe.round_store import ScenarioRounds, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.round_training import train_action_progress
from reef.control.recipe.round_worker import RoundTrialWorker, round_routes_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.errors import CommitPendingError
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.training_jobs import JobStatus
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.deploy.recipe_cli import pack_recipe_directory
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.protocol.records import AgentRecord
from reef.storage.data.local_tasks import task_directory_digest
from reef.storage.data.training_job import TrainingJob

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "beta" / "continual_envs" / "recipe"
TOKEN = "service-token"
ACCESS_TOKEN = "rft_1"
#: Runs the script ``argv[1]``. The file ``argv[4]`` counts down the calls ``argv[2]`` of a round route that starts
#: with ``argv[3]``, over the attempts of a run: the script stops with an error right after the call that brings it
#: to 0.
STOPPED_SCRIPT = """\
import runpy, sys
from pathlib import Path
from reef_client.recipe import Reef

script, method, prefix, counter = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
send = Reef.request

def request(self, called, path, body=None):
    answer = send(self, called, path, body)
    if called == method and path.startswith(prefix):
        left = int(counter.read_text()) - 1
        counter.write_text(str(left))
        if left == 0:
            raise SystemExit("stopped after " + path)
    return answer

Reef.request = request
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"""


class StoredState(ScriptState):
    """The state of ``src`` in ``rounds``, without HTTP. Reef's limit of one value applies."""

    def __init__(self, rounds: ScenarioRounds) -> None:
        self.rounds = rounds

    def get(self, key: str, default: Any = None) -> Any:
        value = self.rounds.read_state("state", key)
        return default if value is None else value

    def set(self, key: str, value: Any) -> None:
        self.rounds.write_state("state", key, value)

    def delete(self, key: str) -> None:
        self.rounds.write_state("state", key, None)


class Platform:
    """The generation API of a Reef Platform on a port of this host, over the runs of ``service``.

    ``answers`` maps the last part of a call's path, or the item of an archive, to an answer that the API gives in its
    place: a status, or a text with status 200. A test changes it while the API runs. Each task's archive comes from a signed address, which gets
    no access token.
    """

    def __init__(self, service: MemoryGenerationService) -> None:
        self.service = service
        self.answers: dict[str, int | str] = {}
        self.signed_with_token = False
        app = web.Application()
        app.router.add_route("*", "/api/v1/generation/{path:.*}", self.generation)
        app.router.add_get("/downloads/{run}/{item}", self.signed)
        self.served = Served(app)
        self.url = f"http://127.0.0.1:{self.served.port}"

    async def generation(self, request: web.Request) -> web.Response:
        if request.headers.get("Authorization") != f"Bearer {ACCESS_TOKEN}":
            return web.Response(status=401)
        parts = request.match_info["path"].split("/")
        name = "archive" if "archive" in parts else "run" if len(parts) == 2 else parts[-1]
        answer = self.answers.get(name, self.answers.get(parts[4]) if name == "archive" else None)
        if isinstance(answer, int):
            return web.Response(status=answer, text="the test says so")
        if answer is not None:
            return web.Response(text=answer)
        if name == "runs":
            return await self.start(await request.json())
        run_id = parts[1]
        if name == "run":
            return web.json_response(run_json(await self.service.run(run_id)))
        if name == "cancel":
            await self.service.cancel(run_id)
            return web.json_response({})
        if name == "publications":
            tasks = await self.service.published_tasks(run_id, request.query["stage"])
            rows = []
            for task in tasks:
                with tempfile.TemporaryDirectory() as scratch:
                    digest = task_directory_digest(await self.service.download_task(task, Path(scratch))).hexdigest()
                rows.append(
                    {
                        "run_id": run_id,
                        "stage": task.stage,
                        "item_id": task.item_id,
                        "name": task.name,
                        "digest": digest,
                    }
                )
            return web.json_response({"publications": rows, "next": None})
        raise web.HTTPFound(f"/downloads/{run_id}/{parts[4]}")

    async def start(self, body: dict[str, Any]) -> web.Response:
        try:
            run = await self.service.start(**{"targets": {}, **body})
        except GenerationRefusedError as exc:
            return web.Response(status=exc.status, text=str(exc))
        if self.answers.pop("lost start", None):
            return web.Response(status=503)
        return web.json_response(run_json(run), status=202)

    async def signed(self, request: web.Request) -> web.Response:
        self.signed_with_token |= "Authorization" in request.headers
        run_id, item = request.match_info["run"], request.match_info["item"]
        (task,) = [task for task in await self.service.published_tasks(run_id, "tasks") if task.item_id == item]
        buffer = io.BytesIO()
        with tempfile.TemporaryDirectory() as scratch, tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            tar.add(await self.service.download_task(task, Path(scratch)), arcname=task.name)
        return web.Response(body=buffer.getvalue())


def run_json(run: GenerationRun) -> dict[str, Any]:
    stages = [{"name": "tasks", "kept": run.progress}]
    return {"id": run.run_id, "state": run.state, "error": run.error or None, "created_at": 1.0, "stages": stages}


class CheckLab(TaskLab):
    """Gives each check its score: ``scores`` maps ``(agent, task name)`` to a score, or None for a sandbox that never
    starts. Without an entry, a task is sound: the oracle scores 1 and nop 0. ``checks`` holds each check that ran."""

    def __init__(self, scores: Mapping[tuple[str, str], float | None] | None = None) -> None:
        self.scores = dict(scores or {})
        self.checks: list[tuple[str, str]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        check = (str(agent["name"]), task_name(task_path.name))
        self.checks.append(check)
        score = self.scores.get(check, 1.0 if check[0] == "oracle" else 0.0)
        if score is None:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        return RolloutRow(rewards={"reward": score})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def task_name(item_id: str) -> str:
    """The name of the task that a round registered as ``item_id``: the ID begins with a digest."""
    return item_id.split("-", 1)[1]


class HeldComponent(StubTrainingComponent):
    """A training component whose task jobs run until a test ends them."""

    def __init__(self, checkpoint_root: Path) -> None:
        super().__init__(checkpoint_root, shares_scenarios=True)
        self.tasks: list[list[str]] = []

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """Take every task job."""

    def submit(self, job: TrainingJob) -> None:
        if job.job_id in self.statuses:
            return
        self.tasks.append([sample.metadata["task"]["name"] for sample in job.data.read().samples])
        self.submitted.append(job)
        self.statuses[job.job_id] = JobStatus(job.job_id, "running")

    def end(self, rewards: Mapping[str, Sequence[float]], *, error: str | None = None) -> None:
        """End the last job: ``rewards`` maps the name of each task to the rewards of its rollouts."""
        job = self.submitted[-1]
        found = {task: list(rewards[task_name(task)]) for task in self.tasks[-1] if task_name(task) in rewards}
        saved = () if error is not None else self.train(job)
        state = "finished" if error is None else "failed"
        self.statuses[job.job_id] = JobStatus(
            job.job_id, state, saved, metrics={"rollout_rewards": found}, error=error
        )


class Rounds:
    """A run of the recipe directory on the scenario of the traffic, whose rounds a test steps.

    ``platform`` is the generation service, ``lab`` checks the tasks, and ``component`` trains them. ``step`` runs one
    attempt of the round that is due.
    """

    def __init__(self, tmp_path: Path, service: MemoryGenerationService, lab: CheckLab, **config: Any) -> None:
        self.platform = Platform(service)
        self.lab = lab
        self.work = tmp_path
        #: The call after which an attempt stops, and the attempts that stopped (``stop_after``).
        self.stop_call: list[str] = []
        self.stops = 0
        self.component = HeldComponent(tmp_path / "checkpoints")
        self.dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(self.component, ArtifactRuntime()))
        self.dispatcher.lifecycle.round_loop.stop()
        evaluations = assemble_evaluations(self.dispatcher)
        self.dispatcher.workers.add(
            EvaluationRolloutWorker(
                self.dispatcher.coordination.work_queue,
                LocalCandidateEndpoints(self.dispatcher.lifecycle.candidates),
                worker_id="evaluation-test",
                lab=lab,
            )
        )
        self.served = Served(create_app(self.dispatcher, tokens=TOKEN, evaluations=evaluations))
        current = self.dispatcher.lifecycle.registry.get_or_create(SCENARIO)
        assert current is not None
        data = pack_recipe_directory(RECIPE)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        manifest = read_recipe_manifest(RECIPE)
        self.config = {
            **manifest.config,
            "service_url": self.platform.url,
            "spec": "terminal-failures",
            "generator": "tw-ours",
            **config,
        }
        target = next(row["component"] for row in current.artifact_catalog.artifacts() if row["active"])
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as locked:
            self.run = scenario_recipe_runs(locked).start(
                source_digest(data),
                target,
                self.config,
                actions=manifest.permissions.actions,
                objectives=manifest.permissions.objectives,
            )
        self.loop = RoundLoop(
            self.dispatcher.lifecycle.registry,
            self.dispatcher.coordination.work_queue,
            sources,
            self.dispatcher.serving,
        )

    def close(self) -> None:
        self.platform.served.close()
        self.served.close()
        self.dispatcher.close()

    def stop_after(self, method: str, prefix: str, count: int = 1) -> None:
        """Stop an attempt with an error, as a container that is killed does, right after the call number ``count``
        from now on of ``method`` on a round route that starts with ``prefix``."""
        counter = self.work / "calls-left"
        counter.write_text(str(count))
        self.stop_call = [method, prefix, str(counter)]

    def step(self) -> subprocess.CompletedProcess[str]:
        """Let what the last round waits for in time pass, then run one attempt of the round and decide it."""
        self.settle()
        self.pass_time()
        self.loop.step_scenario(SCENARIO)
        item = self.dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert item is not None, f"no round is due: {self.resume()}"
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.work / "round.json"
        context = RoundTrialWorker.context(read_recipe_manifest(RECIPE), work)
        round_file.write_text(json.dumps(context.document(for_tests=False)))
        credential = RoundCredential(SCENARIO, work.run_id, work.round, work.attempt, "src", work.expires_at)
        environ = {
            **os.environ,
            "GENERATION_ACCESS_TOKEN": ACCESS_TOKEN,
            "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{self.served.port}", SCENARIO),
            "REEF_RECIPE_TOKEN": str(round_token_for(TOKEN, credential)),
            "REEF_ROUND_FILE": str(round_file),
        }
        script = str(RECIPE / "src" / "run.py")
        command = [sys.executable, *(["-c", STOPPED_SCRIPT] if self.stop_call else []), script, *self.stop_call]
        finished = subprocess.run(command, env=environ, capture_output=True, text=True, timeout=120)
        error = None if finished.returncode == 0 else f"src exited {finished.returncode}: {finished.stderr[-2000:]}"
        self.dispatcher.coordination.work_queue.finish(
            RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(error).to_json(), claim=item
        )
        if "stopped after" in finished.stderr:
            self.stops += 1
        else:
            assert finished.returncode == 0, finished.stderr
        deadline = time.monotonic() + 30
        while True:
            try:
                self.loop.step_scenario(SCENARIO)
                return finished
            except CommitPendingError:
                # The loop decides the round again at its next step.
                assert time.monotonic() < deadline, "a training result still waits for its commit"
                time.sleep(0.05)

    def settle(self) -> None:
        """Wait until every evaluation ended and each filed job runs in the component."""
        deadline = time.monotonic() + 30
        while True:
            with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
                stored = current.store.evaluations.newest()
            job = self.progress().get("job")
            if all(entry.finished_at is not None for entry in stored) and (
                job is None or not job["filed"] or len(self.component.submitted) == job["number"] + 1
            ):
                return
            assert time.monotonic() < deadline, "the evaluations or the job did not settle"
            time.sleep(0.05)

    def end_job(self, rewards: Mapping[str, Sequence[float]], *, error: str | None = None) -> None:
        """End the job that runs (``HeldComponent.end``), and wait until control committed its end."""
        self.settle()
        job = self.progress()["job"]
        self.component.end(rewards, error=error)
        deadline = time.monotonic() + 30
        while True:
            with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
                training = train_action_progress(
                    current, self.dispatcher.coordination.work_queue, self.run.run_id, f"job-{job['number']}"
                )
            if training is not None and training.ended:
                return
            assert time.monotonic() < deadline, "control did not commit the end of the job"
            time.sleep(0.05)

    def pass_time(self) -> None:
        """Let the time pass at which the next round opens."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            rounds = scenario_recipe_rounds(current, self.run.run_id)
            record = rounds.current()
            if record is not None and record.resume is not None and record.resume.at is not None:
                rounds.write(replace(record, resume=replace(record.resume, at=1.0)))

    def resume(self) -> dict[str, Any] | None:
        """The condition of the next round."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            record = scenario_recipe_rounds(current, self.run.run_id).current()
        return None if record is None or record.resume is None else record.resume.document()

    def progress(self) -> dict[str, Any]:
        """The progress that the script saved, or an empty object before its first save."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            return ProgressStore(StoredState(scenario_recipe_rounds(current, self.run.run_id))).load()

    def change_progress(self, **values: Any) -> None:
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            store = ProgressStore(StoredState(scenario_recipe_rounds(current, self.run.run_id)))
            store.save({**store.load(), **values})

    def state_keys(self, prefix: str) -> list[str]:
        """The keys of the script's state that start with ``prefix``."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            keys = scenario_recipe_rounds(current, self.run.run_id).state_keys("state")
        return [key for key in keys if key.startswith(prefix)]

    def forget_records(self) -> None:
        """Remove every record of the scenario, as retention does."""
        store = self.dispatcher.data.require_store()
        for item in store.query(SCENARIO, kind="record", content=False):
            assert store.delete(SCENARIO, item.item_id)

    def accepted(self) -> list[str]:
        """The names of the tasks in the pool, in the order in which they came."""
        return [task_name(task) for task in self.progress().get("pool", {"tasks": {}})["tasks"]]

    def queue(self) -> list[str]:
        """The names of the tasks that wait for a job, in order."""
        return [task_name(task) for task in self.progress()["pool"]["queue"]]

    def job(self) -> list[str] | None:
        """The names of the tasks of the job that runs, in the order of the queue."""
        job = self.progress().get("job")
        return None if job is None else [task_name(task) for task in job["tasks"]]

    def serving(self) -> str:
        return self.dispatcher.lifecycle.registry.require(SCENARIO).serving_artifact_id()

    def accept(self, *records: AgentRecord) -> None:
        for record in records:
            self.dispatcher.records.accept_record(record)


__all__ = ["ACCESS_TOKEN", "RECIPE", "CheckLab", "Platform", "ProgressStore", "Rounds", "StoredState", "task_name"]

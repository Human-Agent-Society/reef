"""The recipe directory of AutoEnvScaling in rounds: its script as a process against a Reef app that holds the seeds, a
lab that gives each check its score, and a trainer whose jobs a test ends."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from tests.support.artifact_evaluations import ArtifactRuntime
from tests.support.runtime_stubs import StubTrainingComponent, live_objects
from tests.support.served_app import Served
from tests.support.task_service_stubs import DOCUMENT
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_loop import RoundLoop
from reef.control.recipe.round_store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.round_training import round_request_id, train_action_progress
from reef.control.recipe.round_worker import RoundTrialWorker, round_routes_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.core.errors import CommitPendingError
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.tasks.harbor import HarborTask, write_harbor_task
from reef.core.training_jobs import JobStatus
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.deploy.recipe_cli import pack_recipe_directory
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.execution.workers import QueueWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.storage.data.items import NewItem
from reef.storage.data.training_job import TrainingJob

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "beta" / "autoenvscaling" / "recipe"
SCENARIO = "s"
SEEDS = "tmax-seeds"
TOKEN = "service-token"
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


class ScoringLab(TaskLab):
    """Gives each check its score: ``scores`` maps ``(agent, seed)`` to a score, or None for a sandbox that never
    starts. Without an entry, a seed is as TMax converts one: its solution does nothing, and scores 0. ``checks`` holds
    each check that ran. A check waits while ``is_open`` is clear, as while the script of a round runs: no evaluation ends
    in the round that starts it."""

    def __init__(self, scores: Mapping[tuple[str, str], float | None] | None = None) -> None:
        self.scores = dict(scores or {})
        self.checks: list[tuple[str, str]] = []
        self.is_open = threading.Event()
        self.is_open.set()

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        while not self.is_open.is_set():
            await asyncio.sleep(0.01)
        check = (str(agent["name"]), task_path.name)
        self.checks.append(check)
        score = self.scores.get(check, 0.0)
        if score is None:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        return RolloutRow(rewards={"reward": score})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


#: The keys that a round with variants gets.
CLAUDE_TOKEN = "sk-ant-oat01-reef-test-token-7f3a91"
E2B_KEY = "e2b_reef-test-key-55c1"
STAND_IN = Path(__file__).parent / "stand_in"


class Designers:
    """The stand-in of E2B and of Claude Code (``stand_in/``) in the directory ``home``. ``agent`` is the script that
    each Claude Code runs."""

    def __init__(self, home: Path, agent: str) -> None:
        self.home = home
        self.programs = home / "bin"
        self.programs.mkdir(parents=True)
        python = shlex.quote(sys.executable)
        for name, text in {
            "python3": f'exec {python} -E "$@"',
            "setsid": 'exec "$@"',
            "bwrap": 'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"',
            "claude": f'exec {python} -E {shlex.quote(str(self.programs / "claude.py"))} "$@"',
        }.items():
            (self.programs / name).write_text(f"#!/bin/sh\n{text}\n")
            (self.programs / name).chmod(0o755)
        (self.programs / "claude.py").write_text((STAND_IN / "claude.py").read_text())
        (self.programs / "agent.py").write_text(agent)
        (self.programs / "document.json").write_text(json.dumps(DOCUMENT))
        (home / "template").touch()
        self.set(failures={}, stops=[])

    def set(self, **files: object) -> None:
        for name, value in files.items():
            (self.home / f"{name}.json").write_text(json.dumps(value))

    @property
    def environ(self) -> dict[str, str]:
        """The variables of a round that has the two secrets and finds the stand-in as ``e2b``."""
        path = os.pathsep.join([str(STAND_IN), os.environ.get("PYTHONPATH", "")])
        return {
            "REEF_TEST_E2B": str(self.home),
            "CLAUDE_CODE_OAUTH_TOKEN": CLAUDE_TOKEN,
            "E2B_API_KEY": E2B_KEY,
            "PYTHONPATH": path,
        }

    def events(self) -> list[str]:
        """The calls to E2B that changed something, in order."""
        path = self.home / "events.txt"
        return path.read_text().split() if path.exists() else []

    def roots(self) -> list[Path]:
        """The directory of each run, in the order of their numbers."""
        found = [(path.parent, json.loads(path.read_text())) for path in self.home.glob("sandboxes/*/create.json")]
        return [path / "root" for path, made in sorted(found, key=lambda pair: str(pair[1]["metadata"]["reef_run"]))]

    def printed(self) -> str:
        """What the agents' check commands printed."""
        path = self.programs / "checks.txt"
        return path.read_text() if path.exists() else ""

    def settle(self) -> None:
        """Wait until each run that goes on asked for a check, ended, or waits for the test (``hold``)."""
        deadline = time.monotonic() + 30
        for root in self.roots():
            while (root / "started").exists() and not (root.parent / "killed").exists():
                requests = {path.name.split(".")[0] for path in root.glob("checks/*.request.json")}
                answers = {path.name.split(".")[0] for path in root.glob("answers/*.json")}
                if (root / "end.json").exists() or requests - answers or (root / "workspace" / "hold").exists():
                    break
                assert time.monotonic() < deadline, (root / "stderr.txt").read_text()
                time.sleep(0.02)


class HeldComponent(StubTrainingComponent):
    """A training component whose task jobs run until a test ends them. ``tasks`` holds the seeds of each job."""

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
        """End the last job: ``rewards`` maps its seeds to the rewards of their rollouts."""
        job = self.submitted[-1]
        found = {task: list(rewards[task]) for task in self.tasks[-1] if task in rewards}
        saved = () if error is not None else self.train(job)
        state = "finished" if error is None else "failed"
        self.statuses[job.job_id] = JobStatus(
            job.job_id, state, saved, metrics={"rollout_rewards": found}, error=error
        )


class Rounds:
    """A run of the recipe directory ``recipe`` on a scenario that holds ``seed_tasks`` in ``train``, whose rounds a test
    steps.

    ``lab`` checks the seeds, and ``component`` trains them. ``step`` runs one attempt of the round that is due.
    ``designers`` writes the variants, and is None for a run without them. ``output`` is what every attempt printed.
    """

    def __init__(
        self,
        tmp_path: Path,
        seed_tasks: Sequence[HarborTask],
        lab: ScoringLab,
        recipe: Path = RECIPE,
        designers: Designers | None = None,
        **config: Any,
    ) -> None:
        self.lab = lab
        self.designers = designers
        self.output = ""
        self.work = tmp_path
        self.recipe = recipe
        #: The call after which an attempt stops, and the attempts that stopped (``stop_after``).
        self.stop_call: list[str] = []
        self.stops = 0
        self.component = HeldComponent(tmp_path / "checkpoints")
        self.runtime = ArtifactRuntime()
        self.dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(self.component, self.runtime))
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
        for worker in self.dispatcher.workers.snapshot():
            if isinstance(worker, QueueWorker):
                # A test ends many jobs and evaluations, and a deployment looks at each once in half a second.
                worker.poll_seconds = 0.02
        self.served = Served(create_app(self.dispatcher, tokens=TOKEN, evaluations=evaluations))
        current = self.dispatcher.lifecycle.registry.get_or_create(SCENARIO)
        assert current is not None
        self.store = self.dispatcher.data.require_store()
        self.add_seeds(seed_tasks)
        self.store.holds.hold(SCENARIO, SCENARIO, "benchmark", SEEDS, "train")
        data = pack_recipe_directory(recipe)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        manifest = read_recipe_manifest(recipe)
        target = next(row["component"] for row in current.artifact_catalog.artifacts() if row["active"])
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as locked:
            self.run = scenario_recipe_runs(locked).start(
                source_digest(data),
                target,
                {**manifest.config, "seeds": SEEDS, **config},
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
        self.served.close()
        self.dispatcher.close()

    def add_seeds(self, seeds: Sequence[HarborTask]) -> None:
        """Store ``seeds`` as an upload does: each is an item of the benchmark, with its name as the ID."""
        with tempfile.TemporaryDirectory(dir=self.work) as written:
            items = [
                NewItem(seed.name, write_harbor_task(seed, Path(written)), {"kind": "task", "benchmarks": [SEEDS]})
                for seed in seeds
            ]
            if items:
                self.store.create(SCENARIO, items)

    def hold_out(self, *seeds: str) -> None:
        """Hold ``seeds`` out for evaluation too, as a person can at any time."""
        self.store.join_set(SCENARIO, "benchmark", "held-out", list(seeds))
        self.store.holds.hold(SCENARIO, SCENARIO, "benchmark", "held-out", "eval")

    def stop_after(self, method: str, prefix: str, count: int = 1) -> None:
        """Stop an attempt with an error, as a container that is killed does, right after the call number ``count``
        from now on of ``method`` on a round route that starts with ``prefix``."""
        counter = self.work / "calls-left"
        counter.write_text(str(count))
        self.stop_call = [method, prefix, str(counter)]

    def step(self, *, is_failing: bool = False) -> subprocess.CompletedProcess[str]:
        """Let what the last round waits for in time pass, then run one attempt of the round and decide it. The attempt
        fails only when ``is_failing``, or when it stops (``stop_after``)."""
        self.settle()
        if self.designers is not None:
            self.designers.settle()
        self.pass_time()
        self.step_loop()
        item = self.dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert item is not None, f"no round is due: {self.resume()}"
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.work / "round.json"
        context = RoundTrialWorker.context(read_recipe_manifest(self.recipe), work)
        round_file.write_text(json.dumps(context.document(for_tests=False)))
        credential = RoundCredential(SCENARIO, work.run_id, work.round, work.attempt, "src", work.expires_at)
        environ = {
            **os.environ,
            "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{self.served.port}", SCENARIO),
            "REEF_RECIPE_TOKEN": str(round_token_for(TOKEN, credential)),
            "REEF_ROUND_FILE": str(round_file),
            **({} if self.designers is None else self.designers.environ),
        }
        script = str(self.recipe / "src" / "run.py")
        command = [sys.executable, *(["-c", STOPPED_SCRIPT] if self.stop_call else []), script, *self.stop_call]
        self.lab.is_open.clear()
        try:
            finished = subprocess.run(command, env=environ, capture_output=True, text=True, timeout=120)
        finally:
            self.lab.is_open.set()
        self.output += finished.stdout + finished.stderr
        error = (
            None
            if finished.returncode == 0
            else f"src exited {finished.returncode}: {finished.stderr[-2000:].strip()}"
        )
        self.dispatcher.coordination.work_queue.finish(
            RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(error).to_json(), claim=item
        )
        if "stopped after" in finished.stderr:
            self.stops += 1
        else:
            assert (finished.returncode != 0) == is_failing, finished.stderr
        self.step_loop()
        return finished

    def step_loop(self) -> None:
        """One step of the round loop, which decides a round again at its next step while a commit is pending."""
        self.once_committed(lambda: self.loop.step_scenario(SCENARIO))

    def activate(self, artifact_id: str) -> None:
        """Activate the weights ``artifact_id`` as a person does, who tries again while a commit is pending."""
        self.once_committed(lambda: self.dispatcher.serving.activate(SCENARIO, artifact_id, "weights"))

    def once_committed(self, change: Callable[[], object]) -> None:
        """Call ``change`` until Reef takes it. Reef refuses it while the trainer commits a job, such as one that the
        last round started."""
        deadline = time.monotonic() + 30
        while True:
            try:
                change()
                return
            except CommitPendingError:
                assert time.monotonic() < deadline, "the trainer did not commit its result"
                time.sleep(0.05)

    def settle(self) -> None:
        """Wait until every evaluation ended and each filed job runs in the component."""
        deadline = time.monotonic() + 30
        while True:
            with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
                stored = current.store.evaluations.newest()
            job = self.progress().get("job")
            if all(entry.finished_at is not None for entry in stored) and (
                job is None
                or not job["filed"]
                or any(submitted.request_id == self.request_id(job) for submitted in self.component.submitted)
            ):
                return
            assert time.monotonic() < deadline, "the evaluations or the job did not settle"
            time.sleep(0.05)

    def request_id(self, job: Mapping[str, Any]) -> str:
        """The ID of the training request of ``job``, a job of the script's state."""
        return round_request_id(self.run.run_id, f"job-{job['number']}")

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
        """Let the time pass at which the next round opens, and at which a check runs again."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            rounds = scenario_recipe_rounds(current, self.run.run_id)
            record = rounds.current()
            if record is None or record.resume is None or record.resume.at is None:
                return
            rounds.write(replace(record, resume=replace(record.resume, at=1.0)))
            progress = dict(rounds.read_state("state", "progress") or {})
            if progress.get("batch"):
                batch = {**progress["batch"], "after": 0.0}
                batch["variants"] = [{**slot, "after": 0.0} for slot in batch["variants"]]
                progress.update(batch=batch)
            rounds.write_state("state", "progress", {**progress, "outage_until": 0.0})

    def resume(self) -> dict[str, Any] | None:
        """The condition of the next round."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            record = scenario_recipe_rounds(current, self.run.run_id).current()
        return None if record is None or record.resume is None else record.resume.document()

    def progress(self) -> dict[str, Any]:
        """The state of the script, or an empty object before its first write."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            return dict(scenario_recipe_rounds(current, self.run.run_id).read_state("state", "progress") or {})

    def job(self) -> list[str] | None:
        """The seeds of the job that runs, in the order of the queue."""
        job = self.progress().get("job")
        return None if job is None else list(job["tasks"])

    def run_state(self) -> tuple[str, str | None]:
        """The state of the run, and why it ended."""
        self.step_loop()
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            run = scenario_recipe_runs(current).read(self.run.run_id)
        assert run is not None
        return run.state, run.reason

    def serving(self) -> str:
        return self.dispatcher.lifecycle.registry.require(SCENARIO).serving_artifact_id()


__all__ = ["RECIPE", "SEEDS", "Designers", "Rounds", "ScoringLab"]

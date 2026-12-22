"""The recipe directory of SPADE in rounds: its script as a process, a served model that writes scripted Designer
replies, a lab that scores each rollout, and a trainer whose jobs a test ends."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from tests.support.artifact_evaluations import ArtifactHandler, LoadingRuntime
from tests.support.runtime_stubs import StubTrainingComponent, live_objects
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving
from tests.support.task_service_stubs import DOCUMENT
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_loop import RoundLoop
from reef.control.recipe.round_store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.round_training import train_action_progress
from reef.control.recipe.round_worker import RoundTrialWorker, round_routes_url, served_model_url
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
from reef.samples.generator.designer import SYSTEM_PROMPT
from reef.storage.data.training_job import TrainingJob

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE = REPO_ROOT / "recipes" / "beta" / "spade" / "recipe"
SCENARIO = "spade"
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


def reply(port: int, *, hint: bool = True, **changes: Any) -> str:
    """A Designer reply with a sound task; ``port`` makes its content distinct, and ``changes`` replace its keys."""
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    if not hint:
        document.pop("hint")
    return f"Here is the task.\n```json\n{json.dumps({**document, **changes})}\n```\n"


class DesignerHandler(ArtifactHandler):
    """Answers each Designer call with the next of ``replies``, and every other call with a shell command. ``prompts``
    holds the prompt of each Designer call, and ``writers`` the artifact that answered it."""

    def __init__(self, replies: Sequence[str]) -> None:
        super().__init__()
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.writers: list[str] = []

    async def inference(self, artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        answer = await super().inference(artifact, path, payload)
        first = payload["messages"][0]
        if first == {"role": "system", "content": SYSTEM_PROMPT}:
            self.prompts.append(payload["messages"][1]["content"])
            self.writers.append(artifact.artifact_id)
            answer["choices"][0]["message"]["content"] = self.replies.pop(0)
        return answer


class ScoringLab(TaskLab):
    """Gives each rollout its score. ``scores`` maps ``(arm, task name)`` to the scores of its rollouts in turn, or to
    None for a sandbox that never starts; the arm is ``oracle``, ``nop`` or ``hint``. Without an entry, the oracle
    scores 1, nop 0 and the hint 1. ``rollouts`` holds the arm and the task of each rollout, and ``instructions`` the
    texts that a task's agent read after the instruction. ``agents`` holds the options of the agent of each play with the
    hint."""

    def __init__(self, scores: Mapping[tuple[str, str], Sequence[float] | None] | None = None) -> None:
        self.scores = dict(scores or {})
        self.rollouts: list[tuple[str, str]] = []
        self.instructions: dict[str, list[str]] = {}
        self.agents: list[dict[str, Any]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        name = task_name(task_path.name)
        arm = {"oracle": "oracle", "nop": "nop"}.get(str(agent.get("name")), "hint")
        turn = self.rollouts.count((arm, name))
        self.rollouts.append((arm, name))
        if arm == "hint":
            self.instructions[name] = overrides.get("extra_instructions", [])
            self.agents.append(dict(agent["kwargs"]))
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "solve"}]}).encode()
            request = urllib.request.Request(
                f"{agent['kwargs']['api_base']}/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=10).read())
        scores = self.scores.get((arm, name), (0.0,) if arm == "nop" else (1.0,))
        if scores is None:
            return RolloutRow(rewards={}, error="the sandbox did not start")
        return RolloutRow(rewards={"reward": scores[turn % len(scores)]})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


def task_name(item_id: str) -> str:
    """The name of the task that a round registered as ``item_id``: the ID begins with a digest."""
    return item_id.split("-", 1)[1]


class HeldComponent(StubTrainingComponent):
    """A training component whose task jobs run until a test ends them. ``tasks`` holds the tasks of each job."""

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

    def end(
        self, rewards: Mapping[str, Sequence[float]], *, error: str | None = None, saves_artifact: bool = True
    ) -> None:
        """End the last job: ``rewards`` maps the name of each task to the rewards of its rollouts."""
        job = self.submitted[-1]
        found = {task: list(rewards[task_name(task)]) for task in self.tasks[-1] if task_name(task) in rewards}
        saved = self.train(job) if error is None and saves_artifact else ()
        state = "finished" if error is None else "failed"
        self.statuses[job.job_id] = JobStatus(
            job.job_id, state, saved, metrics={"rollout_rewards": found}, error=error
        )


class Rounds:
    """A run of the recipe directory on the scenario ``spade``, whose rounds a test steps.

    ``designer`` is the served model, ``lab`` scores the rollouts of the evaluations, and ``component`` trains the
    tasks. ``step`` runs one attempt of the round that is due.
    """

    def __init__(
        self, tmp_path: Path, replies: Sequence[str], lab: ScoringLab, environ: Mapping[str, str], **config: Any
    ) -> None:
        self.lab = lab
        self.work = tmp_path
        self.environ = dict(environ)
        #: The call after which an attempt stops, and the attempts that stopped (``stop_after``).
        self.stop_call: list[str] = []
        self.stops = 0
        self.component = HeldComponent(tmp_path / "checkpoints")
        # The runtime serves no other version on request: a play with the hint calls the model that the scenario serves.
        self.runtime = runtime = LoadingRuntime()
        self.designer = runtime.handler = DesignerHandler(replies)
        self.dispatcher = dispatcher_for(tmp_path, Recipe(), live=live_objects(self.component, runtime))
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
        wait_for_serving(self.dispatcher, SCENARIO)
        data = pack_recipe_directory(RECIPE)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        manifest = read_recipe_manifest(RECIPE)
        target = next(row["component"] for row in current.artifact_catalog.artifacts() if row["active"])
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as locked:
            self.run = scenario_recipe_runs(locked).start(
                source_digest(data),
                target,
                {**manifest.config, **config},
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
        self.runtime.loads.set()
        self.served.close()
        self.dispatcher.close()

    def stop_after(self, method: str, prefix: str, count: int = 1) -> None:
        """Stop an attempt with an error, as a container that is killed does, right after the call number ``count``
        from now on of ``method`` on a round route that starts with ``prefix``."""
        counter = self.work / "calls-left"
        counter.write_text(str(count))
        self.stop_call = [method, prefix, str(counter)]

    def step(self, *, error: str = "") -> subprocess.CompletedProcess[str]:
        """Let what the last round waits for in time pass, then run one attempt of the round and decide it. The script
        fails with ``error`` when it is given."""
        self.settle()
        self.pass_time()
        self.step_loop()
        item = self.dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert item is not None, f"no round is due: {self.resume()}"
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.work / "round.json"
        context = RoundTrialWorker.context(read_recipe_manifest(RECIPE), work)
        round_file.write_text(json.dumps(context.document(for_tests=False)))
        credential = RoundCredential(SCENARIO, work.run_id, work.round, work.attempt, "src", work.expires_at)
        reef_url = f"http://127.0.0.1:{self.served.port}"
        environ = {
            **os.environ,
            "REEF_RECIPE_API_URL": round_routes_url(reef_url, SCENARIO),
            "REEF_MODEL_GATEWAY_URL": served_model_url(reef_url, SCENARIO),
            "REEF_RECIPE_TOKEN": str(round_token_for(TOKEN, credential)),
            "REEF_ROUND_FILE": str(round_file),
            **self.environ,
        }
        script = str(RECIPE / "src" / "run.py")
        command = [sys.executable, *(["-c", STOPPED_SCRIPT] if self.stop_call else []), script, *self.stop_call]
        finished = subprocess.run(command, env=environ, capture_output=True, text=True, timeout=120)
        failure = None if finished.returncode == 0 else f"src exited {finished.returncode}: {finished.stderr[-2000:]}"
        self.dispatcher.coordination.work_queue.finish(
            RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(failure).to_json(), claim=item
        )
        if "stopped after" in finished.stderr:
            self.stops += 1
        elif error:
            assert finished.returncode != 0 and error in finished.stderr, finished.stderr
        else:
            assert finished.returncode == 0, finished.stderr
        self.step_loop()
        return finished

    def step_loop(self) -> None:
        """One step of the round loop. A decision waits while the trainer commits a job that the round started: the loop
        decides the round again at its next step."""
        deadline = time.monotonic() + 30
        while True:
            try:
                self.loop.step_scenario(SCENARIO)
                return
            except CommitPendingError:
                assert time.monotonic() < deadline, "the trainer did not commit its result"
                time.sleep(0.05)

    def settle(self) -> None:
        """Wait until the version that a round chose serves, unless the test holds its load (``runtime.loads``), every
        evaluation ended, and the job that the script filed runs in the component."""
        if self.runtime.loads.is_set():
            wait_for_serving(self.dispatcher, SCENARIO)
        deadline = time.monotonic() + 30
        waits_for = str((self.resume() or {}).get("done", ""))
        jobs = int(waits_for.removeprefix("job-")) + 1 if waits_for.startswith("job-") else 0
        while True:
            with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
                stored = current.store.evaluations.newest()
            if all(entry.finished_at is not None for entry in stored) and len(self.component.submitted) >= jobs:
                return
            assert time.monotonic() < deadline, "the evaluations or the job did not settle"
            time.sleep(0.05)

    def end_job(self, rewards: Mapping[str, Sequence[float]], **options: Any) -> None:
        """End the job that runs (``HeldComponent.end``), and wait until control committed its end."""
        self.settle()
        self.component.end(rewards, **options)
        deadline = time.monotonic() + 30
        while True:
            with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
                training = train_action_progress(
                    current,
                    self.dispatcher.coordination.work_queue,
                    self.run.run_id,
                    f"job-{self.progress()['job']['number']}",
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

    def state(self, key: str) -> Any:
        """The value of ``key`` in the state of the script."""
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            return scenario_recipe_rounds(current, self.run.run_id).read_state("state", key)

    def state_keys(self) -> list[str]:
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            return scenario_recipe_rounds(current, self.run.run_id).state_keys("state")

    def progress(self) -> dict[str, Any]:
        return dict(self.state("progress") or {})

    def change_progress(self, **values: Any) -> None:
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            rounds = scenario_recipe_rounds(current, self.run.run_id)
            rounds.write_state("state", "progress", {**self.progress(), **values})

    def job(self) -> list[str] | None:
        """The names of the tasks of the job that runs, in order."""
        job = self.progress().get("job")
        return None if job is None else [task_name(task) for task in job["tasks"]]

    def play(
        self, rewards: Mapping[str, Sequence[float]] | None = None, *, generations: int = 1, most: int = 40
    ) -> None:
        """Step rounds until ``generations`` generations closed. Each job ends with the ``rewards`` of its tasks by
        name; a task without an entry gets 0 and 1, and one with no reward has no rollout that ran."""
        for _ in range(most):
            if len([key for key in self.state_keys() if key.startswith("report-")]) >= generations:
                return
            if str((self.resume() or {}).get("done", "")).startswith("job-"):
                names = self.job() or []
                self.end_job({name: (rewards or {}).get(name, (0.0, 1.0)) for name in names})
            self.step()
        raise AssertionError(f"the generations did not close: {self.progress()}")

    def report(self, generation: int) -> dict[str, Any]:
        return self.state(f"report-{generation:05d}")

    def run_state(self) -> tuple[str, str | None]:
        """The state of the run and its reason, once the loop took the end of its last round."""
        self.step_loop()
        with self.dispatcher.lifecycle.access.locked(SCENARIO) as current:
            run = scenario_recipe_runs(current).read(self.run.run_id)
        assert run is not None
        return run.state, run.reason

    def serving(self) -> str:
        return self.dispatcher.lifecycle.registry.require(SCENARIO).serving_artifact_id()


__all__ = ["RECIPE", "SCENARIO", "DesignerHandler", "Rounds", "ScoringLab", "reply", "task_name"]

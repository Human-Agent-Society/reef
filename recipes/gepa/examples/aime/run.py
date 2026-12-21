"""The AIME driver: one embedded Reef server, GEPA's search, two sealed test passes.

The method is the recipe (``recipe.yaml``); this file is only the benchmark
around it. It owns the Reef server in process, so every problem it
solves is real recorded traffic against the served tree and the method
reflects on transcripts it actually produced.

One round is one GEPA step: pull the served tree, run the next epoch-shuffled
minibatch of three training problems as Pi runs against it with a model
binding pointed back at this service, report each score against the request
that run recorded, and wait. The third report closes the minibatch (the
method's ``minibatch_size``, which the recipe gives to the job stage), which is
what schedules the step where the method proposes, the evaluation scores the
candidate on the 45 validation problems, and a strict mean improvement
publishes it. Rounds stop at ``--budget`` metric
calls; then the seed and the served trees are each scored on the sealed
150-problem test split through per-example checkpoints and ``summary.json``
puts those numbers beside the retained official record.

The work directory resumes: the scenario's commit history, which carries the
method's ``archive.json``, the harness history under ``harness/``, and the
checkpoints survive a restart. Each round reads the archive from the latest
commit, settles it from the history, and draws the iteration's plan exactly as
the method will (``archive_for_job``, ``Archive.plan``), so the problems it
sends are the minibatch GEPA's order names. ``--dry-run`` boots the recipe and
prints the plan without a model call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from aiohttp import web

import harness
from harness import aime
from harness.heldout import CheckpointedEvaluator
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.loading import load_config
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.config import recipe_config_from_file_layout
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import build_recipe
from reef.control.scenario.factory import FixedRecipe
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.control.trainers.job_loop import JobLoopState
from reef.core.http.wire import SCENARIO_HEADER
from reef.evaluation.harness.history import History
from reef.evaluation.harness.runner import evaluation_selection
from reef.execution.executor.config import role_executor_settings
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import run_task
from reef.harness.sync import HARNESS_COMPONENT
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.inference.http import HttpInferenceHandler, InferenceProxyRuntime, ProviderRequestHeaders
from reef.protocol.records import RequestType
from reef.storage.scenario.records import RecordStore
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.component import HISTORY_DIR, HarnessTrainingComponent
from reef.train.harness_backend.methods.gepa.algorithm import ARCHIVE_FILE, GEPA, archive_for_job
from reef.train.harness_backend.methods.gepa.archive import Archive
from reef.train.harness_backend.methods.gepa.components import texts_of
from reef.train.harness_backend.settings import HarnessDeploymentSettings
from reef.train.harness_backend.state import HarnessState

HERE = Path(__file__).resolve().parent
# run.sh exports these; the defaults repeat here so the module imports (and
# the dry run works) without it. serve.yaml interpolates REEF_WORK, so it has
# to be set before load_recipe reads the file, not before this import block.
os.environ.setdefault("REEF_WORK", str(HERE / "work"))
os.environ.setdefault("REEF_MODEL", "gpt-4.1-mini-2025-04-14")
os.environ.setdefault("REEF_PI_BINARY", "pi")
os.environ.setdefault("REEF_GEPA_WORKERS", "128")
os.environ.setdefault("REEF_GEPA_EXECUTOR", "auto")

WORK = Path(os.environ["REEF_WORK"])
SCENARIO = os.environ.get("REEF_GEPA_SCENARIO", "gepa-aime")
# The multi-node variant evolves the rules node and a skill node together;
# the default single-node run is the one the retained record compares against.
MULTI = os.environ.get("REEF_GEPA_MULTI") == "1"
COMPONENTS = ["rules", "skill"] if MULTI else ["rules"]
# The service key the Pi runs present. The embedded service does not
# authenticate; this must never be the provider key, which would land in a
# rendered models.json inside the run root.
EMBEDDED_KEY = "reef-embedded"
RUN_TIMEOUT_S = 600.0
# Runs are independent: the evaluation's validation pass (serve.yaml's
# execution.evolution.workers), the driver's minibatch, and the test passes all run this
# many at once. It only changes wall time, never sampling or scoring.
WORKERS = int(os.environ["REEF_GEPA_WORKERS"])
STEP_TIMEOUT_S = 7200.0
RESULTS = HERE / "results" / "quickstart-seed-0-2026-09-01" / "manifest.json"


def load_recipe(
    tasks: list[str], *, api_key: str, seed: int = 0, trainset_size: int
) -> tuple[str, HarnessEvolutionRecipe, LiveObjects]:
    """The name of the recipe recipe.yaml declares, the recipe with the validation split filled in, and the
    live objects that run it: the runtime and the harness training component, from serve.yaml's harness section.

    This driver is the deployment: it owns the provider endpoint and holds it
    as the runtime, the way ``reef.upstream_url`` does in a served
    deployment. The method never sees the endpoint or the key.
    """
    config = load_config(HERE / "serve.yaml")
    sections = recipe_config_from_file_layout(load_config(HERE / "recipe.yaml"))
    evolution = dict(sections["evolution"])
    evolution["evaluation"] = {**evolution["evaluation"], "tasks": tasks}
    # One --seed drives both random draws, the parent sampling and the minibatch order, which the method plans
    # over the training split.
    method = {**evolution["method"]["config"], "seed": seed, "trainset_size": trainset_size}
    seed_tree = HarnessTree.read(HERE / str(evolution["seed"]))
    if MULTI:
        seed_tree = seed_tree.apply(TreePatch({f"skills/{aime.SKILL_SEED_NAME}/SKILL.md": aime.SKILL_SEED}))
        method["components"] = COMPONENTS
    evolution["method"] = {**evolution["method"], "config": method}
    seed_dir = WORK / "seed"
    if seed_dir.exists():
        shutil.rmtree(seed_dir)
    seed_tree.write(seed_dir)
    evolution["seed"] = str(seed_dir)
    sections["evolution"] = evolution
    runtime = InferenceProxyRuntime(
        model_path=os.environ["REEF_MODEL"],
        base_url=aime.OPENAI_BASE_URL,
        api_key=api_key,
        inference_timeout_s=RUN_TIMEOUT_S,
    )
    # The deployment's harness section: the recipe checks its seed tree against the adapter.
    sections["harness"] = dict(config["harness"])
    recipe = build_recipe(str(sections["implementation"]), config=sections)
    if not isinstance(recipe, HarnessEvolutionRecipe) or recipe.method_reference().plugin_class is not GEPA:
        raise SystemExit(
            "recipe.yaml must name the harness evolution recipe, reef.plugins.recipe_host:HarnessEvolutionRecipe, "
            "with evolution.method gepa"
        )
    # The deployment's harness section builds the component; the component builds the method and the scorer of
    # each job from the recipe's job settings. The method is GEPA, which the recipe file names.
    deployment = HarnessDeploymentSettings.from_config(config["harness"], setting="harness")
    component = HarnessTrainingComponent.from_settings(
        deployment,
        harness_models(deployment, LiveObjects(runtime=runtime), os.environ, model_name=None),
        environ=os.environ,
        worker_executor=role_executor_settings(config, "evolution"),
    )
    built = component.job_objects(recipe.job_settings())
    # Importable classes alone do not carry the driver's registered answers into spawn or Ray workers. The
    # example's own hooks become one snapshot of the answers and contexts; a hook the config names otherwise stays.
    snapshot = aime.AIMEScorer(aime.ANSWERS, aime.CONTEXTS)
    scorer = snapshot if isinstance(built.scorer, aime.AIMEAnswerScorer) else built.scorer
    feedback = snapshot if isinstance(built.method.feedback, aime.AIMEFeedback) else built.method.feedback
    component.add_job_objects(replace(built, method=GEPA(built.method.settings, feedback), scorer=scorer))
    return (
        recipe.name,
        recipe,
        LiveObjects(runtime=runtime, harness=component),
    )


def harness_component(live: LiveObjects) -> HarnessTrainingComponent:
    """The harness training component that ``load_recipe`` built, which ``live`` holds."""
    component = live.harness_component
    if not isinstance(component, HarnessTrainingComponent):
        raise TypeError("the example's recipe runs its steps on its own harness training component")
    return component


@contextmanager
def worker_runtime(recipe: HarnessEvolutionRecipe, live: LiveObjects):
    """Ship only the example's harness package; nodes provide Reef and Pi.

    Ray reads RAY_ADDRESS when set; without it, start a local Ray runtime.
    Do not tear down an externally owned runtime when embedding this driver.
    """
    component = harness_component(live)
    scorer = component.job_objects(recipe.job_settings()).scorer
    if scorer is None:
        raise TypeError("the example's evaluation needs a scorer")
    selection, _ = evaluation_selection(scorer, component.worker_executor)
    if selection.settings.backend != "ray":
        yield
        return
    import ray

    owned = not ray.is_initialized()
    if owned:
        ray.init(runtime_env={"py_modules": [harness]})
    try:
        yield
    finally:
        if owned:
            ray.shutdown()


def provider_key() -> str:
    key = os.environ.get(aime.API_KEY_ENV, "").strip()
    if not key:
        raise SystemExit(f"{aime.API_KEY_ENV} is not set; no model calls were made")
    return key


def default_headers_middleware(scenario: str) -> Any:
    """Pi's requests ride this run's scenario: a run knows only an
    OpenAI-compatible base url and sends no reef headers, so the missing
    scenario header is stamped in before routing."""

    @web.middleware
    async def stamp(request: web.Request, handler: Any) -> web.StreamResponse:
        if SCENARIO_HEADER not in request.headers:
            request = request.clone(headers={**request.headers, SCENARIO_HEADER: scenario})
        return await handler(request)

    return stamp


class RunService:
    """The in-process Reef server one AIME run owns."""

    def __init__(
        self,
        *,
        scenario: str,
        recipe_name: str,
        recipe: HarnessEvolutionRecipe,
        live: LiveObjects,
        run_dir: Path,
        upstream_url: str,
        upstream_key: str,
        port: int,
        inference_handler: Any | None = None,
    ) -> None:
        self.scenario = scenario
        self.recipe_name = recipe_name
        self.recipe = recipe
        self.live = live
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.dispatcher = assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=run_dir / "artifacts"),
            live=live,
            local_artifact_dir=run_dir / "staged",
            scenario_storage=SQLiteScenarioStorage(run_dir / "reef-data"),
            coordination=memory_coordination(),
            recipes=FixedRecipe(recipe),
        ).start()
        self.app = create_app(
            self.dispatcher,
            inference_handler=inference_handler
            or HttpInferenceHandler(
                upstream_url,
                request_headers=ProviderRequestHeaders(upstream_key),
                timeout_s=RUN_TIMEOUT_S,
            ),
        )
        self.app.middlewares.append(default_headers_middleware(scenario))
        self.loop: asyncio.AbstractEventLoop | None = None
        self.thread: threading.Thread | None = None
        self.runner: web.AppRunner | None = None

    def start(self) -> None:
        # Scenario creation (or durable recovery from the commit history) happens
        # before any request lands.
        self.dispatcher.registry.get_or_create(self.scenario)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="reef-embedded", daemon=True)
        self.thread.start()
        asyncio.run_coroutine_threadsafe(self.serve(), self.loop).result(timeout=60)

    async def serve(self) -> None:
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        # Tasks run on this host. Port 0 (tests) binds an ephemeral port,
        # read back here so the binding can point at it.
        await web.TCPSite(self.runner, host="127.0.0.1", port=self.port).start()
        if not self.port:
            self.port = int(self.runner.addresses[0][1])
            self.base_url = f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.loop is not None:
            if self.runner is not None:
                asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(timeout=60)
            self.loop.call_soon_threadsafe(self.loop.stop)
            if self.thread is not None:
                self.thread.join(timeout=60)
        self.dispatcher.close()

    def binding(self) -> ModelBinding:
        """The endpoint a run reaches this service through."""
        return ModelBinding(self.base_url, os.environ["REEF_MODEL"], api_key=EMBEDDED_KEY, timeout_s=RUN_TIMEOUT_S)

    def committed_state(self) -> HarnessState:
        """The harness state after the latest step that ended, which the harness training component keeps; the
        initial state before any."""
        scenario = self.dispatcher.registry.get_or_create(self.scenario)
        assert scenario is not None
        component = harness_component(self.live)
        last = JobLoopState.from_dict(scenario.trainer.state).last_job
        return component.state_after(None if last is None else last.job_id)[1]

    def history(self) -> History:
        """The scenario's harness history (every candidate, run and decision) as the latest step left it."""
        state_dir = harness_component(self.live).settings.component_state_dir(self.scenario, HARNESS_COMPONENT)
        return History(state_dir / HISTORY_DIR)

    def records(self) -> RecordStore:
        scenario = self.dispatcher.registry.get_or_create(self.scenario)
        assert scenario is not None
        return scenario.records

    def training_step(self) -> int:
        """The steps that ended: each step is one training job of the scenario's trainer."""
        current = self.dispatcher.registry.get_or_create(self.scenario)
        assert current is not None
        return JobLoopState.from_dict(current.trainer.state).finished_jobs

    def wait_for_training_step(self, after: int) -> None:
        deadline = time.monotonic() + STEP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.training_step() > after:
                return
            if error := self.dispatcher.training_status.build()["error"]:
                raise RuntimeError(f"the training step failed: {error}")
            time.sleep(1.0)
        raise TimeoutError(f"training did not advance past step {after}")


def find_task_record(records: RecordStore, scenario: str, task_prompt: str, *, after_sequence: int = 0) -> Any | None:
    """The problem's latest recorded request past the floor.

    Runs share one scenario and send no session id, so the problem statement
    is the discriminator; the floor is the round's start, without which a
    repeated problem would match its own record from an earlier round.
    """
    latest = None
    cursor = after_sequence
    while True:
        page = records.replay_page(scenario, after_sequence=cursor, limit=256)
        if not page:
            return latest
        cursor = page[-1][0]
        for _, item in page:
            if item.request_type is not RequestType.INFERENCE:
                continue
            messages = item.payload.get("messages")
            if not isinstance(messages, list):
                continue
            for message in messages:
                if isinstance(message, dict) and message.get("role") == "user":
                    if task_prompt in user_text(message.get("content")):
                        latest = item
                    break


def user_text(content: Any) -> str:
    """A user message's text as the substring target for prompt matching.

    Pi sends content as a list of typed parts unless the quickstart extension
    flattened it; ``str(list)`` would repr-escape newlines and no multiline
    problem could match, so the text parts are joined as written."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content) if content is not None else ""


def max_sequence(records: RecordStore, scenario: str) -> int:
    last = 0
    while True:
        page = records.replay_page(scenario, after_sequence=last, limit=256)
        if not page:
            return last
        last = page[-1][0]


def report(service: RunService, client: Any, payload: dict[str, Any]) -> None:
    """Report one scored problem; a replayed round lands on its 409."""
    from reef_client import ReefClientError

    try:
        client.report(service.scenario, dict(payload))
    except ReefClientError as exc:
        if exc.status != 409:
            raise


def pull_tree(client: Any, service: RunService, target: Path) -> dict[str, Any]:
    """The pull path: materialize the served source tree from ``GET /reef/harness?form=source``."""
    manifest = client.get("/reef/harness?form=source", extra_headers={SCENARIO_HEADER: service.scenario})
    if target.exists():
        shutil.rmtree(target)
    HarnessTree(manifest["files"]).write(target)
    return manifest


def run_files(tree: HarnessTree, binding: ModelBinding, descriptor: AdapterDescriptor) -> dict[str, str]:
    """``tree`` rendered with the transient endpoint: the run input the step's evaluation renders."""
    return render_tree(tree, descriptor, binding.config_overlays(descriptor))


def solve(files: Mapping[str, str], task: str, binary: str) -> tuple[float, dict[str, Any]]:
    """One Pi run on one problem, scored the way the step's evaluation scores it."""
    result = run_task(get_adapter("pi"), files, task, binary=binary, timeout=RUN_TIMEOUT_S)
    response = aime.final_assistant_text(result.trajectory) or result.stdout
    return aime.evaluate(task, result), {"response": response, "exit_code": result.exit_code}


def committed_archive(service: RunService, tasks: Sequence[str], served: HarnessTree, seed: int) -> Archive:
    """The archive as the next step starts from it: the latest commit's, settled from the history, current with
    ``served``."""
    state = service.committed_state()
    return archive_for_job(
        state.method_files.get(ARCHIVE_FILE),
        service.history(),
        tasks,
        texts_of(served, get_adapter("pi").layout, COMPONENTS),
        repeats=service.recipe.evaluation_settings.repeats,
        rng_seed=seed,
    )


def verify_binary(binary: str) -> str:
    try:
        found = subprocess.run(
            [binary, "--version"], cwd=HERE, check=True, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"the Pi binary {binary!r} is required: {exc}") from exc
    if found != aime.PI_VERSION:
        raise SystemExit(f"Pi version is {found!r}, expected {aime.PI_VERSION}; set REEF_PI_BINARY")
    return found


def search(
    service: RunService, client: Any, binary: str, trainset: list, validation: Sequence[str], budget: int, seed: int
) -> None:
    """Rounds until the archive's metric calls reach the budget.

    The method plans each iteration - the parent it will reflect from and the
    training problems it wants to see - from one seeded generator in GEPA's own
    order. The plan is a function of the committed archive, the history and the
    served tree, so the driver draws the plan the method will and carries it
    out: the same seed walks the same problems as ``gepa.optimize``, and a
    resumed run replays the iteration it was in rather than drawing a new one."""
    minibatch_size = harness_component(service.live).method.settings.minibatch_size
    for _ in range(budget):
        served = HarnessTree(pull_tree(client, service, WORK / "served")["files"])
        search_archive = committed_archive(service, validation, served, seed)
        step = search_archive.iteration
        calls = search_archive.metric_calls
        print(f"round {step}: {calls}/{budget} metric calls, {len(search_archive.candidates)} candidates")
        if calls >= budget:
            return
        plan = search_archive.plan(len(trainset), len(validation), minibatch_size)
        files = run_files(served, service.binding(), get_adapter("pi"))
        # Records at or below this sequence are earlier rounds' leftovers; a
        # repeated problem must not match its own past session.
        floor = max_sequence(service.records(), service.scenario)
        before = service.training_step()
        problems = [str(trainset[identifier]["input"]) for identifier in plan["minibatch"]]
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(problems))) as pool:
            scored = [score for score, _ in pool.map(lambda task, files=files: solve(files, task, binary), problems)]
        # Reports go out only once every run of the round has recorded,
        # so the batch never closes on a round that is still in flight.
        for index, (task, score) in enumerate(zip(problems, scored, strict=True)):
            record = find_task_record(service.records(), service.scenario, task, after_sequence=floor)
            if record is None:
                raise RuntimeError(f"the run for training problem {index} recorded no request")
            report(
                service,
                client,
                {"agent_record_id": f"gepa-{step}-{index}", "score": score, "references": [record.agent_record_id]},
            )
        service.wait_for_training_step(before)
    print(f"stopped after {budget} rounds without reaching the metric-call budget")


def test_passes(
    service: RunService, recipe: HarnessEvolutionRecipe, client: Any, binary: str, testset: list
) -> dict[str, float]:
    """The sealed split, once on the seed tree and once on the served one."""
    evaluator = CheckpointedEvaluator(WORK / "heldout", workers=WORKERS)
    tasks = [str(example["input"]) for example in testset]
    binding = service.binding()
    descriptor = get_adapter("pi")
    trees = {"frozen": recipe.seed, "selected": HarnessTree(pull_tree(client, service, WORK / "selected")["files"])}
    scores = {}
    for label, tree in trees.items():
        rendered = run_files(tree, binding, descriptor)

        def one(index: int, task: str, files: Mapping[str, str] = rendered) -> tuple[float, dict[str, Any]]:
            return solve(files, task, binary)

        measured = evaluator.scores(label, tasks, tree.files, one)
        scores[label] = sum(measured) / len(measured)
        print(f"{label} test score: {scores[label]:.4f}")
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=int, default=aime.SEARCH_BUDGET, help="metric calls before the search stops")
    parser.add_argument("--seed", type=int, default=0, help="the search seed: minibatch order and parent sampling")
    parser.add_argument("--dry-run", action="store_true", help="boot the recipe and print the plan; no model calls")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    binary = os.environ["REEF_PI_BINARY"]
    version = verify_binary(binary)
    trainset, valset, testset = aime.load_aime_splits()
    tasks = [str(example["input"]) for example in valset]
    if args.dry_run:
        # A dry run proves the recipe boots from recipe.yaml with the real
        # validation set; the placeholder credential is never sent anywhere.
        recipe_name, _, _ = load_recipe(tasks, api_key="dry-run", seed=args.seed, trainset_size=len(trainset))
        plan = {
            "recipe": recipe_name,
            "scenario": SCENARIO,
            "components": COMPONENTS,
            "pi_version": version,
            "task_model": os.environ["REEF_MODEL"],
            "reflection_model": aime.REFLECTION_MODEL,
            "budget": args.budget,
            "seed": args.seed,
            "splits": {"train": len(trainset), "validation": len(valset), "test": len(testset)},
            "dataset_sha256": aime.AIME_DATASET_SHA256,
            "planned_test_runs": 2 * len(testset),
            "workers": WORKERS,
            "work_dir": str(WORK),
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    from reef_client import ReefClient

    key = provider_key()
    WORK.mkdir(parents=True, exist_ok=True)
    recipe_name, recipe, live = load_recipe(tasks, api_key=key, seed=args.seed, trainset_size=len(trainset))
    with worker_runtime(recipe, live):
        service = RunService(
            scenario=SCENARIO,
            recipe_name=recipe_name,
            recipe=recipe,
            live=live,
            run_dir=WORK,
            upstream_url=aime.OPENAI_BASE_URL,
            upstream_key=key,
            port=0,
        )
        try:
            service.start()
            client = ReefClient(service.base_url, timeout_s=STEP_TIMEOUT_S)
            search(service, client, binary, trainset, tasks, args.budget, args.seed)
            scores = test_passes(service, recipe, client, binary, testset)
            final = committed_archive(service, tasks, HarnessTree.read(WORK / "selected"), args.seed)
            summary = {
                "scenario": SCENARIO,
                "seed": args.seed,
                "components": COMPONENTS,
                "candidates": len(final.candidates),
                "metric_calls": final.metric_calls,
                "steps": final.steps,
                "validation_seed_score": final.mean_val(0),
                "validation_selected_score": None if final.served is None else final.mean_val(final.served),
                "frozen_test_score": scores["frozen"],
                "selected_test_score": scores["selected"],
                "test_delta": scores["selected"] - scores["frozen"],
                # The retained official arm, so the run reads beside its target.
                "official_reference": json.loads(RESULTS.read_text(encoding="utf-8"))["results"]["reference"],
            }
            (WORK / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(summary, indent=2, sort_keys=True))
        finally:
            service.stop()


if __name__ == "__main__":
    main()

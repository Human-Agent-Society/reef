"""Run a pi harness recipe through the round loop with a scripted model."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from tests.support.harness_jobs import PI_SEED, IdleMethod, harness_jobs
from tests.support.harness_service import create_harness_scenario, harness_dispatcher
from tests.support.script_process import run_script
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving

from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.models import RecipeRun
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.worker import RoundTrialWorker, round_routes_url, served_model_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.snapshot_files import component_files
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.deploy.recipe_cli import pack_recipe_directory
from reef.harness.tree.tree import HarnessTree, TreePatch
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.records import AgentRecord

TOKEN = "service-token"
#: The pi seed with a skill of its own, which the method leaves as it is.
SEED = PI_SEED.apply(TreePatch({"skills/review/SKILL.md": "Review the diff before you commit.\n"}))


#: The reply of a ``ScriptedModel`` that never ends (``ScriptedHandler.trickle``).
TRICKLING = "trickling"


class ScriptedModel(ThreadingHTTPServer):
    """A chat completions endpoint on a free port of this host. It answers ``replies`` in order, each a reply text, an
    HTTP status to refuse with, or ``TRICKLING``. ``prompts`` keeps the prompt of each
    request, and ``calls`` its path and its model."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ScriptedHandler)
        self.replies: list[str | int] = []
        self.prompts: list[str] = []
        self.calls: list[tuple[str, str]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class ScriptedHandler(BaseHTTPRequestHandler):
    server: ScriptedModel

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the requests out of the test output."""

    def trickle(self) -> None:
        """Send a body that never ends, in small pieces."""
        self.send_response(200)
        self.send_header("Content-Length", "1000000")
        self.close_connection = True
        try:
            self.end_headers()
            for _ in range(80):
                self.wfile.write(b" ")
                time.sleep(0.25)
        except OSError:
            # The client left.
            pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, body["model"]))
        self.server.prompts.append(body["messages"][-1]["content"])
        reply = self.server.replies.pop(0) if self.server.replies else 418
        if reply == TRICKLING:
            self.trickle()
            return
        status = reply if isinstance(reply, int) else 200
        message = {"role": "assistant", "content": reply}
        answer = (
            {"error": {"message": "the test says so"}}
            if status != 200
            else {"choices": [{"index": 0, "message": message}]}
        )
        data = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@dataclass
class Rounds:
    """A run of the recipe directory on the scenario ``s``, whose rounds the test steps.

    Values: ``dispatcher`` serves a pi harness that starts from a seed, at ``served``; ``model`` answers the calls to
    the served model; ``loop`` opens and decides the rounds of ``run``. ``extra`` holds more environment variables of
    the script. Purpose: ``step`` runs one attempt of a round.
    """

    dispatcher: Dispatcher
    served: Served
    model: ScriptedModel
    loop: RoundLoop
    run: RecipeRun
    work: Path
    recipe: Path
    extra: dict[str, str] = field(default_factory=dict)

    def step(
        self,
        *replies: str | int,
        stop_after: str | None = None,
        meanwhile: Callable[[], object] = lambda: None,
    ) -> subprocess.CompletedProcess[str]:
        """Open the round that is due, run its script while the model answers ``replies``, and decide the round.

        With ``stop_after``, ``"METHOD /path-prefix"``, the script stops with an error right after the first call of a
        round route that starts with it, as a container that is killed does. ``meanwhile`` runs once the script ended,
        before the next attempt opens."""
        self.loop.step_scenario("s")
        item = self.dispatcher.coordination.work_queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
        assert item is not None, "no round is due"
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.work / "round.json"
        context = RoundTrialWorker.context(read_recipe_manifest(self.recipe), work)
        round_file.write_text(json.dumps(context.document(for_tests=False)))
        credential = RoundCredential("s", work.run_id, work.round, work.attempt, "src", work.expires_at)
        base = f"http://127.0.0.1:{self.served.port}"
        environ = {
            **os.environ,
            "REEF_MODELS_URL": f"{self.model.url}/models",
            **self.extra,
            "REEF_RECIPE_API_URL": round_routes_url(base, "s"),
            "REEF_MODEL_GATEWAY_URL": served_model_url(base, "s"),
            "REEF_RECIPE_TOKEN": str(round_token_for(TOKEN, credential)),
            "REEF_ROUND_FILE": str(round_file),
        }
        script = self.recipe / "src" / "run.py"
        command = [str(script)]
        if stop_after is not None:
            command = ["-c", STOPPED_SCRIPT, str(script), *stop_after.split(" ")]
        self.model.replies = list(replies)
        finished = run_script(command, env=environ, timeout=120)
        error = None if finished.returncode == 0 else f"src exited {finished.returncode}: {finished.stderr[-300:]}"
        result = RoundTrialResult(error)
        self.dispatcher.coordination.work_queue.finish(
            RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item
        )
        meanwhile()
        self.loop.step_scenario("s")
        assert self.model.replies == [], "the script asked for fewer replies than the test gave"
        return finished

    def notes(self, *replies: str | int) -> dict[str, Any]:
        """What the script of the next round says that it did."""
        finished = self.step(*replies)
        assert finished.returncode == 0, finished.stderr
        return json.loads(finished.stdout)

    def is_due(self) -> bool:
        """Whether the loop opens another round now."""
        self.loop.step_scenario("s")
        record = self.record()
        item = f"{self.run.run_id}:{record['round']}:{record['attempt']}"
        queued = self.dispatcher.coordination.work_queue.read(RECIPE_ROUNDS_QUEUE, item)
        return queued is not None and not queued.final

    def record(self) -> dict[str, Any]:
        """The current round, as control keeps it."""
        with self.dispatcher.lifecycle.access.locked("s") as current:
            current = scenario_recipe_rounds(current, self.run.run_id).current()
        assert current is not None
        return current.document()

    def state(self) -> dict[str, Any]:
        """The state of the script."""
        with self.dispatcher.lifecycle.access.locked("s") as current:
            rounds = scenario_recipe_rounds(current, self.run.run_id)
            return {key: rounds.read_state("state", key) for key in rounds.state_keys("state")}

    def banks(self) -> list[list[dict[str, Any]]]:
        """The banks that the state keeps."""
        return [value for key, value in self.state().items() if key.startswith("bank-")]

    def bank(self) -> list[dict[str, Any]]:
        """The bank of the serving harness, which is the last one that the script wrote."""
        skills = {path for path in self.files() if path.startswith("skills/rb-")}
        return next(bank for bank in self.banks() if {f"skills/rb-{item['slug']}/SKILL.md" for item in bank} == skills)

    def serving(self) -> str:
        return self.dispatcher.lifecycle.registry.require("s").serving_artifact_id()

    def files(self) -> dict[str, str]:
        """The files of the harness that serves."""
        current = self.dispatcher.lifecycle.registry.require("s")
        _, snapshot = current.resolve_artifact(self.serving(), "harness")
        return dict(component_files(current.components, snapshot, "harness"))

    def artifact_count(self) -> int:
        return len(self.dispatcher.lifecycle.registry.require("s").artifact_catalog.artifacts())

    def accept(self, *records: AgentRecord) -> None:
        for record in records:
            self.dispatcher.records.accept_record(record)


#: Runs the script ``argv[1]``, and stops it with an error once a call ``argv[2]`` of a path that starts with
#: ``argv[3]`` got its answer.
STOPPED_SCRIPT = """\
import runpy, sys
from pathlib import Path
from reef_client.recipe import Reef

script, method, prefix = sys.argv[1:4]
send = Reef.request

def request(self, called, path, body=None):
    answer = send(self, called, path, body)
    if called == method and path.startswith(prefix):
        raise SystemExit("stopped after " + path)
    return answer

Reef.request = request
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"""


@contextmanager
def scripted_model() -> Iterator[ScriptedModel]:
    """A ``ScriptedModel`` that serves in a thread of its own."""
    server = ScriptedModel()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def start_rounds(tmp_path: Path, model: ScriptedModel, recipe: Path) -> Iterator[Callable[..., Rounds]]:
    """Starts the recipe directory on a scenario: ``start(config, seed=...)``. With the seed None,
    the harness of the scenario starts empty."""
    opened: list[Rounds] = []

    def run(
        config: Mapping[str, Any] | None = None,
        *,
        seed: HarnessTree | None = SEED,
        extra: Mapping[str, str] | None = None,
    ) -> Rounds:
        _, live = harness_jobs(tmp_path, IdleMethod())
        runtime = InferenceProxyRuntime(model_path="served-model", base_url=model.url, api_key="provider-key")
        # No trainer of the scenario runs: only the rounds change the harness.
        dispatcher = harness_dispatcher(tmp_path, replace(live, runtime=runtime), hold_local_cycles=True)
        dispatcher.lifecycle.round_loop.stop()
        create_harness_scenario(dispatcher, "s", seed or HarnessTree({}))
        wait_for_serving(dispatcher, "s")
        data = pack_recipe_directory(recipe)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        manifest = read_recipe_manifest(recipe)
        with dispatcher.lifecycle.access.locked("s") as current:
            started = scenario_recipe_runs(current).start(
                source_digest(data),
                manifest.target,
                {**manifest.config, **(config or {})},
                actions=manifest.permissions.actions,
            )
        loop = RoundLoop(
            dispatcher.lifecycle.registry, dispatcher.coordination.work_queue, sources, dispatcher.serving
        )
        served = Served(create_app(dispatcher, tokens=TOKEN))
        opened.append(Rounds(dispatcher, served, model, loop, started, tmp_path, recipe, dict(extra or {})))
        return opened[-1]

    try:
        yield run
    finally:
        for rounds in opened:
            rounds.served.close()
            rounds.dispatcher.close()

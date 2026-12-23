"""The round script of the GEPA recipe directory, run as Reef runs it: by the real round loop, against a Reef app whose
evaluations run on a rollout worker, with a pi harness and a model whose answers follow from the texts alone.

The first test compares every draw, score and decision of a search with ``data/built_in_search.json``. That file holds
the same search of Reef's earlier built-in harness method ``gepa``, whose draws reproduced upstream GEPA, before its
removal. The other tests cover what only a round has: an attempt that runs again, an evaluation that fails or goes
away, a child that Reef refuses, and a version that does not serve.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlencode

import pytest
from tests.support.harness_jobs import IdleMethod, harness_recipe
from tests.support.harness_service import harness_dispatcher
from tests.support.polling import wait_until
from tests.support.recipe_sources import tar_gz
from tests.support.script_process import run_script
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving

from reef.artifact.sources import DirectorySource
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.operations import recipe_evaluations
from reef.control.operations.evaluation_admission import ModelNotReadyError
from reef.control.operations.recipe_actions import ActionConflictError
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_loop import RoundLoop
from reef.control.recipe.round_store import RecipeRun, RoundRecord, scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.round_worker import RoundTrialWorker, round_routes_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.snapshot_files import component_files
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.inference import ScenarioModel
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.evaluation.activation import activation_reference
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime

GEPA_DIRECTORY = Path(__file__).resolve().parents[3] / "recipes" / "gepa"
RECIPE = GEPA_DIRECTORY / "recipe"
AIME_ROUNDS = GEPA_DIRECTORY / "examples" / "aime" / "rounds"
TOKEN = "service-token"
#: What the built-in method ``gepa`` did: the search of ``test_the_rounds_walk_the_search_of_the_built_in_method``, and
#: the draws of ``test_the_archive_draws_as_that_of_the_built_in_method``.
BUILT_IN_SEARCH = Path(__file__).with_name("data") / "built_in_search.json"
BUILT_IN_DRAWS = Path(__file__).with_name("data") / "built_in_draws.json"
#: The problems of the search, and the rules that it starts from.
TRAIN = [{"input": f"train problem {i}", "answer": "### 1"} for i in range(45)]
VAL = [{"input": f"validation problem {i}", "answer": "### 1"} for i in range(45)]
SEED_TEXT = "Answer the question."
#: The feedback of the search, as a user's own ``src/feedback.py``.
SEARCH_FEEDBACK = """
def feedback(example):
    return "correct" if example.score >= 1.0 else f"wrong for {example.instruction}"
"""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def output_for(text: str, task: str) -> str:
    """What the rules ``text`` answer to ``task``: a token that encodes both, so every draw of a search shows in it."""
    return f"work... ### {sha256(f'{text}|{task}')[:8]}"


def score_of(output: str) -> float:
    """About two in five answers are right, decided by the token alone."""
    return 1.0 if int(output.rsplit("### ", 1)[-1], 16) % 5 < 2 else 0.0


def reflect(prompt: str) -> str:
    """A reflection model whose new rules follow from what it was shown."""
    return f"```\nrules v{sha256(prompt)[:10]}\n```"


def loaded(name: str, path: Path) -> ModuleType:
    """The file ``path`` as the module ``name``, which no other import finds."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


#: The replies of a ``SearchModel`` that never end (``SearchHandler.trickle``).
TRICKLING_HEADERS, TRICKLING_BODY = "trickling headers", "trickling body"
#: The reply of a ``SearchModel`` that ends before the length that it gave.
BROKEN_OFF = "broken off"


class SearchModel(ThreadingHTTPServer):
    """The one model of the scenario. It answers an agent, whose call has a system prompt, with ``output_for``. It
    answers a reflection with the next of ``replies``, a text, a status, ``TRICKLING_HEADERS``, ``TRICKLING_BODY`` or
    ``BROKEN_OFF``; without one, a new prompt with the next of
    ``texts`` and one that it knows with the same text again; else with ``reflect``. ``prompts`` holds the prompt of
    each reflection."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), SearchHandler)
        self.replies: list[str | int] = []
        self.texts: list[str] = []
        self.known: dict[str, str] = {}
        self.prompts: list[str] = []
        #: The address that an answer with a redirect status names, and the number of the GET requests.
        self.redirects_to = ""
        self.get_count = 0


class SearchHandler(BaseHTTPRequestHandler):
    server: SearchModel

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def trickle(self, part: str) -> None:
        """Send a reply that never ends, in small pieces: its ``part`` is ``headers`` or ``body``."""
        self.send_response(200)
        piece = b"X-Piece: 1\r\n"
        if part == "body":
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            piece = b" "
        self.close_connection = True
        try:
            self.flush_headers()
            for _ in range(80):
                self.wfile.write(piece)
                time.sleep(0.25)
        except OSError:
            # The client left.
            pass

    def do_GET(self) -> None:
        self.server.get_count += 1
        self.send_error(404)

    def do_POST(self) -> None:
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        reply: str | int
        if messages[0]["role"] == "system":
            reply = output_for(messages[0]["content"], messages[1]["content"])
        else:
            prompt = messages[0]["content"]
            self.server.prompts.append(prompt)
            if prompt not in self.server.known and self.server.texts and not self.server.replies:
                self.server.known[prompt] = self.server.texts.pop(0)
            reply = (
                self.server.replies.pop(0) if self.server.replies else self.server.known.get(prompt, reflect(prompt))
            )
        if reply in (TRICKLING_HEADERS, TRICKLING_BODY):
            self.trickle(str(reply).split()[-1])
            return
        content = {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
        answer = b"refused" if isinstance(reply, int) else json.dumps(content).encode()
        self.send_response(reply if isinstance(reply, int) else 200)
        self.send_header("Content-Type", "application/json")
        if isinstance(reply, int) and reply < 400:
            self.send_header("Location", self.server.redirects_to)
        self.send_header("Content-Length", str(len(answer) + (reply == BROKEN_OFF)))
        self.close_connection = reply == BROKEN_OFF
        self.end_headers()
        self.wfile.write(answer)


@pytest.fixture
def model() -> Iterator[SearchModel]:
    with search_model() as server:
        yield server


@contextlib.contextmanager
def search_model() -> Iterator[SearchModel]:
    """A ``SearchModel`` that serves in a thread of its own."""
    server = SearchModel()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class SearchLab(TaskLab):
    """Runs a task as an agent whose system prompt is the harness's ``rules.md``, and scores the answer. ``scores`` maps
    rules to the score of each train task and that of each validation task; other rules get ``score_of`` the answer.
    ``runs`` holds the rules and the task of each run. A run of rules in ``broken`` fails, and one of rules and a task
    in it, as a pair. ``open`` holds back every run while it is not set. ``no_script`` does so while a script runs, so
    that a slow script finds no evaluation that ended early, which would save a round."""

    def __init__(self) -> None:
        self.runs: list[tuple[str, str]] = []
        self.broken: set[str | tuple[str, str]] = set()
        self.scores: dict[str, tuple[float, float]] = {}
        self.open = threading.Event()
        self.open.set()
        self.no_script = threading.Event()
        self.no_script.set()

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        rules = (Path(agent["kwargs"]["tree_dir"]) / "rules.md").read_text()
        await asyncio.to_thread(self.open.wait)
        await asyncio.to_thread(self.no_script.wait)
        self.runs.append((rules, task_path.name))
        if rules in self.broken or (rules, task_path.name) in self.broken:
            return RolloutRow(rewards={}, error="the harness does not start")
        messages = [
            {"role": "system", "content": rules},
            {"role": "user", "content": (task_path / "instruction.md").read_text()},
        ]
        request = urllib.request.Request(
            f"{agent['kwargs']['base_url']}/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        body = await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=30).read())
        answer = json.loads(body)["choices"][0]["message"]["content"]
        train, validation = self.scores.get(rules, (score_of(answer),) * 2)
        return RolloutRow(rewards={"reward": validation if "validation" in task_path.name else train})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


#: More script runs than any search of these tests takes, so a search that never ends fails its test.
MOST_ROUNDS = 60


class GepaRounds:
    """A run of the GEPA recipe directory on the scenario ``s``, which has an empty pi harness and uses the benchmarks
    ``aime-train`` and ``aime-validation`` in ``train``. The round loop opens and decides each round; ``round`` runs
    its script, and the worker of the app the evaluations."""

    def __init__(
        self,
        tmp_path: Path,
        endpoint: SearchModel,
        *,
        train: int = 5,
        validation: int = 4,
        held_out: tuple[str, ...] = (),
        review: bool = False,
        slots: int = 4,
        feedback: str | None = None,
        **config: Any,
    ) -> None:
        tmp_path.mkdir()
        self.tmp_path, self.endpoint, self.lab = tmp_path, endpoint, SearchLab()
        reference = {"module": "always", "config": {"review_kinds": ["rules"]}}
        _, live = harness_recipe(tmp_path, IdleMethod())
        runtime = InferenceProxyRuntime(model_path="qwen", base_url=f"http://127.0.0.1:{endpoint.server_port}")
        self.dispatcher = harness_dispatcher(
            tmp_path,
            Recipe(activation=activation_reference(reference) if review else None),
            replace(live, runtime=runtime),
        )
        self.queue = self.dispatcher.coordination.work_queue
        self.dispatcher.lifecycle.round_loop.stop()
        self.registry = self.dispatcher.lifecycle.registry
        self.dispatcher.workers.add(
            EvaluationRolloutWorker(
                self.queue,
                LocalCandidateEndpoints(self.dispatcher.lifecycle.candidates),
                worker_id="rollouts",
                lab=self.lab,
                slots=slots,
                poll_seconds=0.02,
                agent_host="127.0.0.1",
            )
        )
        evaluations = assemble_evaluations(self.dispatcher)
        self.served = Served(create_app(self.dispatcher, tokens=TOKEN, evaluations=evaluations))
        self.request("POST", "/reef/scenarios", {"name": "s"})
        self.current = self.registry.require("s")
        wait_for_serving(self.dispatcher, "s")
        self.write_tasks({"train": TRAIN[:train], "validation": VAL[:validation]}, held_out)

        self.recipe = tmp_path / "recipe"
        shutil.copytree(RECIPE, self.recipe, ignore=shutil.ignore_patterns("__pycache__"))
        # The script repeats a call at once.
        self.set_constant("model.py", "RETRY_WAITS = (2.0, 10.0)", "RETRY_WAITS = (0.0, 0.0)")
        if feedback is not None:
            (self.recipe / "src" / "feedback.py").write_text(feedback)
        self.manifest = read_recipe_manifest(self.recipe)
        data = tar_gz(
            {
                str(path.relative_to(self.recipe)): path.read_bytes()
                for path in self.recipe.rglob("*")
                if path.is_file()
            }
        )
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        self.source = source_digest(data)
        self.loop = RoundLoop(self.registry, self.queue, sources, self.dispatcher.serving)
        self.rounds = 0
        self.run = self.start(**config)

    def set_constant(self, module: str, line: str, changed: str) -> None:
        """Put ``changed`` in place of ``line``, the text of a constant of ``module``, in the scripts of this run."""
        path = self.recipe / "src" / module
        text = path.read_text()
        assert text.count(line) == 1
        path.write_text(text.replace(line, changed))

    def start(self, **config: Any) -> RecipeRun:
        given = {
            "train_benchmark": "aime-train",
            "validation_benchmark": "aime-validation",
            "base_rules": SEED_TEXT,
            "components": ["rules"],
            "max_metric_calls": 0,
        }
        with self.dispatcher.lifecycle.access.locked("s"):
            return scenario_recipe_runs(self.current).start(
                self.source,
                "harness",
                {**self.manifest.config, **given, **config},
                actions=self.manifest.permissions.actions,
            )

    def close(self) -> None:
        # A failed test can leave runs that wait.
        self.lab.open.set()
        self.lab.no_script.set()
        self.served.close()
        self.dispatcher.close()

    def request(self, method: str, path: str, body: Mapping | bytes) -> dict[str, Any]:
        """The answer of the app to a request of a client with the service token."""
        kind = "application/gzip" if isinstance(body, bytes) else "application/json"
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.served.port}{path}",
            data=body if isinstance(body, bytes) else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": kind},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise AssertionError(f"{method} {path}: {exc.code} {exc.read().decode()}") from exc

    def write_tasks(self, splits: Mapping[str, list], held_out: tuple[str, ...]) -> None:
        """Upload each split as ``rounds/tasks.py`` of the AIME example writes it, and hold its benchmark in train, or
        in eval for a split of ``held_out``."""
        write_split = loaded("aime_tasks", AIME_ROUNDS / "tasks.py").write_split
        for split, examples in splits.items():
            archive = write_split(split, examples, self.tmp_path / "tasks")
            query = urlencode({"metadata": json.dumps({"benchmarks": [f"aime-{split}"]})})
            self.request("POST", f"/reef/namespaces/s/data/tasks?{query}", archive.read_bytes())
            use = {"split": "eval" if split in held_out else "train"}
            self.request("PUT", f"/reef/namespaces/s/scenarios/s/benchmarks/aime-{split}", use)

    def serving(self) -> str:
        active = self.current.artifact_status()["harness"]["active"]
        assert active is not None
        return active

    def rules(self, artifact_id: str | None = None) -> str:
        """The ``rules.md`` of the harness version ``artifact_id``, or of the served one; empty without one."""
        _, artifact = self.current.resolve_artifact(artifact_id or self.serving(), "harness")
        return component_files(self.current.components, artifact, "harness").get("rules.md", "")

    def activate(self, files: Mapping[str, str]) -> str:
        """Import ``files`` as a person does, serve them, and return their artifact."""
        given, stored = (Path(tempfile.mkdtemp(dir=self.tmp_path)) for _ in range(2))
        HarnessTree(files).write(given)
        imported = self.dispatcher.artifacts.import_artifact(
            "s",
            DirectorySource(given, source_version="", link=False),
            "harness",
            source={"uri": given.as_uri(), "version": ""},
            directory=stored,
        )
        self.dispatcher.serving.activate("s", imported.artifact_id)
        return imported.artifact_id

    def round(
        self,
        *replies: str | int,
        environ: Mapping[str, str] | None = None,
        meanwhile: Callable[[], object] = lambda: None,
    ) -> RoundRecord | None:
        """Wait for the next round, run it to its decision with the model's ``replies``, and return its record; None
        when the run ended. An attempt whose script fails stays undecided, and the next call runs the next attempt.
        ``meanwhile`` runs once the script ended, before the next attempt opens."""
        assert self.rounds < MOST_ROUNDS, "the search does not end"
        self.endpoint.replies = list(replies)
        for _ in range(3000):
            self.loop.step_scenario("s")
            item = self.queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
            if item is not None:
                break
            with self.dispatcher.lifecycle.access.locked("s"):
                if scenario_recipe_runs(self.current).running() is None:
                    return None
            time.sleep(0.02)
        else:
            raise AssertionError("no round opened")
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.tmp_path / "round.json"
        round_file.write_text(json.dumps(RoundTrialWorker.context(self.manifest, work).document(for_tests=False)))
        credential = RoundCredential("s", work.run_id, work.round, work.attempt, "src", int(time.time()) + 600)
        self.lab.no_script.clear()
        self.output = run_script(
            [str(self.recipe / self.manifest.src.entry)],
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{self.served.port}", "s"),
                "REEF_RECIPE_TOKEN": round_token_for(TOKEN, credential),
                "REEF_ROUND_FILE": str(round_file),
                "REEF_MODEL_GATEWAY_URL": f"http://127.0.0.1:{self.endpoint.server_port}",
                **(environ or {}),
            },
            timeout=300,
        )
        self.lab.no_script.set()
        self.rounds += 1
        error = None if self.output.returncode == 0 else "src failed"
        self.queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(error).to_json(), claim=item)
        meanwhile()
        self.loop.step_scenario("s")
        with self.dispatcher.lifecycle.access.locked("s"):
            return scenario_recipe_rounds(self.current, self.run.run_id).current()

    def passed(self, *replies: str | int) -> RoundRecord:
        """``round``, whose script must end without an error."""
        record = self.round(*replies)
        assert record is not None and self.output.returncode == 0, self.output.stderr
        assert self.endpoint.replies == []
        return record

    def finished(self) -> str:
        """Run rounds until the run ends, and return its reason."""
        while self.round() is not None:
            assert self.output.returncode == 0, self.output.stderr
        with self.dispatcher.lifecycle.access.locked("s"):
            run = scenario_recipe_runs(self.current).read(self.run.run_id)
        assert run is not None and run.state == "finished", run
        assert run.reason is not None
        return run.reason

    def state(self, key: str = "gepa") -> Any:
        with self.dispatcher.lifecycle.access.locked("s"):
            return scenario_recipe_rounds(self.current, self.run.run_id).read_state("state", key)

    def candidates(self) -> list[dict[str, Any]]:
        """The value of each candidate, with its rules in place of its artifact and with its cursor."""
        rows = []
        for number, cursor in enumerate(self.state()["archive"]["cursors"]):
            value = self.state(f"candidate-{number}")
            rows.append({**value, "artifact": self.rules(value["artifact"]), "cursor": cursor})
        return rows

    def script(self, seed: tuple[float, float], **children: tuple[float, float]) -> None:
        """Let the reflections write the rules ``children``, in order, with these scores on each train and validation
        task, and ``seed`` for the rules ``SEED_TEXT``."""
        self.lab.scores = {SEED_TEXT: seed, **children}
        self.endpoint.texts, self.endpoint.known = list(children), {}

    def idle(self) -> None:
        """Wait until no evaluation runs."""

        def ended() -> bool:
            with self.dispatcher.lifecycle.access.locked("s"):
                return not self.current.store.evaluations.active()

        wait_until(ended, timeout_seconds=60.0, message="the evaluations did not end")

    def evaluation(self) -> str:
        """The ID of the newest evaluation."""
        with self.dispatcher.lifecycle.access.locked("s"):
            return self.current.store.evaluations.newest()[0].evaluation_id

    def proposals(self) -> list[dict[str, Any]]:
        return [self.state(f"proposal-{number}") for number in range(self.state()["archive"]["proposals"])]


@pytest.fixture
def rounds(tmp_path: Path, model: SearchModel) -> Iterator[Callable[..., GepaRounds]]:
    opened: list[GepaRounds] = []

    def open_rounds(**config: Any) -> GepaRounds:
        opened.append(GepaRounds(tmp_path / f"rounds-{len(opened)}", model, **config))
        return opened[-1]

    try:
        yield open_rounds
    finally:
        for each in opened:
            each.close()


def test_the_rounds_walk_the_search_of_the_built_in_method(rounds) -> None:
    expected = json.loads(BUILT_IN_SEARCH.read_text())
    # The run ends when it spent as much as the method did in its iterations, so after the same iterations. With this
    # few validation tasks, they have every outcome below.
    run = rounds(
        train=len(TRAIN),
        validation=12,
        slots=8,
        feedback=SEARCH_FEEDBACK,
        max_metric_calls=expected["metric_calls"],
    )
    summaries: list[tuple[int, int]] = []
    while run.round() is not None:
        assert run.output.returncode == 0, run.output.stderr
        for line in run.output.stdout.splitlines():
            if line.startswith("{"):
                summaries.append((json.loads(line)["iteration"], run.rounds))

    index = run.state()["archive"]
    assert run.candidates() == [
        {
            "artifact": candidate["text"],
            "parent": candidate["parent"],
            "runs": [[score] for score in candidate["val_scores"]],
            "model": {"artifact_id": None, "name": "qwen"} if candidate["val_scores"] else None,
            "minibatch_scores": candidate["minibatch_scores"],
            "discovered_at": candidate["discovered_at"],
            "cursor": candidate["cursor"],
        }
        for candidate in expected["candidates"]
    ]
    assert run.proposals() == expected["proposals"]
    assert [sha256(prompt) for prompt in run.endpoint.prompts] == expected["prompt_sha256"]
    for name in ("served", "metric_calls", "steps", "rejections", "iteration", "order", "epoch"):
        assert index[name] == expected[name], name
    assert sha256(json.dumps(index["rng_state"])) == expected["rng_state_sha256"]
    assert run.rules() == expected["candidates"][expected["served"]]["text"]
    # The search accepts, rejects, takes a parent that does not serve, and validates a child that does not serve.
    accepted = [row for row in run.proposals() if row["accepted"]]
    assert accepted and index["rejections"] and any(row["parent"] != row["served"] for row in run.proposals())
    assert index["served"] not in (0, None, len(run.candidates()) - 1)
    assert len(summaries) == expected["iterations"]

    # Every run that the search needs, once: the minibatches of parents and children, and each validation pass.
    children = sum(row["child_scores"] is not None for row in run.proposals())
    assert len(run.lab.runs) == 3 * (expected["iterations"] + children) + 12 * len(run.candidates())


def result_of(run: GepaRounds) -> dict[str, Any]:
    """What the search of ``run`` found and drew, without the IDs of its artifacts."""
    return {
        "archive": run.state()["archive"],
        "candidates": run.candidates(),
        "proposals": run.proposals(),
        "rules": run.rules(),
        "runs": sorted(run.lab.runs),
    }


def small_search(run: GepaRounds) -> None:
    """The first child serves, the second loses the minibatch, and the third joins the archive and does not serve."""
    run.script((0.25, 0.25), better=(0.5, 0.5), worse=(0.0, 0.0), special=(0.75, 0.375))


#: Ends the script after its ``CRASH_AFTER``th write, as a lost sandbox does. ``CRASH_AFTER`` counts from 1; 0 ends none.
CRASH = """
import os

from reef_client.recipe import Reef

asked = Reef.request
writes = 0


def request(self, method, path, body=None):
    global writes
    answer = asked(self, method, path, body)
    if method != "GET":
        writes += 1
        if writes == int(os.environ["CRASH_AFTER"]):
            os._exit(9)
    return answer


Reef.request = request
"""


#: Adds each write of the script to the file ``WRITES``: the ``PHASE`` of the round, the path and the key, without their
#: numbers. With ``STOPS``, it ends the script, as a lost sandbox does, after the first write that the file does not hold.
CRASH_AT_NEW_WRITE = """
import os
import re
from pathlib import Path

from reef_client.recipe import Reef

asked = Reef.request
writes = Path(os.environ["WRITES"])


def request(self, method, path, body=None):
    answer = asked(self, method, path, body)
    if method != "GET":
        key = body.get("key", "") if isinstance(body, dict) else ""
        write = re.sub("[0-9a-f]{8,}|[0-9]+", "N", f"{os.environ['PHASE']} {path} {key}")
        if write not in writes.read_text().splitlines():
            with writes.open("a") as lines:
                print(write, file=lines)
            if os.environ["STOPS"] == "True":
                os._exit(9)
    return answer


Reef.request = request
"""


def next_round(run: GepaRounds, writes: Path, *, stops: bool) -> RoundRecord | None:
    """``run.round`` whose script adds its writes to the file ``writes``. One that ``stops`` ends after its first write
    that the file does not hold, so the file holds only writes with a stop."""
    directory = run.tmp_path / "crash"
    directory.mkdir(exist_ok=True)
    (directory / "sitecustomize.py").write_text(CRASH_AT_NEW_WRITE)
    writes.touch()
    environ = {
        "PYTHONPATH": f"{directory}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        "WRITES": str(writes),
        "PHASE": ((run.state() or {}).get("step") or {}).get("phase", "plan"),
        "STOPS": str(stops),
    }
    record = run.round(environ=environ)
    assert run.output.returncode in ((0, 9) if stops else (0,)), run.output.stderr
    return record


@pytest.mark.integration
def test_an_iteration_takes_two_to_four_rounds_and_a_repeated_attempt_changes_nothing(
    model: SearchModel, tmp_path: Path
) -> None:
    every_write = tmp_path / "writes"
    with contextlib.closing(GepaRounds(tmp_path / "whole", model, max_metric_calls=30)) as run:
        small_search(run)
        served = []
        for _ in range(11):
            served.append(run.rules())
            assert next_round(run, every_write, stops=False) is not None
            run.idle()
        # Round 0 gives the harness its base rules. The first iteration takes rounds 1 to 4: the parent, the child, the
        # validation and the proposal. Its child serves, so round 5 plans the next one. That one takes rounds 5 to 7:
        # the child loses, so round 7 also plans the third one, whose child joins the archive and does not serve in
        # round 10.
        assert served == ["", *[SEED_TEXT] * 4, *["better"] * 6]
        assert [(row["parent"], row["accepted"], row["candidate"]) for row in run.proposals()] == [
            (0, True, 1),
            (1, False, None),
            (1, True, 2),
        ]
        # The budget ends the search after its third iteration.
        assert "the budget of 30 metric calls is spent" in run.finished()
        assert len(model.prompts) == 3
        whole_search = result_of(run)

    # The evaluations of a lost attempt can still run when the next attempt starts, or, in the first two searches, ended
    # before it. Reef gives a round three attempts, and the third one runs through. So a stop after each write takes some
    # searches.
    stopped = {ended: tmp_path / f"stopped-{ended}" for ended in (True, False)}
    searches = 0
    while searches < 3 or not set(every_write.read_text().splitlines()) <= set(
        stopped[False].read_text().splitlines()
    ):
        assert searches <= 6, "a write of the search never came before a stop"
        evaluations_end = searches < 2
        with contextlib.closing(GepaRounds(tmp_path / f"stops-{searches}", model, max_metric_calls=30)) as run:
            small_search(run)
            attempt = 0
            while (next_round(run, stopped[evaluations_end], stops=True) if attempt < 2 else run.round()) is not None:
                assert run.output.returncode in (0, 9), run.output.stderr
                attempt = attempt + 1 if run.output.returncode else 0
                if evaluations_end:
                    run.idle()
            # No evaluation ran twice, and the search is the same. It can take fewer rounds: when an evaluation of a
            # lost attempt ended before the next attempt, that round goes on with its scores.
            assert result_of(run) == whole_search
        searches += 1


@pytest.mark.integration
def test_a_child_whose_runs_fail_loses_and_a_failed_run_of_a_parent_explains_itself(
    rounds, model: SearchModel
) -> None:
    run = rounds()
    run.script((0.25, 0.25), broken=(1.0, 1.0), better=(0.5, 0.5))
    run.lab.broken = {"broken"}
    for _ in range(4):
        run.passed()
    [row] = run.proposals()
    assert (row["child_scores"], row["accepted"]) == ([0.0] * 3, False)
    assert "This response scored 0.250." in model.prompts[0]

    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.lab.broken = {SEED_TEXT}
    for _ in range(4):
        run.passed()
    assert run.state("candidate-1")["minibatch_scores"] == [0.5] * 3
    assert "the harness does not start" in model.prompts[-1] and "This response" not in model.prompts[-1]


@pytest.mark.integration
def test_a_failed_run_never_helps_the_child_on_the_minibatch(rounds) -> None:
    run = rounds()
    run.script((-0.5, 0.25), better=(1.0, 1.0))
    run.lab.broken = {"better"}
    for _ in range(4):
        run.passed()
    [row] = run.proposals()
    assert (row["parent_scores"], row["child_scores"], row["accepted"]) == ([-0.5] * 3, [-0.5] * 3, False)
    assert len(run.candidates()) == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("seed", "child", "broken", "serves"),
    [
        # The child is better where it ran, and failed on half of the tasks.
        (0.5, 0.75, "better", False),
        # A failed run does not beat a score below 0.
        (-1.0, -2.0, "better", False),
        # The harness that serves failed there: these tasks say nothing.
        (0.5, 0.75, SEED_TEXT, True),
    ],
)
def test_a_failed_validation_run_never_helps_the_child(
    rounds, seed: float, child: float, broken: str, serves: bool
) -> None:
    run = rounds()
    run.script((0.25, seed), better=(0.5, child))
    run.lab.broken = {(broken, "aime-validation-000"), (broken, "aime-validation-001")}
    for _ in range(5):
        run.passed()
    assert [row["accepted"] for row in run.proposals()] == [True]
    assert run.rules() == ("better" if serves else SEED_TEXT)


#: Ends the script after it proposed, as a lost sandbox does.
CRASH_AT_PROPOSAL = """
import os

from reef_client.recipe import Reef

asked = Reef.propose


def propose(self, artifact_id):
    asked(self, artifact_id)
    os._exit(9)


Reef.propose = propose
"""


@pytest.mark.integration
@pytest.mark.parametrize("activated", [False, True])
def test_a_repeated_attempt_proposes_only_against_the_harness_that_the_child_beat(
    rounds, tmp_path: Path, activated: bool
) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH_AT_PROPOSAL)
    environ = {"PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    for _ in range(4):
        run.passed()
    lost = run.round(
        environ=environ,
        meanwhile=lambda: run.activate({"rules.md": "of a person"}) if activated else None,
    )
    assert run.output.returncode == 9 and lost is not None and lost.attempt == 2
    again = run.passed()
    assert again.attempt == 2 and (again.candidates == ()) == activated
    assert run.rules() == ("of a person" if activated else "better")
    if activated:
        assert "the new version is not proposed" in run.output.stdout
        # The search goes on from the harness of the person.
        assert run.state()["proposed"] is None and len(run.candidates()) == 3


#: Two harnesses of a person that differ in more than their rules, and the second one without its rules.
FIRST_OF_PERSON = {"commands/check.md": "Run the tests.\n", "rules.md": "first"}
WITHOUT_RULES = {"commands/check.md": "Run the linter.\n"}
SECOND_OF_PERSON = {**WITHOUT_RULES, "rules.md": "second"}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stage", "write"),
    # Every write of the round: a later plan also imports its parent.
    [
        (stage, write)
        for stage, writes in (("base rules", 4), ("first plan", 5), ("later plan", 6))
        for write in range(1, writes + 1)
    ],
)
def test_a_person_can_activate_another_harness_after_any_write_of_a_lost_attempt(
    rounds, tmp_path: Path, stage: str, write: int
) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH)
    path = f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    other = SECOND_OF_PERSON
    if stage == "base rules":
        # Only the attempt that follows gives this harness its rules.
        other = WITHOUT_RULES
    elif stage == "first plan":
        run.passed()
    else:
        for _ in range(5):
            run.passed()
        # The parent of the next iteration is the best candidate, in the harness that a person activated.
        run.activate(FIRST_OF_PERSON)
    lost = run.round(environ={"PYTHONPATH": path, "CRASH_AFTER": str(write)}, meanwhile=lambda: run.activate(other))
    assert run.output.returncode == 9, run.output.stderr
    assert lost is not None and lost.attempt == 2
    # No action of the lost attempt stands in the way: the search goes on.
    for _ in range(3):
        run.passed()
    if stage == "base rules":
        assert run.rules() == SEED_TEXT
    else:
        assert run.rules() == "second"
    files = component_files(
        run.current.components, run.current.resolve_artifact(run.serving(), "harness")[1], "harness"
    )
    assert files.items() >= WITHOUT_RULES.items()


def cancel(run: GepaRounds) -> str:
    """Cancel the newest evaluation, which ``run.lab.open`` holds back, as a person does, and return its ID."""
    evaluation_id = run.evaluation()
    run.request("POST", f"/reef/scenarios/s/evaluations/{evaluation_id}/cancel", {})
    return evaluation_id


@pytest.mark.integration
def test_a_cancelled_evaluation_starts_again_and_the_third_one_counts(rounds) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.lab.open.clear()
    run.passed()
    run.passed()
    cancelled = cancel(run)
    run.passed()
    assert run.evaluation() != cancelled and "i0-parent-1 failed" in run.output.stdout
    run.lab.open.set()
    run.idle()
    run.lab.open.clear()
    # The child: it loses when Reef cannot run it.
    run.passed()
    for _ in range(3):
        cancel(run)
        run.passed()
    [row] = run.proposals()
    assert (row["child_scores"], row["accepted"]) == ([0.0] * 3, False)
    # The parent: the run ends.
    for _ in range(3):
        cancel(run)
        assert run.round() is not None
    run.lab.open.set()
    assert "3 evaluations of the version" in run.finished()


@pytest.mark.integration
def test_an_evaluation_waits_until_the_model_of_the_scenario_serves(rounds) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    # The first round gives the harness its base rules.
    run.passed()
    wait_for_serving(run.dispatcher, "s")
    # As when inference starts again: the scenario serves its model, and has no route to it yet.
    routes, publisher = run.dispatcher.coordination.served_models, run.dispatcher.lifecycle.publisher
    for name in list(routes.read_scenario("s")):
        routes.delete(ScenarioModel("s", name), control_lease_number=publisher.lease_number)
    waits = run.passed()
    before = run.state()["archive"]["metric_calls"]
    for _ in range(4):
        assert "model_not_ready: scenario 's' does not serve its active artifact" in run.output.stdout
        entry = run.state()["step"]["evaluations"]["parent"]
        assert (entry["tries"], entry["started"], entry["first_wait"]) == (1, False, 1)
        open_next_round(run, waits)
        waits = run.passed()
    assert run.state()["archive"]["metric_calls"] == before and run.lab.runs == []
    run.dispatcher.serving.redeploy("s")
    wait_for_serving(run.dispatcher, "s")
    open_next_round(run, waits)
    # One round starts the parent's evaluation, and the next one reflects on it.
    run.passed()
    run.passed()
    assert run.state()["step"]["phase"] == "compare" and run.lab.runs != []


@pytest.mark.integration
def test_an_evaluation_that_waits_for_the_model_does_not_wait_for_the_other_one(rounds, monkeypatch) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    evaluate, refused = recipe_evaluations.evaluate, []

    def refusing(dispatcher, evaluations, credential, body):
        # The model of the scenario loads between this call and the one of the seed's validation.
        if body["key"].endswith("-validation-1") and not refused:
            refused.append(body["key"])
            raise ModelNotReadyError("the model loads")
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    while not refused:
        waits = run.passed()
    entries = run.state()["step"]["evaluations"]
    assert not refused[0].endswith("seed-validation-1")
    assert (entries["validation"]["started"], entries["seed-validation"]["started"]) == (False, True)
    # The next round opens at a time, while the validation of the seed still runs.
    assert waits.resume is not None and waits.resume.at is not None
    open_next_round(run, waits)
    run.passed()
    step = run.state()["step"]
    assert step is None or step["evaluations"]["validation"]["started"]


@pytest.mark.integration
def test_the_run_ends_before_it_compares_the_scores_of_two_models(rounds, monkeypatch) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    # The base rules, the parent on the minibatch, and the reflection on it.
    for _ in range(3):
        run.passed()
    # The real answer: a provider's model has a name, and no artifact.
    assert run.state()["step"]["evaluations"]["parent"]["model"] == {"artifact_id": None, "name": "qwen"}
    evaluation = recipe_evaluations.evaluation
    monkeypatch.setattr(
        recipe_evaluations, "evaluation", lambda *given, **page: {**evaluation(*given, **page), "model": "another"}
    )
    assert "the scenario's model changed from qwen to another" in run.finished()
    # The child has no score, and the seed still serves.
    assert run.state()["step"]["phase"] == "compare" and len(run.candidates()) == 1


@pytest.mark.integration
def test_an_attempt_after_a_stop_still_knows_the_model_of_the_scores_that_it_finds(
    rounds, monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH)
    environ = {"PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", "CRASH_AFTER": "1"}
    evaluation, seed = recipe_evaluations.evaluation, {"model": "another", "state": "running"}

    def seed_later(dispatcher, reads, credential, script, key, **page):
        # Only the validations name their model. The child's ran on the first one and the seed's on the next one, and
        # the child's ends first.
        value = evaluation(dispatcher, reads, credential, script, key, **page)
        if "validation" not in key:
            return {**value, "model": None}
        return {**value, **seed} if "seed-validation" in key else value

    monkeypatch.setattr(recipe_evaluations, "evaluation", seed_later)
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    while (run.state()["step"] or {}).get("phase") != "validate":
        run.passed()
    # The attempt ends after it wrote the scores of the child, and before it wrote the index.
    run.round(environ=environ)
    assert run.output.returncode == 9 and [each["runs"] is None for each in run.candidates()] == [True, False]
    assert run.state()["step"]["evaluations"]["validation"]["model"] is None
    del seed["state"]
    run.round()
    assert run.candidates()[0]["runs"] is None
    assert "the scenario's model changed from qwen to another" in run.finished()


@pytest.mark.integration
def test_a_model_that_does_not_load_ends_the_run_with_its_reason(rounds, monkeypatch) -> None:
    refusal: RequestStatusError = ModelNotReadyError("the model loads")

    def refusing(dispatcher, evaluations, credential, body):
        raise refusal

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    run = rounds()
    run.set_constant("evaluations.py", "MAX_WAITS = 12", "MAX_WAITS = 2")
    run.passed()
    open_next_round(run, run.passed())
    assert "did not load in 2 rounds: model_not_ready: the model loads" in run.finished()

    # Another conflict fails the attempt: a script never uses a key for two requests.
    refusal = ActionConflictError("src used the key for another evaluate request")
    run = rounds()
    run.passed()
    run.round()
    assert run.output.returncode != 0 and "action_conflict" in run.output.stderr


@pytest.mark.integration
def test_an_evaluation_that_reef_no_longer_keeps_starts_again(rounds, monkeypatch) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    run.idle()
    gone, read = run.evaluation(), run.current.store.evaluations.read
    monkeypatch.setattr(
        run.current.store.evaluations,
        "read",
        lambda evaluation_id: None if evaluation_id == gone else read(evaluation_id),
    )
    run.passed()
    assert "i0-parent-1 is gone" in run.output.stdout and run.evaluation() != gone
    run.passed()
    assert run.state()["step"]["phase"] == "compare"


@pytest.mark.integration
def test_a_child_that_reef_refuses_and_a_reply_without_a_text_end_the_iteration(rounds) -> None:
    skill = "---\nname: solve\ndescription: Solve it.\n---\nThink.\n"
    run = rounds(components=["rules", "skill"], base_rules="")
    run.activate({"rules.md": "rules", "skills/solve/SKILL.md": skill, "config/primary.json": "{}"})
    run.lab.scores = {"rules": (0.5, 0.5), "better": (0.75, 0.75)}
    run.passed()
    # The components take turns: the rules, whose reply is empty, then the skill, whose new text holds a key.
    run.passed("```\n```")
    run.passed(f"```\nThe key is sk-{'a' * 24}\n```")
    empty, refused = run.proposals()
    assert (empty["component"], refused["component"]) == ("rules.md", "skills/solve/SKILL.md")
    assert empty["child_scores"] is refused["child_scores"] is None and "inline credential" in refused["problems"][0]
    run.passed("```\nbetter\n```")
    for _ in range(3):
        run.passed()
    assert run.rules() == "better" and run.candidates()[1]["parent"] == 0
    _, served = run.current.resolve_artifact(run.serving(), "harness")
    files = component_files(run.current.components, served, "harness")
    assert files["skills/solve/SKILL.md"] == skill and "config/primary.json" in files


@pytest.mark.integration
def test_a_version_that_waits_for_a_person_does_not_serve_and_the_search_goes_on(rounds) -> None:
    run = rounds(review=True)
    # Reef refuses the base rules too: nothing is left to search.
    assert "holds no file" in run.finished()
    assert "does not serve" in run.output.stdout

    run = rounds(review=True, base_rules="")
    seed = run.activate({"rules.md": SEED_TEXT})
    run.script((0.25, 0.25), better=(0.5, 0.5), special=(0.75, 0.75))
    for _ in range(3):
        run.passed()
    record = run.passed()
    assert record.candidates == () and "does not serve" in run.output.stdout
    assert run.serving() == seed and run.state()["archive"]["served"] == 0
    # The candidate stays in the archive, and the next child is compared with the harness that serves.
    assert run.state()["step"]["iteration"] == 1
    held = run.state("candidate-1")["artifact"]
    # A person serves it: the search goes on from the candidate, without a new seed.
    run.dispatcher.serving.activate("s", held, "harness")
    while run.state()["step"]["iteration"] == 1:
        run.passed()
    assert run.state()["archive"]["served"] == 1 and len(run.candidates()) == 3


@pytest.mark.integration
def test_a_harness_that_a_person_serves_is_a_new_seed(rounds) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5), special=(0.75, 0.75))
    for _ in range(4):
        run.passed()
    spent = run.state()["archive"]["metric_calls"]
    run.lab.scores["mine"] = (0.0, 0.0)
    mine = run.activate({"rules.md": "mine"})
    # The child is validated, and does not replace what the person serves.
    record = run.passed()
    assert record.candidates == () and run.serving() == mine
    first, child, seed = run.candidates()
    assert child["runs"] == [[0.5]] * 4 and first["runs"] == [[0.25]] * 4
    assert (seed["artifact"], seed["parent"], seed["runs"]) == ("mine", None, None)
    assert run.state()["archive"]["metric_calls"] == spent + 4 + 4 == seed["discovered_at"] + 4


@pytest.mark.integration
def test_the_script_waits_for_its_model_and_skips_what_it_refuses(rounds, model: SearchModel) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    waits = run.passed(503, 503, 503)
    assert waits.resume is not None and waits.resume.at is not None and run.state()["waited"] == [2]
    spent, cursor = run.state()["archive"]["metric_calls"], run.state()["archive"]["cursors"]
    assert (spent, cursor) == (4, [0])
    with run.dispatcher.lifecycle.access.locked("s"):
        opened = scenario_recipe_rounds(run.current, run.run.run_id)
        opened.write(replace(waits, resume=None))
    run.passed(400)
    [row] = run.proposals()
    assert row["child_scores"] is None and run.state()["archive"]["metric_calls"] == 7
    run.passed()
    assert run.state()["waited"] == [] and run.state()["step"]["phase"] == "compare"


@pytest.mark.integration
@pytest.mark.parametrize("trickling", [TRICKLING_HEADERS, TRICKLING_BODY])
def test_a_reply_that_trickles_ends_in_the_time_of_a_call_and_the_round_keeps_its_progress(
    rounds, model: SearchModel, trickling: str
) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    run.set_constant("model.py", "TIMEOUT_SECONDS = 600.0", "TIMEOUT_SECONDS = 2.0")
    waits = run.passed(trickling)
    # The script asks once: a call that took its whole time is not repeated in the same round.
    assert "no whole reply in 2 seconds" in run.output.stdout and len(model.prompts) == 1
    assert waits.resume is not None and waits.resume.at is not None
    assert (run.state()["waited"], run.state()["step"]["phase"]) == ([2], "reflect")
    with run.dispatcher.lifecycle.access.locked("s"):
        scenario_recipe_rounds(run.current, run.run.run_id).write(replace(waits, resume=None))
    run.passed()
    assert run.state()["step"]["phase"] != "reflect" and len(model.prompts) == 2


#: Gives the host ``two.test`` two addresses, as a ``sitecustomize`` module. A connection to each takes 5 seconds and
#: then fails.
TWO_ADDRESSES = """\
import select, socket

look_up = socket.getaddrinfo


def getaddrinfo(host, port, *arguments, **named):
    if host != "two.test":
        return look_up(host, port, *arguments, **named)
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in ("192.0.2.1", "192.0.2.2")]


class Socket(socket.socket):
    def connect(self, address):
        if address[0].startswith("192.0.2."):
            select.select([], [], [], 5)
            raise OSError("no route to the host")
        return super().connect(address)


socket.getaddrinfo, socket.socket = getaddrinfo, Socket
"""


@pytest.mark.integration
def test_the_time_of_a_call_covers_every_address_of_the_host(rounds, tmp_path: Path) -> None:
    (tmp_path / "sitecustomize.py").write_text(TWO_ADDRESSES)
    environ = {
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        # A proxy of the developer would take the call.
        "no_proxy": "*",
        "NO_PROXY": "*",
    }
    run = rounds(model_url="http://two.test")
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    run.set_constant("model.py", "TIMEOUT_SECONDS = 600.0", "TIMEOUT_SECONDS = 2.0")
    waits = run.round(environ=environ)
    # A call that went on to the second address would say that there is no route.
    assert run.output.returncode == 0 and "no whole reply in 2 seconds" in run.output.stdout, run.output.stderr
    assert waits is not None and waits.resume is not None and run.state()["waited"] == [2]


@pytest.mark.integration
def test_a_reply_that_breaks_off_is_asked_again(rounds, model: SearchModel) -> None:
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    # The script repeats the call in the same round, then in the next one.
    waits = run.passed(BROKEN_OFF, BROKEN_OFF, BROKEN_OFF)
    assert "no model answered" in run.output.stdout and len(model.prompts) == 3
    assert waits.resume is not None and waits.resume.at is not None and run.state()["waited"] == [2]
    open_next_round(run, waits)
    run.round(BROKEN_OFF)
    assert run.output.returncode == 0 and len(model.prompts) == 5
    assert run.state()["step"]["phase"] == "compare"


def open_next_round(run: GepaRounds, waits: RoundRecord) -> None:
    """Drop the time that the round ``waits`` set for the next one."""
    with run.dispatcher.lifecycle.access.locked("s"):
        scenario_recipe_rounds(run.current, run.run.run_id).write(replace(waits, resume=None))


@pytest.mark.integration
def test_an_iteration_ends_after_12_rounds_without_an_answer(rounds, tmp_path: Path) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH)
    path = f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    run = rounds()
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    run.set_constant("model.py", "RETRY_WAITS = (0.0, 0.0)", "RETRY_WAITS = ()")
    for number in range(2, 13):
        if number == 7:
            # An attempt that stops after it saved the wait does not count its round twice.
            lost = run.round(503, environ={"PYTHONPATH": path, "CRASH_AFTER": "1"})
            assert run.output.returncode == 9 and lost is not None and (lost.round, lost.attempt) == (7, 2)
        waits = run.passed(503)
        assert (waits.round, run.state()["waited"]) == (number, [*range(2, number + 1)])
        open_next_round(run, waits)
    run.passed(503)
    assert "no child of candidate 0: no answer in 12 rounds: the model answered with status 503" in run.output.stdout
    assert [row["child_scores"] for row in run.proposals()] == [None] and run.state()["waited"] == []


@pytest.mark.integration
# Without its own handler, ``urllib`` follows the first one with a GET, and refuses the second one.
@pytest.mark.parametrize("status", [302, 307])
def test_a_model_call_follows_no_redirect(rounds, model: SearchModel, status: int) -> None:
    elsewhere = SearchModel()
    thread = threading.Thread(target=elsewhere.serve_forever, daemon=True)
    thread.start()
    model.redirects_to = f"http://localhost:{elsewhere.server_port}/v1/chat/completions"
    try:
        run = rounds()
        run.script((0.25, 0.25), better=(0.5, 0.5))
        run.passed()
        run.passed()
        record = run.passed(status)
        assert record.finish_reason is not None and f"a redirect (HTTP {status})" in record.finish_reason
        assert (elsewhere.get_count, elsewhere.prompts) == (0, [])
    finally:
        elsewhere.shutdown()
        elsewhere.server_close()
        thread.join()


@pytest.mark.integration
def test_a_minibatch_larger_than_the_train_tasks_runs_a_task_twice(rounds) -> None:
    run = rounds(train=2, minibatch_size=3, validation_rollouts=2, max_metric_calls=40)
    run.script((0.25, 0.25), better=(0.5, 0.5))
    run.passed()
    run.passed()
    run.idle()
    minibatch = run.state()["step"]["minibatch"]
    assert sorted(set(minibatch)) == [0, 1] and len(minibatch) == 3
    for _ in range(3):
        run.passed()
    assert run.rules() == "better"
    assert run.candidates()[0]["runs"] == [[0.25, 0.25]] * 4
    # The seed's validation, the parent's and the child's minibatch, and the child's validation.
    assert run.state()["archive"]["metric_calls"] == 8 + 3 + 3 + 8
    assert "the budget of 40 metric calls is spent" in run.finished()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"held_out": ("validation",)}, "must use each task of 'aime-validation' for training alone"),
        ({"train_benchmark": "missing"}, "does not use the benchmark 'missing'"),
        ({"validation_benchmark": ""}, "set train_benchmark and validation_benchmark"),
        ({"minibatch_size": 0}, "minibatch_size and validation_rollouts must be at least 1"),
        ({"minibatch_size": "three"}, "the config value minibatch_size cannot be 'three'"),
        ({"perfect_score": None}, "the config value perfect_score cannot be None"),
        ({"components": None}, "the config value components cannot be None"),
        ({"seed": "x"}, "the config value seed cannot be 'x'"),
        ({"components": ["config"]}, "components names parts of text of the pi harness: rules, skill, command"),
        ({"base_rules": ""}, "holds no file of rules"),
        ({"model_url": "http://x", "model_api_key_env": "REEF_RECIPE_TOKEN"}, "that starts with REEF_ is Reef's"),
    ],
)
def test_a_deployment_that_cannot_run_the_method_ends_the_run_with_the_reason(rounds, options, reason) -> None:
    run = rounds(**options)
    assert reason in run.finished()
    assert run.lab.runs == []


def test_a_failed_validation_run_is_never_above_the_score_of_another_candidate() -> None:
    archive = loaded("gepa_recipe_archive", RECIPE / "src" / "archive.py").Archive(seed=0)
    archive.add_seed("seed")
    archive.record_validation(0, [[-1.0, None], [0.5, 0.5]])
    archive.record_validation(archive.add_child("child", 0, [1.0]), [[None, None], [None, 1.0]])
    assert archive.scored_runs(1) == [[-1.0, 0.0], [0.0, 1.0]] and archive.scored_runs(0) == [[-1.0, 0.0], [0.5, 0.5]]
    assert archive.fronts() == {0: {0, 1}, 1: {0, 1}}


@pytest.mark.integration
def test_a_candidate_whose_validation_gave_no_score_is_validated_again_when_a_person_activates_it(
    rounds, tmp_path: Path
) -> None:
    every_write, stopped = tmp_path / "writes", tmp_path / "stopped"
    stopped.touch()
    searches = 0
    # The first search has no stop. The next ones stop once after each of its writes.
    while searches == 0 or not set(every_write.read_text().splitlines()) <= set(stopped.read_text().splitlines()):
        assert searches <= 4, "a write of the search never came before a stop"
        run = rounds()
        run.script((0.25, 0.25), better=(0.5, 0.5), other=(0.75, 0.75), best=(1.0, 1.0))
        run.lab.broken = {("better", f"aime-validation-{number:03d}") for number in range(4)}
        # The base rules, the parent, the child, and the validation that starts and ends.
        for _ in range(5):
            run.passed()
        child = run.candidates()[1]
        assert run.rules() == SEED_TEXT and all(score is None for task in child["runs"] for score in task)
        run.lab.broken = set()
        run.dispatcher.serving.activate("s", run.state("candidate-1")["artifact"])
        # The open iteration goes on against the seed, so its child does not serve. The next one has the candidate as its
        # head.
        attempt = 0
        while run.rules() != "best":
            if searches == 0:
                assert next_round(run, every_write, stops=False) is not None
            elif attempt < 2:
                assert next_round(run, stopped, stops=True) is not None
            else:
                assert run.round() is not None
            assert run.output.returncode in (0, 9), run.output.stderr
            attempt = attempt + 1 if run.output.returncode else 0
        assert run.candidates()[1]["runs"] == [[0.5]] * 4
        # Three iterations of two minibatches and a validation, the validation of the seed, and the repeated one.
        assert run.state()["archive"]["metric_calls"] == 3 * (3 + 3 + 4) + 4 + 4
        searches += 1


def test_the_archive_draws_as_that_of_the_built_in_method() -> None:
    archive_of = loaded("gepa_recipe_archive", RECIPE / "src" / "archive.py").Archive
    keys = ["commands/a.md", "rules.md", "skills/b/SKILL.md"]
    for seed, expected in enumerate(json.loads(BUILT_IN_DRAWS.read_text())):
        script = random.Random(f"script {seed}")
        train, validation, minibatch = script.randint(1, 7), script.randint(1, 5), script.randint(1, 4)
        archive = archive_of(seed=seed)
        archive.add_seed("0")
        draws = []
        for step in range(30):
            parent, tasks = archive.plan(train, validation, minibatch)
            draws.append([parent, tasks, keys.index(archive.component(parent, keys))])
            archive.pass_component(parent, keys)
            if script.random() < 0.5:
                child = archive.add_child(str(step), parent, [1.0])
                scores = [script.choice((0.0, 0.5, 1.0)) for _ in range(validation)]
                seeds = [script.choice((0.0, 0.5, 1.0)) for _ in range(validation)]
                served, selected = archive.served, script.random() < 0.5
                if archive.candidates[served].runs is None:
                    archive.record_validation(served, [[score] for score in seeds])
                archive.record_validation(child, [[score] for score in scores])
                archive.served = child if selected else served
            # Each round reads the archive from the state again.
            archive = archive_of.from_index(
                json.loads(json.dumps(archive.to_index())),
                json.loads(json.dumps([candidate.to_json() for candidate in archive.candidates])),
            )
        assert draws == expected["draws"], seed
        assert [sorted(front) for front in archive.fronts().values()] == expected["fronts"], seed

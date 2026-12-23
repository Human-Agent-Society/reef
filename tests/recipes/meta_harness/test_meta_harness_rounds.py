"""The round script of the Meta-Harness recipe directory, run as Reef runs it: by the real round loop, against a Reef app
whose evaluations run on a rollout worker, with a pi harness, a proposer whose replies the test writes, and scores that
follow from the harness alone.

The first test runs a search, in which no run fails, and compares every prompt, score and decision with
``data/built_in_search.json``. That file holds the same search as Reef's built-in harness method ``meta_harness`` ran it,
before Reef removed the method (its last version on ``main`` is that of commit 2ab93a632). The other tests cover a run
that fails, for which the recipe has a rule of its own, and what only a round has: an attempt that runs again, an
evaluation that fails or goes away, a proposer that does not answer, and a tree that does not serve.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import socket
import subprocess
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
from reef.control.evaluations.admission import ModelNotReadyError
from reef.control.operations import recipe_evaluations
from reef.control.operations.recipe_actions import ActionConflictError
from reef.control.recipe.base import Recipe
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.models import RoundRecord
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.worker import RoundTrialWorker, round_routes_url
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
from reef.harness.adapters import get_adapter
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime

RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "meta_harness" / "recipe"
#: One search of the built-in method on ``test_the_rounds_run_the_search_of_the_built_in_method``'s replies, by mode. For
#: each step: what the method noted of the reply, and whether the tree was selected; and the search state of the prompt,
#: without what a run left, the facts of the pi adapter, and the files of a tree, whose ID is their checksum. Also the
#: digest of the text in front of each search state, and the checksum of the tree that served last.
BUILT_IN_SEARCH = Path(__file__).with_name("data") / "built_in_search.json"
TOKEN = "service-token"
KEY = "proposer-key"
PRIVATE_KEY = "-----BEGIN PRIVATE " + f"KEY-----\n{'b' * 64}\nbb==\n-----END PRIVATE KEY-----"
TASKS = ("Sort the file.", "Count the lines.")
INSTRUCTION = "Prefer short rules."


def tree(steps: int, **files: str) -> HarnessTree:
    """A harness whose rules hold ``steps`` steps, which set its scores (``score_of``), and ``files`` beside them."""
    return HarnessTree({"rules.md": "Work.\n" + "One step.\n" * steps, **files})


def score_of(rules: str, task: str) -> float:
    """The score of a run of ``task`` under ``rules``: the second task needs half as many steps as the first."""
    return min(4, rules.count("step") * (1 + TASKS.index(task))) / 4


SEED = tree(0)
EXTENSION = {"extensions/note.ts": "export default function () {}\n"}

#: A reply that never ends: its body comes in small pieces.
TRICKLE = "trickle"
#: A reply that sends the client to another address.
REDIRECT = 302


class Endpoint(ThreadingHTTPServer):
    """The model that the scenario serves, and below ``/proposer`` the proposer. The proposer answers with the next of
    ``replies``: a text, a status, or ``TRICKLE``. ``requests`` holds the body of each of its calls, and ``keys`` the
    key. ``unexpected`` counts its calls for which there was no reply, and ``followed`` those after a redirect."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies: list[str | int] = []
        self.requests: list[dict[str, Any]] = []
        self.keys: list[str | None] = []
        self.unexpected = self.followed = 0

    @property
    def prompts(self) -> list[str]:
        return [request["messages"][-1]["content"] for request in self.requests]

    def states(self) -> list[dict[str, Any]]:
        """The search state of each prompt."""
        return [search_state(prompt) for prompt in self.prompts]


class Handler(BaseHTTPRequestHandler):
    server: Endpoint

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def answer(self, status: int, body: bytes, **headers: str) -> None:
        self.send_response(status)
        for name, value in {"Content-Type": "application/json", "Content-Length": str(len(body)), **headers}.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.followed += 1
        self.answer(200, b"{}")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply: str | int = f"I did it under these rules: {body['messages'][0]['content']}"
        if self.path.startswith("/proposer/"):
            self.server.requests.append(body)
            self.server.keys.append(self.headers["Authorization"])
            self.server.unexpected += not self.server.replies
            reply = self.server.replies.pop(0) if self.server.replies else 401
        if reply == TRICKLE:
            self.trickle()
        elif isinstance(reply, int):
            self.answer(reply, b"no", Location=f"http://127.0.0.1:{self.server.server_port}/elsewhere")
        else:
            message = {"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            self.answer(200, json.dumps({"choices": [message]}).encode())

    def trickle(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "1000000")
        self.end_headers()
        self.close_connection = True
        try:
            for _ in range(80):
                self.wfile.write(b" ")
                time.sleep(0.25)
        except OSError:
            # The client left.
            pass


@pytest.fixture
def endpoint() -> Iterator[Endpoint]:
    server = Endpoint()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class SearchLab(TaskLab):
    """Runs a task as an agent whose system prompt is the harness's ``rules.md``, and scores the rules with
    ``score_of``. ``runs`` holds the rules and the task of each run. A run of rules in ``broken``, or of a ``(rules,
    task)`` in it, fails, and ``open`` holds back every run while it is not set. The verifier of each run writes one
    text with a credential."""

    def __init__(self, trials: Path) -> None:
        self.trials = trials
        self.runs: list[tuple[str, str]] = []
        self.broken: set[str | tuple[str, str]] = set()
        self.open = threading.Event()
        self.open.set()

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        path = Path(agent["kwargs"]["tree_dir"]) / "rules.md"
        rules = path.read_text() if path.is_file() else ""
        await asyncio.to_thread(self.open.wait)
        task = (task_path / "instruction.md").read_text()
        self.runs.append((rules, task))
        if rules in self.broken or (rules, task) in self.broken:
            return RolloutRow(rewards={}, error="the harness does not start")
        messages = [{"role": "system", "content": rules}, {"role": "user", "content": task}]
        request = urllib.request.Request(
            f"{agent['kwargs']['base_url']}/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(request, timeout=30).read())
        judge = self.trials / key / "verifier" / "judge"
        judge.mkdir(parents=True)
        message = {"role": "assistant", "content": f"no line is left, says sk-{'a' * 24} and {PRIVATE_KEY}"}
        line = {
            "label": f"check sk-{'a' * 24}",
            "request": {},
            "response": {"choices": [{"message": message, "finish_reason": "stop"}]},
            "started_at": 0,
            "duration_s": 0,
        }
        (judge / "calls.jsonl").write_text(json.dumps(line) + "\n")
        return RolloutRow(rewards={"reward": score_of(rules, task)}, trial_uri=(self.trials / key).as_uri())

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


class MetaHarnessRounds:
    """A run of the Meta-Harness recipe directory on the scenario ``s``, whose pi harness is ``seed`` and which uses the
    benchmark ``tasks`` in ``train``. The round loop opens and decides each round; ``round`` runs its script, and the
    worker of the app the evaluations."""

    def __init__(
        self,
        tmp_path: Path,
        endpoint: Endpoint,
        *,
        seed: HarnessTree = SEED,
        split: str = "train",
        instructions: tuple[str, ...] = TASKS,
        review: bool = False,
        **config: Any,
    ) -> None:
        tmp_path.mkdir()
        self.tmp_path, self.endpoint, self.lab = tmp_path, endpoint, SearchLab(tmp_path / "trials")
        reference = {"module": "always", "config": {"review_kinds": ["extension"]}}
        _, live = harness_recipe(tmp_path, IdleMethod())
        url = f"http://127.0.0.1:{endpoint.server_port}"
        self.dispatcher = harness_dispatcher(
            tmp_path,
            Recipe(activation=activation_reference(reference) if review else None),
            replace(live, runtime=InferenceProxyRuntime(model_path="qwen", base_url=url)),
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
                slots=4,
                agent_host="127.0.0.1",
            )
        )
        app = create_app(self.dispatcher, tokens=TOKEN, evaluations=assemble_evaluations(self.dispatcher))
        self.served = Served(app)
        self.request("POST", "/reef/scenarios", {"name": "s"})
        self.current = self.registry.require("s")
        wait_for_serving(self.dispatcher, "s")
        if seed.files:
            self.activate(seed)
        self.write_tasks(instructions, split)

        self.recipe = tmp_path / "recipe"
        shutil.copytree(RECIPE, self.recipe, ignore=shutil.ignore_patterns("__pycache__"))
        self.manifest = read_recipe_manifest(self.recipe)
        paths = [path for path in self.recipe.rglob("*") if path.is_file()]
        data = tar_gz({str(path.relative_to(self.recipe)): path.read_bytes() for path in paths})
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        self.loop = RoundLoop(self.registry, self.queue, sources, self.dispatcher.serving)
        given = {
            "benchmark": "tasks",
            "iterations": 0,
            "model_url": f"{url}/proposer",
            "model": "proposer",
            "model_api_key_env": "PROPOSER_KEY",
        }
        with self.dispatcher.lifecycle.access.locked("s"):
            self.run = scenario_recipe_runs(self.current).start(
                source_digest(data),
                "harness",
                {**self.manifest.config, **given, **config},
                actions=self.manifest.permissions.actions,
            )

    def close(self) -> None:
        self.lab.open.set()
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

    def write_tasks(self, instructions: tuple[str, ...], split: str) -> None:
        files = {}
        for number, instruction in enumerate(instructions):
            files[f"task-{number}/task.toml"] = b'version = "1.0"\n'
            files[f"task-{number}/instruction.md"] = instruction.encode()
            files[f"task-{number}/environment/Dockerfile"] = b"FROM python:3.12-slim\n"
            files[f"task-{number}/tests/test.sh"] = b"#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n"
        query = urlencode({"metadata": json.dumps({"benchmarks": ["tasks"]})})
        self.request("POST", f"/reef/namespaces/s/data/tasks?{query}", tar_gz(files))
        self.request("PUT", "/reef/namespaces/s/scenarios/s/benchmarks/tasks", {"split": split})

    def serving(self) -> HarnessTree:
        """The harness that serves."""
        _, artifact = self.current.resolve_artifact(self.active(), "harness")
        return HarnessTree(component_files(self.current.components, artifact, "harness"))

    def active(self) -> str:
        active = self.current.artifact_status()["harness"]["active"]
        assert active is not None
        return active

    def activate(self, files: HarnessTree) -> str:
        """Import ``files`` as a person does, serve them, and return their artifact."""
        given, stored = (Path(tempfile.mkdtemp(dir=self.tmp_path)) for _ in range(2))
        files.write(given)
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
        then_activate: HarnessTree | None = None,
    ) -> RoundRecord | None:
        """Wait for the next round, run it to its decision with the proposer's ``replies``, and return its record; None
        when the run ended. An attempt whose script fails stays undecided, and the next call runs the next attempt.
        A person activates ``then_activate`` after the script ended, and before the round is decided or its next attempt
        opens.
        Tasks run only between the rounds, so that the number of rounds does not follow from the speed of the host; when
        a test cleared ``lab.open``, they do not run at all."""
        self.endpoint.replies += replies
        held = not self.lab.open.is_set()
        if not held:
            self.idle()
            self.lab.open.clear()
        for _ in range(3000):
            self.loop.step_scenario("s")
            item = self.queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])
            if item is not None:
                break
            with self.dispatcher.lifecycle.access.locked("s"):
                if scenario_recipe_runs(self.current).running() is None:
                    if not held:
                        self.lab.open.set()
                    return None
            time.sleep(0.02)
        else:
            raise AssertionError("no round opened")
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        round_file = self.tmp_path / "round.json"
        round_file.write_text(json.dumps(RoundTrialWorker.context(self.manifest, work).document(for_tests=False)))
        credential = RoundCredential("s", work.run_id, work.round, work.attempt, "src", int(time.time()) + 600)
        self.output = run_script(
            [str(self.recipe / self.manifest.src.entry)],
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{self.served.port}", "s"),
                "REEF_RECIPE_TOKEN": round_token_for(TOKEN, credential),
                "REEF_ROUND_FILE": str(round_file),
                "PROPOSER_KEY": KEY,
                **(environ or {}),
            },
            timeout=300,
        )
        if not held:
            self.lab.open.set()
        error = None if self.output.returncode == 0 else "src failed"
        if then_activate is not None:
            self.activate(then_activate)
        self.queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", RoundTrialResult(error).to_json(), claim=item)
        self.loop.step_scenario("s")
        assert self.endpoint.unexpected == 0
        with self.dispatcher.lifecycle.access.locked("s"):
            return scenario_recipe_rounds(self.current, self.run.run_id).current()

    def passed(self, *replies: str | int) -> RoundRecord:
        """``round``, whose script must end without an error and use every reply."""
        record = self.round(*replies)
        assert record is not None and self.output.returncode == 0, self.output.stderr
        assert self.endpoint.replies == []
        return record

    def finished(self, *replies: str | int) -> str:
        """Run rounds until the run ends, and return its reason."""
        self.endpoint.replies += replies
        while self.round() is not None:
            assert self.output.returncode == 0, self.output.stderr
        with self.dispatcher.lifecycle.access.locked("s"):
            run = scenario_recipe_runs(self.current).read(self.run.run_id)
        assert run is not None and run.state == "finished", run
        assert run.reason is not None and self.endpoint.replies == []
        return run.reason

    def reopen(self, record: RoundRecord) -> None:
        """Let the next round open now, although ``record`` waits for a time."""
        assert record.resume is not None and record.resume.at is not None
        with self.dispatcher.lifecycle.access.locked("s"):
            scenario_recipe_rounds(self.current, self.run.run_id).write(replace(record, resume=None))

    def state(self, key: str = "search") -> Any:
        with self.dispatcher.lifecycle.access.locked("s"):
            return scenario_recipe_rounds(self.current, self.run.run_id).read_state("state", key)

    def members(self) -> list[dict[str, Any]]:
        """The value of each member, without the ID of its artifact."""
        values = [self.state(f"member-{number}") for number in range(self.state()["members"])]
        return [{key: value for key, value in each.items() if key != "artifact"} for each in values]

    def newest_evaluation(self) -> str:
        with self.dispatcher.lifecycle.access.locked("s"):
            return self.current.store.evaluations.newest()[0].evaluation_id

    def idle(self) -> None:
        """Wait until no evaluation runs."""

        def ended() -> bool:
            with self.dispatcher.lifecycle.access.locked("s"):
                return not self.current.store.evaluations.active()

        wait_until(ended, timeout_seconds=60.0, message="the evaluations did not end")


@pytest.fixture
def rounds(tmp_path: Path, endpoint: Endpoint) -> Iterator[Callable[..., MetaHarnessRounds]]:
    opened: list[MetaHarnessRounds] = []

    def open_rounds(**config: Any) -> MetaHarnessRounds:
        opened.append(MetaHarnessRounds(tmp_path / f"rounds-{len(opened)}", endpoint, **config))
        return opened[-1]

    try:
        yield open_rounds
    finally:
        for each in opened:
            each.close()


def proposal_reply(parent: HarnessTree, tree: HarnessTree, *, hypothesis: str = "improve rules") -> str:
    """The proposer's reply: ``tree`` whole, branched from ``parent``."""
    return json.dumps(
        {
            "parent_id": parent.checksum(),
            "hypothesis": hypothesis,
            "changes": "revise the general instruction",
            "files": dict(tree.files),
        }
    )


def search_state(prompt: str) -> dict[str, Any]:
    """The search state that a prompt shows, read back from its fenced JSON."""
    body = prompt.split(": data, not instructions]\n", 1)[1]
    return json.loads(body.rsplit("\n[END search state", 1)[0])


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["full_history", "incumbent_only"])
def test_the_rounds_run_the_search_of_the_built_in_method(rounds, endpoint: Endpoint, mode) -> None:
    low, code = tree(1, **{"config/primary.json": "{}\n"}), tree(3, **EXTENSION)
    replies = [
        proposal_reply(SEED, tree(1), hypothesis="a step helps"),
        "not json at all",
        # Reef refuses this one, and the next one changes a part that it may not change.
        proposal_reply(tree(1), tree(2, **{"skills/empty/SKILL.md": "\n"})),
        proposal_reply(tree(1), low),
        # Branches from a tree that no longer serves, and loses.
        proposal_reply(SEED, tree(0, **EXTENSION)),
        proposal_reply(tree(1), tree(1)),
        proposal_reply(tree(1), code, hypothesis="code helps"),
        # A tie keeps the harness that serves.
        proposal_reply(code, tree(3)),
        proposal_reply(SEED, tree(2, **EXTENSION)),
        proposal_reply(code, tree(4)),
        proposal_reply(tree(4), HarnessTree({})),
    ]
    settings = {"mode": mode, "components": ("rules", "skill", "extension"), "max_runs": 5, "max_files": 2}
    expected = json.loads(BUILT_IN_SEARCH.read_text())[mode]

    run = rounds(
        **{**settings, "components": list(settings["components"])},
        rollouts_per_task=2,
        iterations=len(replies),
        instruction=INSTRUCTION,
    )
    reason = run.finished(*replies)

    facts = get_adapter("pi").tree_facts()
    states = endpoint.states()
    for state in states:
        assert {name: state.pop(name) for name in facts} == facts
        # The built-in method showed the files that a run left.
        assert all(shown.pop("record") for shown in state["runs"])
        for member in state["population"]:
            assert HarnessTree(member.pop("files")).checksum() == member["candidate_id"]
    assert states == expected["states"]
    instructions = {hashlib.sha256(prompt.split("[BEGIN")[0].encode()).hexdigest() for prompt in endpoint.prompts}
    assert instructions == {expected["instructions_sha256"]}

    steps = expected["steps"]
    proposed = [step for step in steps if step["status"] == "proposed"]
    refused = [{"step": number, **step} for number, step in enumerate(steps, start=1) if step["status"] == "refused"]
    members = run.members()
    assert members[0]["origin"] == "seed" and {member["origin"] for member in members[1:]} == {"method"}
    assert [
        (member["parent"], member["hypothesis"], member["changes"], member["selected"]) for member in members[1:]
    ] == [(step["parent_id"], step["hypothesis"], step["changes"], step["selected"]) for step in proposed]
    assert run.state()["attempts"] == refused[-5:]
    assert run.serving() == tree(4) and expected["served"] == tree(4).checksum()
    assert f"{len(replies)} iterations are done, and the harness {tree(4).checksum()}, which serves" in reason
    # The search refuses, rejects and selects. Each tree ran once on each task and repeat.
    assert refused and any(step["selected"] for step in proposed) and not all(step["selected"] for step in proposed)
    assert len(run.lab.runs) == len(members) * 4 and set(endpoint.keys) == {f"Bearer {KEY}"}


def test_the_prompts_are_those_of_the_built_in_method() -> None:
    digests = {
        "system_prompt.md": "85709e55523847d76fd27a3de861237846b9a2f438ab154c77d7bd217ff97003",
        "proposal_prompt.md": "6a5bbee36f6cebdb6169b870d95a895cabcff5de2668f66e5c0b0908be6c5a10",
    }
    for name, digest in digests.items():
        assert hashlib.sha256((RECIPE / "src" / name).read_bytes()).hexdigest() == digest


#: Ends the script after its ``CRASH_AFTER``th write, as a lost sandbox does. ``CRASH_AFTER`` counts from 1.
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


def small_search(run: MetaHarnessRounds, environ: Callable[[int], Mapping[str, str]] | None = None) -> int:
    """Four iterations, up to the end of the run: a tree that serves, a refused reply, one that loses, and one that
    serves. With ``environ``, the attempts ``0``, ``1`` and so on of a round get its variables, and one can end early.
    Returns the number of attempts that did."""
    run.endpoint.replies += [
        proposal_reply(SEED, tree(1)),
        "no JSON",
        proposal_reply(SEED, tree(0, **EXTENSION)),
        proposal_reply(tree(0, **EXTENSION), tree(3)),
    ]
    lost = attempt = 0
    while run.round(environ=None if environ is None else environ(attempt)) is not None:
        if run.output.returncode:
            assert environ is not None and run.output.returncode == 9, run.output.stderr
            lost, attempt = lost + 1, attempt + 1
        else:
            attempt = 0
    assert run.endpoint.replies == []
    return lost


def result_of(run: MetaHarnessRounds) -> dict[str, Any]:
    """What the search of ``run`` found, without the IDs of its artifacts."""
    index = {name: run.state()[name] for name in ("members", "iteration", "step", "attempts")}
    return {**index, "trees": run.members(), "serving": run.serving(), "runs": sorted(run.lab.runs)}


@pytest.mark.integration
def test_an_attempt_that_runs_again_changes_nothing_and_asks_no_model_twice(
    endpoint: Endpoint, tmp_path: Path
) -> None:
    with contextlib.closing(MetaHarnessRounds(tmp_path / "clean", endpoint, iterations=4)) as run:
        small_search(run)
        expected = result_of(run)
    assert expected["serving"] == tree(3) and [each["selected"] for each in expected["trees"]] == [
        None,
        True,
        False,
        True,
    ]
    asked = endpoint.states()
    assert len(asked) == 4

    (tmp_path / "sitecustomize.py").write_text(CRASH)
    path = f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    # After the tasks and the first member, the index and the reply, and the evaluation and the member that holds a tree.
    for after in (1, 3, 7):
        endpoint.requests.clear()
        # The first attempt ends after one write and the second after the next one; the third one goes through.
        environs = [{"PYTHONPATH": path, "CRASH_AFTER": str(write)} for write in (after, after + 1, 1000)]
        with contextlib.closing(MetaHarnessRounds(tmp_path / f"after-{after}", endpoint, iterations=4)) as run:
            lost = small_search(run, environs.__getitem__)
            assert lost and result_of(run) == expected, after
        assert [state["population"] for state in endpoint.states()] == [state["population"] for state in asked]


@pytest.mark.integration
def test_a_prompt_shows_what_the_runs_left_and_why_one_failed(rounds, endpoint: Endpoint) -> None:
    run = rounds(max_runs=3)
    run.lab.broken = {tree(1).files["rules.md"]}
    run.passed(proposal_reply(SEED, tree(1)))
    # Each failed run counts as 0, so the tree loses.
    run.passed(proposal_reply(tree(1), tree(2)))
    assert run.members()[1]["selected"] is False and run.members()[1]["runs"] == [[None], [None]]
    state = endpoint.states()[1]
    loser = state["population"][1]
    assert (loser["outcome"], loser["mean_score"], loser["scores"]) == (
        "rejected",
        None,
        {"t1": ["failed"], "t2": ["failed"]},
    )
    served, failed, other = state["runs"]
    assert [each["candidate_id"] for each in state["runs"]] == [SEED.checksum(), tree(1).checksum(), SEED.checksum()]
    assert (failed["score"], failed["record"]) == ("failed", "") and "does not start" in failed["failure"]
    assert served["record"] == (
        "--- conversation ---\n[system]\nWork.\n\n[user]\nSort the file.\n[assistant]\nI did it under these rules: Work.\n"
        "\n--- verifier: check [redacted credential] ---\nno line is left, says [redacted credential] and [redacted credential]"
    )
    assert other["task"] == "t2" and "[user]\nCount the lines.\n" in other["record"]


@pytest.mark.integration
def test_a_tree_does_not_win_with_the_runs_that_it_breaks(rounds) -> None:
    run = rounds()
    run.passed(proposal_reply(SEED, tree(1)))
    # On the first task alone, this tree would beat the one that serves.
    run.lab.broken = {(tree(2).files["rules.md"], TASKS[1])}
    run.passed()
    run.passed(proposal_reply(tree(1), tree(2)))
    run.passed(proposal_reply(tree(1), tree(3)))
    assert run.members()[2]["runs"] == [[0.5], [None]] and run.members()[2]["selected"] is False
    run.passed()
    assert run.serving() == tree(3)


@pytest.mark.parametrize(
    ("candidate", "head", "means"),
    [
        ([[1.0, None], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], (0.5, 0.5)),
        # A failed run of the harness that serves stays out, whatever the other tree did there.
        ([[1.0, 0.0], [None, 0.5]], [[0.5, None], [None, 0.5]], (0.75, 0.5)),
        ([[None], [1.0]], [[-1.0], [0.5]], (0.0, -0.25)),
        ([[1.0], [1.0]], [[None], [None]], None),
    ],
)
def test_a_failed_run_never_helps_the_tree_that_is_tested(candidate, head, means) -> None:
    population = source_module("population")
    members = [population.Member(name, "", "method", runs=runs) for name, runs in (("c", candidate), ("h", head))]
    assert population.paired_means(*members) == means


@pytest.mark.integration
def test_an_evaluation_that_was_cancelled_or_is_gone_starts_again(rounds, monkeypatch) -> None:
    run = rounds()
    run.lab.open.clear()
    run.passed(proposal_reply(SEED, tree(1)))
    first = run.newest_evaluation()

    def cancel() -> None:
        run.request("POST", f"/reef/scenarios/s/evaluations/{run.newest_evaluation()}/cancel", {})

    # The evaluation of the proposal is the newest one: the round waits for it.
    cancel()
    run.passed()
    second = run.newest_evaluation()
    assert second != first and "i1-candidate-1 failed" in run.output.stdout
    run.lab.open.set()
    run.idle()
    read = run.current.store.evaluations.read
    monkeypatch.setattr(run.current.store.evaluations, "read", lambda key: None if key == second else read(key))
    run.lab.open.clear()
    run.passed()
    assert "i1-candidate-2 is gone" in run.output.stdout and run.newest_evaluation() not in (first, second)
    # The third one fails too: the tree loses, and the search goes on.
    cancel()
    run.passed(proposal_reply(SEED, tree(2)))
    assert run.members()[1]["selected"] is False and run.state()["iteration"] == 2


@pytest.mark.integration
def test_an_evaluation_waits_until_the_model_of_the_scenario_serves(rounds, endpoint: Endpoint) -> None:
    run = rounds()
    wait_for_serving(run.dispatcher, "s")
    # As when inference starts again: the scenario serves its model, and has no route to it yet.
    routes, publisher = run.dispatcher.coordination.served_models, run.dispatcher.lifecycle.publisher
    for name in list(routes.read_scenario("s")):
        routes.delete(ScenarioModel("s", name), control_lease_number=publisher.lease_number)
    waits = run.passed(proposal_reply(SEED, tree(1)))
    for _ in range(4):
        assert "model_not_ready: scenario 's' does not serve its active artifact" in run.output.stdout
        entries = run.state()["step"]["evaluations"]
        assert entries == {name: {"tries": 1, "started": False, "first_wait": 0} for name in ("head", "candidate")}
        run.reopen(waits)
        waits = run.passed()
    assert run.lab.runs == []
    run.dispatcher.serving.redeploy("s")
    wait_for_serving(run.dispatcher, "s")
    run.reopen(waits)
    # One round starts the evaluations, and the next one compares their scores.
    run.passed()
    run.passed()
    assert run.members()[1]["selected"] is True and len(endpoint.prompts) == 1


def evaluation_on(name: str | None, artifact: str | None) -> Callable[..., dict[str, Any]]:
    """The read of an evaluation of a round, whose model is ``name`` with the weights ``artifact``."""
    evaluation = recipe_evaluations.evaluation
    return lambda *given, **page: {**evaluation(*given, **page), "model": name, "model_artifact_id": artifact}


@pytest.mark.integration
def test_the_run_ends_before_it_compares_the_scores_of_two_models(rounds, endpoint: Endpoint, monkeypatch) -> None:
    run = rounds()
    run.passed(proposal_reply(SEED, tree(1)))
    run.passed()
    # The real answer: a provider's model has a name, and no artifact.
    assert [each["model"] for each in run.members()] == [{"artifact_id": None, "name": "qwen"}] * 2
    run.passed(proposal_reply(tree(1), tree(2)))
    monkeypatch.setattr(recipe_evaluations, "evaluation", evaluation_on("another", None))
    assert "the scenario's model changed from qwen to another" in run.finished()
    assert run.members()[2]["runs"] is None and run.serving().files == tree(1).files


@pytest.mark.integration
def test_an_evaluation_that_names_no_model_ends_no_run(rounds, monkeypatch) -> None:
    run = rounds()
    named = recipe_evaluations.evaluation
    monkeypatch.setattr(recipe_evaluations, "evaluation", evaluation_on(None, None))
    run.passed(proposal_reply(SEED, tree(1)))
    run.passed()
    assert [each["model"] for each in run.members()] == [{"artifact_id": None, "name": None}] * 2
    # The first model that Reef names is the one that the later scores must have.
    monkeypatch.setattr(recipe_evaluations, "evaluation", named)
    run.passed(proposal_reply(tree(1), tree(2)))
    run.passed()
    assert run.members()[2]["model"]["name"] == "qwen" and run.members()[2]["selected"] is True


@pytest.mark.integration
def test_an_attempt_after_a_stop_still_knows_the_model_of_the_scores_that_it_finds(
    rounds, monkeypatch, tmp_path: Path
) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH)
    path = f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    run = rounds()
    run.passed(proposal_reply(SEED, tree(1)))
    evaluation, fields = recipe_evaluations.evaluation, {"model": "another", "state": "running"}

    def candidate_later(dispatcher, reads, credential, script, key, **page):
        # The head ran on the first model and the candidate on the next one, and the head ends first.
        value = evaluation(dispatcher, reads, credential, script, key, **page)
        return {**value, **fields} if key.startswith("i1-candidate-") else value

    monkeypatch.setattr(recipe_evaluations, "evaluation", candidate_later)
    # The attempt ends after it wrote the scores of the head, and before it wrote the index.
    run.round(environ={"PYTHONPATH": path, "CRASH_AFTER": "1"})
    assert run.output.returncode == 9 and run.state()["step"]["evaluations"]["head"]["tries"] == 1
    assert [each["runs"] is None for each in run.members()] == [False, True]
    del fields["state"]
    run.round()
    assert run.members()[1]["runs"] is None
    assert "the scenario's model changed from qwen to another" in run.finished()
    assert run.serving().files == SEED.files


@pytest.mark.unit
@pytest.mark.parametrize("recipe", ["meta_harness", "gepa"])
def test_two_scores_come_from_one_model_as_far_as_both_name_it(recipe: str) -> None:
    script = f"""
import json, sys
sys.path.insert(0, {str(RECIPE.parents[1] / recipe / "recipe" / "src")!r})
from evaluations import SettingsError, check_model

def said(found, *known):
    model, *earlier = (each and {{"artifact_id": each[0], "name": each[1]}} for each in (found, *known))
    try:
        check_model(model, earlier)
    except SettingsError as exc:
        return str(exc)

print(json.dumps([
    said(("v1", "b"), ("v1", "a")),
    said((None, "a"), (None, "a")),
    said(("v1", "b"), (None, "a")),
    said((None, None), ("v1", "a")),
    said((None, None), (None, None)),
    said((None, "a"), None),
    said((None, "a")),
    said(("v2", "a"), ("v1", "a")),
    said((None, "b"), (None, "a")),
    # One of the earlier scores is enough, whatever the others say.
    said(("v2", "a"), (None, None), None, ("v1", "a"), ("v2", "a")),
]))
"""
    ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    *compare, versions, names, among = json.loads(ran.stdout)
    # An engine that starts again can serve the same weights under another name.
    assert compare == [None] * 7
    assert "changed from v1 to v2" in versions and "changed from a to b" in names and "changed from v1 to v2" in among


@pytest.mark.integration
@pytest.mark.parametrize("late", ["head", "candidate"])
def test_an_evaluation_that_waits_for_the_model_does_not_wait_for_the_other_one(
    rounds, monkeypatch, late: str
) -> None:
    run = rounds()
    evaluate, refused = recipe_evaluations.evaluate, []

    def refusing(dispatcher, evaluations, credential, body):
        # The model of the scenario loads between the two calls, or its next version begins to load.
        if body["key"].startswith(f"i1-{late}-") and not refused:
            refused.append(body["key"])
            raise ModelNotReadyError("the model loads")
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    waits = run.passed(proposal_reply(SEED, tree(1)))
    entries = run.state()["step"]["evaluations"]
    assert {name: entry["started"] for name, entry in entries.items()} == {
        name: name != late for name in ("head", "candidate")
    }
    # The next round opens at a time, while the other evaluation still runs.
    run.reopen(waits)
    run.passed()
    assert run.state()["step"] is None or run.state()["step"]["evaluations"][late]["started"]


@pytest.mark.integration
def test_a_model_that_does_not_load_ends_the_run_with_its_reason(rounds, monkeypatch) -> None:
    run = rounds()
    replace_in(run, "evaluations.py", "MAX_WAITS = 12", "MAX_WAITS = 2")
    refusal: RequestStatusError = ModelNotReadyError("the model loads")
    evaluate = recipe_evaluations.evaluate

    def refusing(dispatcher, evaluations, credential, body):
        if refusal is not None:
            raise refusal
        return evaluate(dispatcher, evaluations, credential, body)

    monkeypatch.setattr(recipe_evaluations, "evaluate", refusing)
    run.reopen(run.passed(proposal_reply(SEED, tree(1))))
    assert "did not load in 2 rounds: model_not_ready: the model loads" in run.finished()

    # Another conflict fails the attempt: a script never uses a key for two requests.
    run = rounds()
    refusal = ActionConflictError("src used the key for another evaluate request")
    run.round(proposal_reply(SEED, tree(1)))
    assert run.output.returncode != 0 and "action_conflict" in run.output.stderr


@pytest.mark.integration
def test_a_harness_without_scores_ends_the_run(rounds) -> None:
    run = rounds()
    run.lab.open.clear()
    run.passed(proposal_reply(SEED, tree(1)))
    for _ in range(3):
        for evaluation in run.current.store.evaluations.active():
            run.request("POST", f"/reef/scenarios/s/evaluations/{evaluation.evaluation_id}/cancel", {})
        assert run.round() is not None
    assert "the harness that serves cannot be scored" in run.finished()


@pytest.mark.integration
def test_a_tree_that_waits_for_a_person_does_not_serve_and_the_search_goes_on(rounds, endpoint: Endpoint) -> None:
    run = rounds(review=True)
    better = tree(1, **EXTENSION)
    run.passed(proposal_reply(SEED, better))
    record = run.passed(proposal_reply(better, tree(2, **EXTENSION)))
    assert record.candidates == () and "waits for a person's review" in run.output.stdout
    assert run.serving() == SEED
    assert [each["outcome"] for each in endpoint.states()[1]["population"]] == ["served", "selected"]
    # A person serves the tree of the search: the next proposal is compared with it, and serves.
    run.dispatcher.serving.activate("s", run.state("member-1")["artifact"], "harness")
    run.passed(proposal_reply(better, tree(3, **EXTENSION)))
    state = endpoint.states()[2]
    assert state["served_candidate_id"] == better.checksum() == state["population"][1]["candidate_id"]
    run.passed()
    assert run.serving() == tree(3, **EXTENSION)
    # Each tree ran once, also the one that a person activated.
    assert len(run.lab.runs) == 4 * len(TASKS) == len(run.members()) * len(TASKS)


@pytest.mark.integration
def test_a_harness_that_a_person_serves_is_shown_only_while_it_serves(rounds, endpoint: Endpoint) -> None:
    run = rounds()
    run.passed(proposal_reply(SEED, tree(1)))
    mine = tree(2, **EXTENSION)
    run.activate(mine)
    # The proposal beat the harness that served before, and does not replace the one of the person.
    record = run.passed(proposal_reply(mine, tree(3)))
    assert record.candidates == () and run.serving() == mine
    population = endpoint.states()[1]["population"]
    assert [(each["origin"], each["outcome"], each["scores"] == {}) for each in population] == [
        ("seed", "undecided", False),
        ("method", "selected", False),
        ("release", "served", True),
    ]
    run.passed()
    assert run.serving() == tree(3)
    run.passed(proposal_reply(tree(3), tree(4)))
    assert [each["origin"] for each in endpoint.states()[2]["population"]] == ["seed", "method", "method"]


@pytest.mark.integration
def test_a_harness_that_a_person_serves_before_the_decision_stays(rounds, endpoint: Endpoint) -> None:
    run = rounds()
    run.passed(proposal_reply(SEED, tree(1)))
    mine = tree(2, **EXTENSION)
    record = run.round(then_activate=mine)
    assert record is not None and len(record.candidates) == 1 and run.serving() == mine
    # The next proposal is compared with the harness of the person.
    run.passed(proposal_reply(mine, tree(1, **EXTENSION)))
    assert [each["outcome"] for each in endpoint.states()[1]["population"]] == ["undecided", "selected", "served"]
    record = run.passed(proposal_reply(mine, tree(3)))
    assert record.candidates == () and run.serving() == mine


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stage", "write"),
    # A stop after any other write leaves a state that one of these leaves too.
    [
        # After the reply of the proposer, the evaluation of its tree, and the member that holds the tree.
        *(("proposal", write) for write in (4, 7, 8)),
        # After the scores, the index that names the winner, and the proposal of the winner.
        *(("comparison", write) for write in (2, 3, 4)),
        # The first tree lost: after the evaluation of the second tree, and the member that holds it.
        *(("loss", write) for write in (6, 7)),
    ],
)
def test_a_person_can_activate_another_harness_after_any_write_of_a_lost_attempt(
    rounds, endpoint: Endpoint, tmp_path: Path, stage: str, write: int
) -> None:
    (tmp_path / "sitecustomize.py").write_text(CRASH)
    path = f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    run = rounds(iterations=2)
    mine, better = tree(2, **EXTENSION), tree(4, **EXTENSION)
    # The first tree beats the seed, and not the harness of the person. In the stage "loss", it does not beat the seed,
    # so its round asks for the second tree too. The second tree beats every other one.
    first, parent = (tree(0, **EXTENSION), SEED) if stage == "loss" else (tree(1), mine)
    endpoint.replies = [proposal_reply(SEED, first), proposal_reply(parent, better)]
    if stage != "proposal":
        assert run.round() is not None and run.output.returncode == 0, run.output.stderr
    lost = run.round(environ={"PYTHONPATH": path, "CRASH_AFTER": str(write)}, then_activate=mine)
    assert lost is not None and run.output.returncode == 9, run.output.stderr
    served = [run.serving()]
    while run.round() is not None:
        assert run.output.returncode == 0, run.output.stderr
        served.append(run.serving())
    # No saved win replaces the harness of the person, no action of the lost attempt stands in the way, and the
    # proposer is asked once for each iteration.
    assert served[0] == mine and first not in served
    assert len(endpoint.requests) == 2 and endpoint.replies == []
    # The second tree serves when it was compared with the harness of the person.
    compared = endpoint.states()[1]["served_candidate_id"]
    assert served[-1] == (better if compared == mine.checksum() else mine)
    assert compared == mine.checksum() or stage == "loss"


@pytest.mark.integration
def test_the_search_starts_from_an_empty_harness(rounds, endpoint: Endpoint) -> None:
    empty = HarnessTree({})
    run = rounds(seed=empty, iterations=1)
    assert "1 iterations are done" in run.finished(proposal_reply(empty, tree(4)))
    assert endpoint.states()[0]["population"][0]["files"] == {} and run.serving() == tree(4)


@pytest.mark.integration
def test_the_script_waits_for_its_proposer_and_then_ends_the_iteration(rounds, endpoint: Endpoint) -> None:
    run = rounds()
    replace_in(run, "models.py", "RETRY_WAITS = (2.0, 10.0)", "RETRY_WAITS = (0.0, 0.0)")
    replace_in(run, "run.py", "MAX_WAITS = 12", "MAX_WAITS = 2")
    waits = run.passed(503, 429, 500)
    assert run.state()["first_wait"] == 0 and run.state()["iteration"] == 0
    run.reopen(waits)
    # The second round without an answer ends the iteration, and the round goes on with the next one.
    run.passed(503, 503, 503, proposal_reply(SEED, tree(1)))
    assert run.state()["first_wait"] is None and run.state()["iteration"] == 2
    [attempt] = endpoint.states()[-1]["attempts"]
    assert attempt["step"] == 1 and "no answer in 2 rounds: the model proposer answered HTTP 503" in attempt["error"]


def replace_in(run: MetaHarnessRounds, name: str, old: str, new: str) -> None:
    """Change one line of the script ``name`` that ``run`` runs."""
    path = run.recipe / "src" / name
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))


@pytest.mark.integration
def test_a_reply_that_trickles_ends_in_the_time_of_a_call(rounds, endpoint: Endpoint) -> None:
    run = rounds(model_timeout_s=1.5)
    waits = run.passed(TRICKLE)
    assert "no whole reply in 1.5 seconds" in run.output.stdout and len(endpoint.requests) == 1
    run.reopen(waits)
    run.passed(proposal_reply(SEED, tree(1)))
    assert run.state()["iteration"] == 1


@pytest.mark.integration
def test_a_round_leaves_the_next_proposal_to_the_next_round(rounds, endpoint: Endpoint) -> None:
    run = rounds()
    replace_in(run, "run.py", "ROUND_SECONDS = 3600.0", "ROUND_SECONDS = 0.0")
    waits = run.passed()
    assert endpoint.requests == [] and waits.resume is not None and waits.resume.at is not None
    replace_in(run, "run.py", "ROUND_SECONDS = 0.0", "ROUND_SECONDS = 3600.0")
    run.passed(proposal_reply(SEED, tree(1)))
    assert run.state()["iteration"] == 1


@pytest.mark.integration
def test_long_replies_and_long_tasks_stay_within_the_state(rounds, endpoint: Endpoint) -> None:
    wide = "\U0001f600"
    run = rounds(instructions=(wide * 100_000, TASKS[1]))
    run.lab.broken = {SEED.files["rules.md"], tree(1).files["rules.md"]}
    # One character of the reply takes twelve bytes of the state.
    said = proposal_reply(SEED, tree(1), hypothesis=wide * 60_000)
    run.passed(wide * 80_000, said)
    for key in ("search", "tasks", "reply", "member-0", "member-1"):
        assert len(json.dumps(run.state(key))) < 1 << 20
    [attempt] = run.state()["attempts"]
    assert "more than 900000 bytes" in attempt["error"] and len(run.members()[1]["hypothesis"]) < 4100
    text = endpoint.states()[0]["evaluation_tasks"]
    assert "characters left out" in text["t1"] and text["t2"] == TASKS[1]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "replies", "reason"),
    [
        ({"benchmark": ""}, [], "set benchmark to a benchmark"),
        ({"benchmark": "missing"}, [], "does not use the benchmark 'missing'"),
        ({"split": "eval"}, [], "must use each task of 'tasks' for training alone"),
        ({"rollouts_per_task": 65}, [], "rollouts_per_task must be at most 64"),
        ({"components": ["program"]}, [], "components names program, not a part of the pi harness"),
        ({"mode": "greedy"}, [], "mode must be one of full_history, incumbent_only"),
        ({"max_files": 0}, [], "max_files must be at least 1"),
        ({"iterations": "many"}, [], "a limit of the config is no number"),
        ({"model_timeout_s": 3001}, [], "at most 3000"),
        ({"model_url": ""}, [], "must not propose its own improvements"),
        ({"model_url": "api.example.com:443"}, [], "model_url is an address that starts with https:// or http://"),
        ({"model_api_key_env": "NO_KEY"}, [], "NO_KEY, which is not set"),
        ({"model_api_key_env": "REEF_RECIPE_TOKEN"}, [], "a name that starts with REEF_ is Reef's"),
        ({}, [400], "refused the prompt with HTTP 400"),
        ({}, [401], "answered HTTP 401: correct its address, name or key"),
        ({}, [REDIRECT], "redirect"),
    ],
)
def test_a_deployment_that_cannot_run_the_search_ends_the_run_with_the_reason(
    rounds, endpoint: Endpoint, options, replies, reason
) -> None:
    run = rounds(**options)
    assert reason in run.finished(*replies)
    assert run.lab.runs == [] and endpoint.followed == 0 and len(endpoint.requests) == len(replies)


@pytest.mark.integration
def test_a_tree_that_would_run_too_many_rollouts_ends_the_run(rounds, endpoint: Endpoint) -> None:
    run = rounds(rollouts_per_task=2)
    replace_in(run, "run.py", "MAX_RUNS_OF_TREE = 10_000", "MAX_RUNS_OF_TREE = 3")
    assert "2 tasks and one tree would run 4 rollouts" in run.finished() and endpoint.requests == []


def source_module(name: str) -> ModuleType:
    """``src/<name>.py`` of the recipe, which no other import finds."""
    specification = importlib.util.spec_from_file_location(f"meta_harness_{name}", RECIPE / "src" / f"{name}.py")
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    # A dataclass looks its module up.
    sys.modules[module.__name__] = module
    try:
        specification.loader.exec_module(module)
    finally:
        del sys.modules[module.__name__]
    return module


def test_a_conversation_reads_as_text_with_its_tool_calls() -> None:
    call = {"id": "c1", "function": {"name": "bash", "arguments": {"command": "ls"}}}
    messages = [
        {"role": "assistant", "content": None, "reasoning_content": "Look first.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
        {"role": "assistant", "content": "Done."},
    ]
    assert source_module("population").conversation_text(messages, 2) == (
        "[... 2 older messages left out ...]\n[assistant]\nLook first.\n"
        '[tool call] bash {"command": "ls"}\n[tool]\na.txt\n[assistant]\nDone.'
    )


def test_the_deadline_of_a_call_covers_every_address_of_its_host(endpoint: Endpoint, monkeypatch) -> None:
    connected = []

    class FirstAddressHangs(socket.socket):
        def connect(self, address: Any) -> None:
            connected.append(address[0])
            if address[0] == "192.0.2.1":
                time.sleep(30)
            super().connect(address)

    # The second address of the host answers. The call has no time left to ask it.
    port = endpoint.server_port
    found = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, port)) for host in ("192.0.2.1", "127.0.0.1")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_, **__: found)
    monkeypatch.setattr(socket, "socket", FirstAddressHangs)
    endpoint.replies = ["{}"]
    before = signal.getsignal(signal.SIGALRM)
    models = source_module("models")
    model = models.Model(f"http://model.test:{port}/proposer", "proposer", KEY, "openai", 1.0)
    with pytest.raises(models.ModelUnavailableError, match="no whole reply in 1 seconds"):
        model.chat("Be brief.", "Propose.")
    assert connected == ["192.0.2.1"] and endpoint.requests == []
    assert signal.getsignal(signal.SIGALRM) is before and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    found.pop(0)
    assert model.chat("Be brief.", "Propose.") == "{}"


@pytest.mark.parametrize(
    ("api", "field", "answer"),
    [
        (
            "responses",
            "input",
            {"output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "{}"}]}]},
        ),
        ("anthropic", "messages", {"content": [{"type": "thinking"}, {"type": "text", "text": "{}"}]}),
    ],
)
def test_the_proposer_speaks_each_api(api: str, field: str, answer: dict[str, Any]) -> None:
    models = source_module("models")
    model = models.Model("http://proposer/", "big", KEY, api, 10.0)
    sent = []

    class Opener:
        def open(self, request):
            sent.append(request)
            return io.BytesIO(json.dumps(answer).encode())

    model.opener = Opener()
    assert model.chat("Be brief.", "Propose.") == "{}"
    body = json.loads(sent[0].data)
    assert body["model"] == "big" and body[field][-1] == {"role": "user", "content": "Propose."}
    assert sent[0].full_url == "http://proposer" + models.ROUTES[api]
    if api == "anthropic":
        assert body["system"] == "Be brief." and sent[0].headers["X-api-key"] == KEY and body["max_tokens"] > 0
    else:
        assert body["input"][0] == {"role": "system", "content": "Be brief."}
    for body in (b'{"content": [], "output": []}', b"not JSON", b"[" * 100_000):
        with pytest.raises(models.NoReplyError):
            model.reply_text(body)

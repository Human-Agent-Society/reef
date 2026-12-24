"""The scripts of the Reefine recipe directory, run as Reef runs them: by the real round loop, against a Reef app whose
evaluations run on a rollout worker, with a pi harness. A scripted method stands for the model's answer to a request,
and a scripted task runner for pi on the health task.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import runpy
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from tests.support.harness_jobs import IdleMethod, harness_jobs
from tests.support.harness_service import harness_dispatcher
from tests.support.polling import became_true, wait_until
from tests.support.records import inference
from tests.support.script_process import run_script
from tests.support.served_app import Served
from tests.support.serving import wait_for_serving

from reef.control.api.app import assemble_evaluations, create_app
from reef.control.recipe.rounds.loop import RoundLoop
from reef.control.recipe.rounds.store import scenario_recipe_runs
from reef.control.recipe.rounds.worker import RoundTrialWorker, round_routes_url
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.control.scenario.snapshot_files import component_files
from reef.core.http.auth import ClientCredential, RoundCredential, client_token_for, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema
from reef.core.recipe_rounds.round_values import RoundCheckResult
from reef.core.work.evaluation import RECIPE_ROUND_KIND_CONTRACT
from reef.core.work.queue import WorkItem
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundTrialResult
from reef.deploy.recipe_cli import pack_recipe_directory
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.harbor.rollouts import RolloutRow, TaskLab
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.train.harness_backend.contract import HarnessJob
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod

RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "beta" / "reefine" / "recipe"
EXAMPLES = RECIPE.parent / "examples"
TOKEN = "service-token"
EXTENSION = "extensions/speak.ts"
EXTENSION_TEXT = "export default function (pi) {}\n"
#: The files that a job writes, with None for one that it removes; or the error with which it ends.
Answer = Mapping[str, str | None] | Exception


class ScriptedMethod:
    """Stands for ``ReefineMethod.run``. ``answers`` maps the text of a request to what its job does. ``jobs`` holds
    the text, the files that the job started from, and the number of its traces, for each job that ran. A job ends only
    while ``may_end`` is set."""

    def __init__(self) -> None:
        self.answers: dict[str, Answer] = {}
        self.jobs: list[tuple[str, dict[str, str], int]] = []
        self.trial_timeouts: list[float] = []
        self.may_end = threading.Event()
        self.may_end.set()

    def run(self, method: ReefineMethod, job: HarnessJob) -> None:
        request, tree = job.workspace.request(), job.workspace.tree()
        assert request is not None
        self.jobs.append((request.text, dict(tree.files), len(job.workspace.traces())))
        self.trial_timeouts.append(method.trial_timeout_s)
        assert self.may_end.wait(60), "the test did not let the job end"
        answer = self.answers[request.text]
        if isinstance(answer, Exception):
            raise answer
        files = {**tree.files, **answer}
        job.workspace.write_tree(HarnessTree({path: text for path, text in files.items() if text is not None}))
        job.workspace.write_output(summary=f"Design for {request.text}")


class OneReply(BaseHTTPRequestHandler):
    """The model of the scenario: it answers each call with the same text."""

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        choice = {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
        answer = json.dumps({"choices": [choice]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)


class HealthLab(TaskLab):
    """Runs the health task. A harness whose rules hold ``BREAKS`` scores 0, one whose rules hold ``CRASHES`` has no
    score, and one whose rules hold ``AWAY`` has none in the first run. ``runs`` holds
    the rules of each run and the task's instruction.
    """

    def __init__(self) -> None:
        self.runs: list[tuple[str, str]] = []

    async def run(self, task_path, agent, *, key, tags, overrides) -> RolloutRow:
        rules = Path(agent["kwargs"]["tree_dir"]) / "rules.md"
        text = rules.read_text() if rules.exists() else ""
        self.runs.append((text, (task_path / "instruction.md").read_text()))
        if "AWAY" in text and len(self.runs) == 1:
            return RolloutRow(rewards={}, error="the model is away")
        if "CRASHES" in text:
            return RolloutRow(rewards={}, error="pi does not start")
        # A run without a model call gives no score.
        call = urllib.request.Request(
            f"{agent['kwargs']['base_url']}/v1/chat/completions",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "health"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        await asyncio.to_thread(lambda: urllib.request.urlopen(call, timeout=30).read())
        return RolloutRow(rewards={"reward": 0.0 if "BREAKS" in text else 1.0})

    async def build_environment(self, task_path, *, overrides) -> str:
        return ""


class ReefineRounds:
    """A run of the recipe directory on the scenario ``s``, which has an empty pi harness. The round loop opens and
    decides each round; ``attempt`` runs its two scripts, and the worker of the app the evaluations."""

    def __init__(
        self, tmp_path: Path, method: ScriptedMethod, *, review_kinds: list[str] | None = None, **config: Any
    ) -> None:
        tmp_path.mkdir()
        self.tmp_path, self.method, self.lab = tmp_path, method, HealthLab()
        _, live = harness_jobs(tmp_path, IdleMethod())
        self.model = ThreadingHTTPServer(("127.0.0.1", 0), OneReply)
        threading.Thread(target=self.model.serve_forever, daemon=True).start()
        runtime = InferenceProxyRuntime(model_path="qwen", base_url=f"http://127.0.0.1:{self.model.server_port}")
        live = replace(live, runtime=runtime)
        self.dispatcher = harness_dispatcher(tmp_path, live)
        self.dispatcher.lifecycle.round_loop.stop()
        self.queue = self.dispatcher.coordination.work_queue
        self.dispatcher.workers.add(
            EvaluationRolloutWorker(
                self.queue,
                LocalCandidateEndpoints(self.dispatcher.lifecycle.candidates),
                worker_id="rollouts",
                lab=self.lab,
                slots=2,
                poll_seconds=0.02,
                agent_host="127.0.0.1",
            )
        )
        self.served = Served(
            create_app(self.dispatcher, tokens=TOKEN, evaluations=assemble_evaluations(self.dispatcher))
        )
        self.call("POST", "/reef/scenarios", {"name": "s"})
        if review_kinds is not None:
            rule = {"module": "always", "config": {"review_kinds": review_kinds}}
            self.dispatcher.settings.set_evaluation_and_activation("s", artifact_evaluation=None, activation=rule)
        self.current = self.dispatcher.lifecycle.registry.require("s")
        wait_for_serving(self.dispatcher, "s")
        self.recipe = tmp_path / "recipe"
        shutil.copytree(RECIPE, self.recipe, ignore=shutil.ignore_patterns("__pycache__"))
        self.manifest = read_recipe_manifest(self.recipe)
        data = pack_recipe_directory(self.recipe)
        sources = DirectorySources(tmp_path / "sources")
        sources.put(source_digest(data), data)
        self.source = source_digest(data)
        #: The directory whose module makes ``Reef.decide`` write into the directory of the test.
        self.first_path = tmp_path / "first"
        self.first_path.mkdir()
        (self.first_path / "sitecustomize.py").write_text(
            "import os\nfrom reef_client.recipe import Reef\n"
            'Reef.decide.__kwdefaults__["logs_dir"] = os.environ["TEST_VERIFIER_LOGS"]\n'
        )
        self.loop = RoundLoop(self.dispatcher.lifecycle.registry, self.queue, sources, self.dispatcher.serving)
        self.start(**config)

    def start(self, **config: Any) -> None:
        """Start a run whose changes serve by themselves, but one of an extension, unless ``config`` says otherwise."""
        with self.dispatcher.lifecycle.access.locked("s") as current:
            self.run = scenario_recipe_runs(current).start(
                self.source,
                "harness",
                {**self.manifest.config, "review_parts": ["extension"], **config},
                actions=self.manifest.permissions.actions,
                objectives=self.manifest.permissions.objectives,
                report_schema=read_report_schema(self.recipe, self.manifest),
            )

    def close(self) -> None:
        self.served.close()
        self.dispatcher.close()
        self.model.shutdown()
        self.model.server_close()

    def call(self, method: str, path: str, body: Mapping[str, Any] | None = None, *, token: str = TOKEN) -> Any:
        """The answer of the app to a client with ``token``: the JSON, or the text of a page."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.served.port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "x-reef-scenario": "s",
            },
            method=method,
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            answer = response.read().decode()
            return json.loads(answer) if "json" in response.headers["Content-Type"] else answer

    def ask(self, text: str, *references: str, answer: Answer | None = None) -> str:
        """Send the request ``text`` as a person does, and return the ID of its report."""
        if answer is not None:
            self.method.answers[text] = answer
        body = {"feedback": text, **({"references": list(references)} if references else {})}
        return self.call("POST", "/reef/report", body)["agent_record_id"]

    def request_id(self, report: str) -> str:
        return f"recipe:round:{self.run.run_id}:request-{report}"

    def serving(self) -> str:
        active = self.current.artifact_status()["harness"]["active"]
        assert active is not None
        return active

    def files(self, artifact_id: str | None = None) -> dict[str, str]:
        """The files of the harness ``artifact_id``, or of the one that serves."""
        _, artifact = self.current.resolve_artifact(artifact_id or self.serving(), "harness")
        return dict(component_files(self.current.components, artifact, "harness"))

    def script(self, phase: str, work: Any) -> subprocess.CompletedProcess[str]:
        """Run the script ``phase`` of the round ``work``."""
        round_file = self.tmp_path / f"{phase}.json"
        context = RoundTrialWorker.context(self.manifest, work)
        round_file.write_text(json.dumps(context.document(for_tests=phase == "tests")))
        credential = RoundCredential("s", work.run_id, work.round, work.attempt, phase, int(time.time()) + 600)
        return run_script(
            [str(self.recipe / phase / "run.py")],
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(self.first_path), os.environ.get("PYTHONPATH", "")]),
                "PYTHONDONTWRITEBYTECODE": "1",
                "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{self.served.port}", "s"),
                "REEF_RECIPE_TOKEN": round_token_for(TOKEN, credential),
                "REEF_ROUND_FILE": str(round_file),
                "TEST_VERIFIER_LOGS": str(self.tmp_path / "verifier"),
            },
            timeout=120,
        )

    def due(self) -> WorkItem | None:
        """The item of the next round, or None when no round opens now."""
        self.loop.step_scenario("s")
        return self.queue.take(RECIPE_ROUNDS_QUEUE, "worker", [RECIPE_ROUND_KIND])

    def attempt(self, item: WorkItem, *, stops: bool = False) -> dict[str, Any]:
        """Run the scripts of the round of ``item``, and return the round as the run's route gives it. With ``stops``,
        the attempt fails after ``src`` ended."""
        work = RECIPE_ROUND_KIND_CONTRACT.payload_of(item)
        self.output = self.script("src", work)
        assert self.output.returncode == 0, self.output.stderr
        result = RoundTrialResult("the container stopped")
        if not stops:
            checked = self.script("tests", work)
            assert checked.returncode == 0, checked.stderr
            decision = json.loads((self.tmp_path / "verifier" / "decision.json").read_text())
            result = RoundTrialResult(None, RoundCheckResult(**decision))
        self.queue.finish(RECIPE_ROUNDS_QUEUE, item.id, "worker", result.to_json(), claim=item)
        self.loop.step_scenario("s")
        return self.rounds()[-1]

    def serve(self, artifact_id: str) -> None:
        """Serve ``artifact_id``, as a person does. Reef refuses it while the result of a job waits for its commit, so
        the person tries again."""

        def served() -> bool:
            try:
                self.call("POST", "/reef/scenarios/s/update", {"served": {artifact_id: 100}})
            except urllib.error.HTTPError as error:
                if error.code != 409:
                    raise
                return False
            return True

        wait_until(served, message=f"Reef does not serve {artifact_id}")

    def made(self) -> str:
        """The newest harness that a job made."""
        return self.call("GET", "/reef/harness/artifacts")["artifacts"][-1]["artifact_id"]

    def waiting(self) -> str:
        """A harness with an extension, which waits for a person."""
        self.ask("speak", answer={EXTENSION: EXTENSION_TEXT})
        assert "waits for a person" in self.finished()
        return self.made()

    def last_of_request(self) -> WorkItem:
        """Run rounds until the one that ends the request, and return its item, which has not run."""
        checked = len(self.lab.runs)
        for _ in range(1000):
            item = self.due()
            if item is not None:
                if len(self.lab.runs) > checked:
                    return item
                self.attempt(item)
            time.sleep(0.02)
        raise AssertionError("the health task does not run")

    def rounds(self) -> list[dict[str, Any]]:
        return self.call("GET", f"/reef/scenarios/s/recipe-runs/{self.run.run_id}")["rounds"]

    def finished(self) -> str:
        """Run rounds until no request is under way, and return the reason of the last round."""
        for _ in range(1000):
            item = self.due()
            if item is not None:
                reason = self.attempt(item)["decision"]["reason"]
                if not reason.endswith("is under way"):
                    return reason
            time.sleep(0.02)
        raise AssertionError("the request does not end")


@pytest.fixture
def method(monkeypatch: pytest.MonkeyPatch) -> ScriptedMethod:
    scripted = ScriptedMethod()
    monkeypatch.setattr(ReefineMethod, "run", lambda method, job: scripted.run(method, job))
    return scripted


@pytest.fixture
def rounds(tmp_path: Path, method: ScriptedMethod) -> Iterator[Callable[..., ReefineRounds]]:
    opened: list[ReefineRounds] = []

    def open_rounds(**config: Any) -> ReefineRounds:
        opened.append(ReefineRounds(tmp_path / f"rounds-{len(opened)}", method, **config))
        return opened[-1]

    try:
        yield open_rounds
    finally:
        for each in opened:
            each.close()


def test_a_request_becomes_a_version_that_serves(rounds) -> None:
    run = rounds(trial_timeout_s=45)
    assert run.finished() == "no request waits"
    assert run.due() is None
    report = run.ask("Answer briefly.", answer={"rules.md": "Answer briefly.\n"})
    reason = run.finished()
    assert run.files() == {"rules.md": "Answer briefly.\n"}
    assert reason == f"request {run.request_id(report)}: {run.serving()} passed the health task"
    assert run.method.jobs == [("Answer briefly.", {}, 0)] and run.method.trial_timeouts == [45.0]
    assert [rules for rules, _ in run.lab.runs] == ["Answer briefly.\n"] and "echo reef-ok" in run.lab.runs[0][1]
    assert run.rounds()[-1]["decision"]["feedback"] == {
        "report": report,
        "result": "served",
        "request_id": run.request_id(report),
        "artifact": run.serving(),
    }
    # The next round reads Reef's decision, and then waits for a request.
    assert run.finished() == "no request waits" and run.rounds()[-1]["decision"]["feedback"] == {}
    assert run.due() is None

    # The person reads the result at the request's page, whose ID follows from the run and the report.
    path = f"/reef/harness/requests/{quote(run.request_id(report), safe='')}"
    progress = run.call("GET", f"{path}/progress")
    assert (progress["settled"], progress["state"]) == (True, "selected")
    page = run.call("GET", f"{path}/page")
    assert "Design for Answer briefly." in page
    # A browser opens the page of the job without a header: its path holds the key.
    job = run.call("GET", "/reef/harness/artifacts")["artifacts"][-1]
    assert job["page_path"].startswith("/reef/harness/artifacts/") and "key=" in job["page_path"]
    listed = run.call("GET", "/reef/scenarios/s/requests")["requests"]
    assert [(row["id"], row["text"]) for row in listed] == [(run.request_id(report), "Answer briefly.")]


def test_requests_run_oldest_first_and_each_starts_from_the_harness_that_serves(rounds) -> None:
    run = rounds()
    run.ask("one", answer={"rules.md": "one\n"})
    run.ask("two", answer={"skills/two/SKILL.md": "---\nname: two\ndescription: Two.\n---\ntwo\n"})
    run.finished()
    run.finished()
    assert run.method.jobs == [("one", {}, 0), ("two", {"rules.md": "one\n"}, 0)]
    assert set(run.files()) == {"rules.md", "skills/two/SKILL.md"}


def test_a_change_of_an_extension_waits_for_a_person(rounds) -> None:
    run = rounds()
    first = run.serving()
    report = run.ask("speak", answer={EXTENSION: EXTENSION_TEXT})
    run.ask("rules", answer={"rules.md": "Rules.\n"})
    reason = run.finished()
    held = run.call("GET", "/reef/harness/artifacts")["artifacts"][-1]["artifact_id"]
    path = f"/reef/harness/requests/{quote(run.request_id(report), safe='')}"
    assert reason == (
        f"request {run.request_id(report)}: {held} waits for a person, since it changes {EXTENSION}. Read {path}/page, "
        "then set the artifact as served"
    )
    # Its health task ran, and nothing serves it.
    assert run.serving() == first and len(run.lab.runs) == 1
    assert run.rounds()[-1]["candidates"] == []
    assert run.call("GET", f"{path}/progress")["state"] == "inactive"

    # The next request starts from the harness that serves, without the change that waits.
    run.finished()
    assert run.method.jobs[1] == ("rules", {}, 0)
    assert run.files() == {"rules.md": "Rules.\n"}
    # The person serves the change, which then takes the place of the later one.
    answer = run.call("POST", "/reef/scenarios/s/update", {"served": {held: 100}})
    assert answer["served"] == {held: 100}
    assert run.serving() == held and run.files() == {EXTENSION: EXTENSION_TEXT}
    assert run.call("GET", f"{path}/progress")["state"] == "selected"

    # A request that changes no extension of this harness serves by itself; one that removes the extension waits.
    run.ask("more", answer={"rules.md": "More.\n"})
    run.finished()
    assert run.files() == {EXTENSION: EXTENSION_TEXT, "rules.md": "More.\n"}
    run.ask("quiet", answer={EXTENSION: None})
    assert "waits for a person" in run.finished()
    assert EXTENSION in run.files()


def test_no_change_serves_by_itself_by_default(rounds) -> None:
    run = rounds(review_parts="all")
    first = run.serving()
    skill = {"skills/a/SKILL.md": "---\nname: a\ndescription: A.\n---\na\n", "rules.md": "Rules.\n"}
    run.ask("change", answer=skill)
    assert "waits for a person, since it changes rules.md, skills/a/SKILL.md. Read " in run.finished()
    assert run.serving() == first and run.rounds()[-1]["candidates"] == []
    # A client of the scenario sent the request. It cannot serve the change, and a person with the service token can.
    client = client_token_for(TOKEN, ClientCredential("s", int(time.time()) + 600))
    held = run.made()
    run.call("POST", "/reef/report", {"feedback": "x"}, token=client)
    with pytest.raises(urllib.error.HTTPError) as refused:
        run.call("POST", "/reef/scenarios/s/update", {"served": {held: 100}}, token=client)
    assert refused.value.code == 403 and run.serving() == first
    run.serve(held)
    assert run.files() == skill


def test_the_recipe_refuses_review_parts_that_are_no_list(rounds) -> None:
    run = rounds(review_parts="extension")
    item = run.due()
    assert item is not None
    script = run.script("src", RECIPE_ROUND_KIND_CONTRACT.payload_of(item))
    assert script.returncode == 1 and "review_parts is all, or a list" in script.stderr


def test_the_config_and_the_rule_of_the_scenario_name_more_parts_that_wait(rounds) -> None:
    run = rounds(review_parts=["rules"])
    run.ask("rules", answer={"rules.md": "Rules.\n"})
    assert "waits for a person, since it changes rules.md" in run.finished()
    assert run.files() == {}

    ruled = rounds(review_kinds=["rules"])
    ruled.ask("rules", answer={"rules.md": "Rules.\n"})
    assert ", and waits for a person: " in ruled.finished()
    assert ruled.files() == {}


@pytest.mark.parametrize(
    ("rules", "failure"),
    [("BREAKS", "it scored 0.0"), ("CRASHES", "it gave no score in 3 evaluations: ReefError: ")],
)
def test_a_failed_health_task_keeps_the_version_that_serves(rounds, rules: str, failure: str) -> None:
    run = rounds()
    first = run.serving()
    run.ask("break", answer={"rules.md": rules})
    reason = run.finished()
    assert "does not serve, the health task failed: " in reason and failure in reason
    assert run.serving() == first and run.rounds()[-1]["candidates"] == []
    # The next request starts from the version that serves.
    run.ask("mend", answer={"rules.md": "Mended.\n"})
    run.finished()
    assert run.method.jobs[-1] == ("mend", {}, 0) and run.files() == {"rules.md": "Mended.\n"}


def test_a_health_run_without_a_score_runs_again(rounds) -> None:
    run = rounds()
    run.ask("later", answer={"rules.md": "AWAY\n"})
    assert "passed the health task" in run.finished()
    assert len(run.lab.runs) == 2 and run.files() == {"rules.md": "AWAY\n"}


def test_a_request_without_a_new_version_does_not_stop_the_run(rounds) -> None:
    run = rounds()
    run.ask("fail", answer=RuntimeError("the model went away"))
    run.ask("nothing", answer={})
    # Reef's screens refuse this text: it is no change of a harness.
    refused = run.ask("x" * 4001)
    run.ask("work", answer={"rules.md": "Works.\n"})
    assert "the job failed: " in (reason := run.finished()) and "the model went away" in reason
    assert "no new version: Design for nothing" in run.finished()
    assert run.finished().startswith(f"report {refused}: Reef refused the request: ")
    assert "passed the health task" in run.finished()
    assert run.files() == {"rules.md": "Works.\n"}
    assert run.call("GET", f"/reef/scenarios/s/recipe-runs/{run.run.run_id}")["state"] == "running"


def test_a_round_that_runs_again_files_nothing_twice(rounds) -> None:
    run = rounds()
    report = run.ask("again", answer={"rules.md": "Again.\n"})
    reasons = []
    for _ in range(1000):
        item = run.due()
        if item is not None:
            # The first attempt of each round stops once src ended.
            run.attempt(item, stops=True)
            item = run.due()
            assert item is not None
            reasons.append(run.attempt(item)["decision"]["reason"])
            if not reasons[-1].endswith("is under way"):
                break
        time.sleep(0.02)
    assert "passed the health task" in reasons[-1]
    assert run.files() == {"rules.md": "Again.\n"}
    assert [row["id"] for row in run.call("GET", "/reef/scenarios/s/requests")["requests"]] == [run.request_id(report)]
    assert len(run.method.jobs) == len(run.lab.runs) == 1


def test_a_request_starts_again_when_a_person_serves_another_harness(rounds) -> None:
    run = rounds()
    run.ask("speak", answer={EXTENSION: EXTENSION_TEXT})
    run.finished()
    held = run.call("GET", "/reef/harness/artifacts")["artifacts"][-1]["artifact_id"]
    run.method.may_end.clear()
    report = run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.due()
    assert item is not None and run.attempt(item)["decision"]["reason"].endswith("is under way")
    # The person serves the change that waited, while the job of the next request runs from the harness before it.
    assert became_true(lambda: len(run.method.jobs) == 2)
    run.serve(held)
    run.method.may_end.set()
    reason = run.finished()
    assert [tree for text, tree, _ in run.method.jobs if text == "rules"] == [{}, {EXTENSION: EXTENSION_TEXT}]
    assert f"recipe:round:{run.run.run_id}:again-2-request-{report}" in reason
    assert run.files() == {EXTENSION: EXTENSION_TEXT, "rules.md": "Rules.\n"}


def test_a_retry_after_a_person_served_another_harness_starts_the_request_again(rounds) -> None:
    """The attempt that ended the request stopped after its script, and a person served another harness meanwhile."""
    run = rounds()
    other = run.waiting()
    report = run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.last_of_request()
    run.serve(other)
    run.attempt(item, stops=True)
    assert f":again-2-request-{report}: " in run.finished()
    assert run.files() == {EXTENSION: EXTENSION_TEXT, "rules.md": "Rules.\n"}


def test_a_request_that_reef_did_not_serve_starts_again_from_the_harness_of_the_person(rounds) -> None:
    """A person serves another harness while the round that proposes runs, so Reef keeps the one of the person."""
    run = rounds()
    other = run.waiting()
    report = run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.last_of_request()
    run.serve(other)
    decision = run.attempt(item)["decision"]
    assert (decision["outcome"], decision["feedback"]["result"]) == ("kept", "served")
    assert run.serving() == other
    end_of = runpy.run_path(str(EXAMPLES / "run.py"))["end_of"]
    assert end_of(run.rounds(), report) is None
    assert f":again-2-request-{report}: " in run.finished()
    assert run.files() == {EXTENSION: EXTENSION_TEXT, "rules.md": "Rules.\n"}
    assert end_of(run.rounds(), report)["result"] == "served"
    assert run.finished() == "no request waits"
    assert [text for text, _, _ in run.method.jobs] == ["speak", "rules", "rules"]


def test_a_proposal_that_the_harness_of_a_person_refuses_starts_the_request_again(rounds) -> None:
    """The scenario's own rule reviews extensions. A person serves one while the round that proposes runs. The harness
    of the request does not have it, so Reef refuses to remove it."""
    run = rounds(review_kinds=["extension"])
    other = run.waiting()
    report = run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.last_of_request()
    run.serve(other)
    decision = run.attempt(item)["decision"]
    assert decision["reason"].endswith("is under way") and decision["feedback"] == {}
    assert f":again-2-request-{report}: " in run.finished()
    assert run.files() == {EXTENSION: EXTENSION_TEXT, "rules.md": "Rules.\n"}


def test_a_filed_job_goes_on_when_its_report_is_gone(rounds) -> None:
    """The first attempt filed the job and stopped before it kept that, and then the report was deleted."""
    run = rounds()
    run.ask("rules", answer={"rules.md": "Rules.\n"})
    script = run.recipe / "src" / "run.py"
    text = script.read_text()
    filed = "    file_job(request, key)\n"
    assert text.count(filed) == 1
    script.write_text(text.replace(filed, filed + "    raise SystemExit(0)\n"))
    item = run.due()
    assert item is not None
    run.attempt(item, stops=True)
    # A read of the report's text now fails as one of a deleted report does.
    gone = "    raise ReefClientError('gone', status=404)\n"
    script.write_text(text.replace(filed, gone))
    assert "passed the health task" in run.finished()
    assert run.files() == {"rules.md": "Rules.\n"} and len(run.method.jobs) == 1


def test_a_harness_that_reef_did_not_serve_is_proposed_again_when_the_first_one_serves_again(rounds) -> None:
    run = rounds()
    first, other = run.serving(), run.waiting()
    run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.last_of_request()
    run.serve(other)
    assert run.attempt(item)["decision"]["outcome"] == "kept"
    run.serve(first)
    assert "passed the health task" in run.finished()
    assert run.files() == {"rules.md": "Rules.\n"} and len(run.method.jobs) == 2


def test_a_person_who_serves_the_harness_of_the_request_ends_it(rounds) -> None:
    run = rounds(review_parts="all")
    run.ask("rules", answer={"rules.md": "Rules.\n"})
    item = run.last_of_request()
    made = run.made()
    run.serve(made)
    # The round opened before the person's change, and its next attempt after it.
    run.attempt(item, stops=True)
    assert f": a person serves {made}" in run.finished()
    assert run.serving() == made and run.rounds()[-1]["decision"]["feedback"]["result"] == "served"
    assert run.finished() == "no request waits" and len(run.method.jobs) == 1


def test_a_report_id_never_gives_the_key_of_another_report(rounds) -> None:
    run = rounds()
    run.method.answers.update({"one": {"rules.md": "one\n"}, "two": {"rules.md": "two\n"}})
    run.call("POST", "/reef/report", {"feedback": "one", "agent_record_id": "a/b"})
    # A client chooses the ID of its report: here the name that the first one gets.
    (first,) = run.call("GET", "/reef/scenarios/s/records?request_type=report")["records"]
    name = f"sequence-{first['sequence']}"
    run.call("POST", "/reef/report", {"feedback": "two", "agent_record_id": name})
    assert f":{name}: " in run.finished()
    assert f":request-{name}: " in run.finished()
    assert run.files() == {"rules.md": "two\n"}


def test_a_request_with_a_credential_keeps_the_text_in_its_report_alone(rounds) -> None:
    run = rounds()
    secret = "sk-" + "a" * 24
    report = run.ask(f"use {secret}")
    reason = run.finished()
    assert reason.startswith(f"report {report}: Reef refused the request: ") and secret not in reason
    assert run.method.jobs == []
    # The report has the text, and nothing of the run copies it.
    assert secret in json.dumps(run.call("GET", f"/reef/scenarios/s/records/{report}"))
    assert secret not in json.dumps(run.call("GET", f"/reef/scenarios/s/recipe-runs/{run.run.run_id}"))
    store = scenario_recipe_runs(run.current).store
    documents = [store.state_document(key) or "" for key in store.state_document_keys(prefix="")]
    assert documents and not any(secret in document for document in documents)


@pytest.mark.parametrize("score", [None, 0.0])
def test_the_runs_that_a_request_references_reach_the_method(rounds, score: float | None) -> None:
    run = rounds()
    reply = {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
    call = inference("call-1", scenario="s", messages=[{"role": "user", "content": "Fix it."}], response=reply)
    run.dispatcher.records.accept_record(call)
    run.method.answers["rules"] = {"rules.md": "Rules.\n"}
    body = {"feedback": "rules", "references": ["call-1"], **({} if score is None else {"score": score})}
    run.call("POST", "/reef/report", body)
    assert "passed the health task" in run.finished()
    assert run.method.jobs == [("rules", {}, 1)]


def test_a_new_run_leaves_the_requests_of_an_earlier_one(rounds) -> None:
    run = rounds()
    run.ask("one", answer={"rules.md": "one\n"})
    run.finished()
    run.call("POST", f"/reef/scenarios/s/recipe-runs/{run.run.run_id}/stop", {})
    run.start(first_request_age_s=0)
    assert run.finished() == "no request waits"
    run.ask("two", answer={"rules.md": "two\n"})
    run.finished()
    assert [text for text, _, _ in run.method.jobs] == ["one", "two"]


def test_reef_refuses_a_report_that_asks_for_nothing(rounds) -> None:
    run = rounds()
    with pytest.raises(urllib.error.HTTPError) as refused:
        run.call("POST", "/reef/report", {"score": 1.0})
    assert refused.value.code == 400


def test_the_demo_driver_follows_its_requests(
    rounds, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``examples/run.py`` reads how each request ended from the rounds of the run, and activates the one that waits."""
    run = rounds()
    driver = runpy.run_path(str(EXAMPLES / "run.py"))
    settings = driver["ask"].__globals__
    for name, value in {
        "SERVICE_URL": f"http://127.0.0.1:{run.served.port}",
        "SCENARIO": "s",
        "TOKEN": TOKEN,
        "HERE": tmp_path,
    }.items():
        monkeypatch.setitem(settings, name, value)
    client = driver["service_client"]()
    run.method.answers.update({"rules": {"rules.md": "Rules.\n"}, "speak": {EXTENSION: EXTENSION_TEXT}, "nothing": {}})
    # run.sh installs the harness before the first request: the tree of a new scenario is empty.
    monkeypatch.setitem(settings, "INSTALL_ROOT", tmp_path / "harness")
    assert driver["install"]() == run.serving()
    assert (tmp_path / "harness" / "pi-agent" / "models.json").is_file()
    ends = {}
    for text in ("rules", "speak", "nothing", "x" * 4001):
        before = driver["newest_round"](client)
        report = driver["ask"](text)
        assert driver["end_of"](driver["recipe_run"](client)["rounds"], report) is None
        run.finished()
        ends[text[:7]] = driver["wait_for_end"](client, report, before, time.monotonic() + 30)
        # It prints the rounds of this request alone.
        printed = [line for line in capsys.readouterr().out.splitlines() if re.search(r" round \d+: ", line)]
        assert printed and all(report in line for line in printed)
        assert ends[text[:7]]["request_id"] in (run.request_id(report), None)
    assert [end["result"] for end in ends.values()] == ["served", "waits", "no version", "refused"]
    assert ends["xxxxxxx"]["request_id"] is None

    assert driver["harness_manifest"](client)["files"] == {"rules.md": "Rules.\n"}
    row = driver["request_row"](driver["catalog_rows"](client), ends["speak"]["request_id"])
    assert driver["changes_of"](row["metrics"]) == [f"write {EXTENSION}"]
    assert driver["parts_of"](row["metrics"]) == ["extension"]
    driver["activate"](client, ends["speak"]["request_id"], row["artifact_id"], tmp_path)
    assert run.serving() == row["artifact_id"]
    assert "Design for speak" in (tmp_path / "request.html").read_text()

    run.call("POST", f"/reef/scenarios/s/recipe-runs/{run.run.run_id}/stop", {})
    with pytest.raises(SystemExit, match=r"no recipe runs on s \(the last one is stopped"):
        driver["recipe_run"](client)


def test_the_demo_driver_reads_the_fields_of_a_round() -> None:
    end_of = runpy.run_path(str(EXAMPLES / "run.py"))["end_of"]

    def round_of(result: str, outcome: str = "kept", **fields: Any) -> dict[str, Any]:
        feedback = {"report": "r1", "result": result, "request_id": "run:request-r1", "artifact": None}
        # The words of a method's summary say nothing about the end.
        reason = "no new version: it waits for a person, the health task failed"
        return {"decision": {"reason": reason, "outcome": outcome, "feedback": feedback}, **fields}

    under_way = {"decision": {"reason": "request request-r1 is under way", "outcome": "kept", "feedback": {}}}
    assert end_of([{"round": 0}, under_way], "r1") is None
    assert end_of([under_way, round_of("no version")], "r1")["result"] == "no version"
    assert end_of([round_of("no version")], "1") is None
    # A harness that the round chose serves once its activation is committed, and never when Reef kept another one.
    assert end_of([round_of("served", "served")], "r1") is None
    assert end_of([round_of("served", activation_commit=5)], "r1") is None
    chosen = round_of("served", "served", activation_commit=5)
    assert end_of([round_of("served", activation_commit=3), chosen], "r1")["result"] == "served"

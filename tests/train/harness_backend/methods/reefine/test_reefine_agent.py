"""Reefine's agent: the tree read back, the gateway, the trials, and whole runs with a stand-in pi."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.harness_jobs import job_services
from tests.train.harness_backend.methods.reefine.support import TREE, Served, designed, reefine_step, step_workspace

from reef.core.training_request import TrainingRequest
from reef.execution.sandbox.e2b.executor import E2BSession
from reef.execution.sandbox.process import LocalExecutor, ProcessOutcome, ProgramTimeoutError
from reef.execution.sandbox.remote import pack
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding, ModelBindings
from reef.harness.tree.tree import TreePatch
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.calls import JobCalls
from reef.train.harness_backend.contract import AgentExecution, HarnessJob, Services
from reef.train.harness_backend.methods.reefine import agent as reefine_agent
from reef.train.harness_backend.methods.reefine.agent import (
    AgentRun,
    CheckTool,
    ReefineAgent,
    TrialTool,
    agent_rules,
    answer_with_agent,
)
from reef.train.harness_backend.methods.reefine.agent_gateway import ReefineGateway
from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod
from reef.train.harness_backend.methods.reefine.trial import trial_script
from reef.train.harness_backend.multimodal import PRESETS, MultimodalProvider, MultimodalSettings
from reef.train.harness_backend.workspace import Workspace

REVIEW = {"result": "complete", "covered": ["reads answers aloud"], "uncovered": [], "delivers": True}
SPEAK = "export default function (pi) { if (process.env.PI_OFFLINE) return; }"
ASK = TrainingRequest(text="Read my answers aloud with a natural voice", session="s1", artifact_id="base", id="r1")


class Upstream:
    """A served model and a multimodal provider in one server, remembering what reached it."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.gets: list[tuple[str, str | None]] = []
        #: The served model's next whole answer, in place of the review.
        self.answer: dict | None = None
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                upstream.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
                if self.path == "/api/v1/audio/speech":
                    if body.get("model") != "real/tts":
                        self.reply(400, b'{"error":{"message":"Model not/real does not exist"}}', "application/json")
                    else:
                        self.reply(200, b"ID3audio", "audio/mpeg")
                    return
                if body.get("stream"):
                    events = [
                        {"choices": [{"delta": {"content": "hel"}}]},
                        {"choices": [{"delta": {"content": "lo"}}]},
                    ]
                    text = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
                    self.reply(200, text.encode(), "text/event-stream")
                    return
                reply = upstream.answer or {
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(REVIEW)}}]
                }
                reply["usage"] = {"prompt_tokens": 7, "completion_tokens": 3}
                self.reply(200, json.dumps(reply).encode(), "application/json")

            def do_GET(self) -> None:
                upstream.gets.append((self.path, self.headers.get("Authorization")))
                self.reply(200, json.dumps({"data": [{"id": "real/tts"}]}).encode(), "application/json")

            def reply(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def upstream():
    server = Upstream()
    yield server
    server.close()


def provider_of(upstream: Upstream) -> MultimodalProvider:
    return MultimodalProvider(PRESETS["openrouter"], f"{upstream.url}/api", "sk-or-test")


def served_of(upstream: Upstream) -> ModelBindings:
    return ModelBindings(served=ModelBinding(base_url=upstream.url, model="served-model", api_key="served-key"))


def post(url: str, body: dict) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class NoRun:
    """An agent run whose check and trial answer what they were asked, for the gateway's routes."""

    def check(self) -> dict:
        return {"admitted": True}

    def trial(self, task: str, script: dict[str, object] | None = None) -> dict:
        return {"task": task} if script is None else {"script": script}


def no_tools() -> tuple[CheckTool, TrialTool]:
    run = NoRun()
    return CheckTool(run), TrialTool(run)


FAKE_PI = textwrap.dedent(
    """\
    #!{python}
    import json, os, pathlib, sys, time, urllib.request

    def post(url, body):
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={{"content-type": "application/json"}}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
        try:
            with opener.open(request, timeout=60) as response:
                return response.status, response.read().decode(errors="replace")
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    sessions = pathlib.Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
    sessions.mkdir(parents=True, exist_ok=True)
    assert "PI_OFFLINE" not in os.environ, "an agent or a trial runs online"
    assert pathlib.Path(sys.argv[sys.argv.index("-e") + 1], "{tools}").exists() == (
        "REEF_AGENT_URL" in os.environ)
    # The run environment is minimal, so the test sets the mode in a file beside the binary.
    mode_file = pathlib.Path(sys.argv[0]).with_name("mode")
    mode = mode_file.read_text() if mode_file.exists() else ""
    if "REEF_AGENT_URL" in os.environ:
        base = os.environ["REEF_AGENT_URL"]
        if mode == "sleep":
            time.sleep(30)
        if mode != "idle":
            # The agent's current directory is the tree; its design and requires go beside it.
            pathlib.Path("../output/design.md").write_text("Speak each answer with a TTS model.")
            pathlib.Path("extensions").mkdir(exist_ok=True)
            pathlib.Path("extensions/speak.ts").write_text({speak!r})
            pathlib.Path("notes.txt").write_text("scratch")
            pathlib.Path("../output/requires.json").write_text(json.dumps(
                [{{"name": "afplay", "kind": "service", "check": "command -v afplay", "prompt": "Install a player"}}]))
            print(post(base + "/check", {{}}))
            print(post(base + "/trial", {{"task": "Say hello out loud"}}))
        text = "done"
    else:
        # The candidate harness: its extension calls the TTS route at REEF_SERVICE_URL, as in a user's session.
        status, body = post(os.environ["REEF_SERVICE_URL"] + "/v1/audio/speech",
                            {{"model": "not/real", "input": sys.argv[-1]}})
        text = "spoke with status %d" % status
    event = {{"type": "message", "message": {{"role": "assistant", "content": [{{"type": "text", "text": text}}]}}}}
    if mode == "stream-error":
        event["message"].update(stopReason="error", errorMessage="Stream ended without finish_reason")
    if mode == "budget":
        event["message"].update(stopReason="length")
    (sessions / "s.jsonl").write_text(json.dumps(event) + "\\n")
    """
)


def fake_pi(tmp_path: Path, mode: str = "") -> Path:
    """The stand-in pi in ``tmp_path``: the agent with ``REEF_AGENT_URL``, the candidate harness without it."""
    binary = tmp_path / "bin" / "pi"
    binary.parent.mkdir(exist_ok=True)
    binary.write_text(FAKE_PI.format(python=sys.executable, tools=reefine_agent.AGENT_TOOLS_PATH, speak=SPEAK))
    binary.chmod(0o755)
    binary.with_name("mode").write_text(mode)
    return binary


def agent_of(binary: Path, provider: MultimodalProvider | None = None, *, timeout_s: float = 60.0) -> ReefineAgent:
    return ReefineAgent(AgentExecution(get_adapter("pi"), LocalExecutor(), str(binary), timeout_s), 30.0, provider)


def agent_step(tmp_path: Path, models: ModelBindings) -> tuple[Workspace, Services]:
    """A request step's workspace over ``TREE`` and its services, the served model ``models``."""
    workspace = step_workspace(tmp_path, request=ASK)
    return workspace, job_services(workspace, models)


@pytest.mark.acceptance
def test_the_agent_changes_the_steps_tree_tries_it_and_the_step_publishes_it_reviewed(tmp_path, upstream) -> None:
    # The method takes the agent and the multimodal gateway from its job's services.
    agent = AgentSettings("pi", LocalExecutor(), 60.0, str(fake_pi(tmp_path)))
    gateway = MultimodalSettings(PRESETS["openrouter"], f"{upstream.url}/api", "sk-or-test")
    data = JobData("demo:1", (), request=ASK)
    result, activity = reefine_step(tmp_path, ReefineMethod(30.0), data, served_of(upstream), agent, gateway)
    metrics = result.metrics
    assert metrics["selected"] is True and metrics["patch"] == {"extensions/speak.ts": SPEAK}
    notes = metrics["method_notes"]
    assert notes["design"] == "Speak each answer with a TTS model." and notes["review"]["result"] == "complete"
    assert notes["agent"]["trials"] == 1 and notes["agent"]["exit_code"] == 0
    # A file the agent left off the layout is not the candidate's: the notes say so and the record keeps it.
    assert notes["unread"] == ["harness/notes.txt is not a path of the harness tree, so it is not read"]
    assert metrics["method_summary"].startswith("Design:\nSpeak each answer with a TTS model.\n\nReview: complete")
    assert [item["name"] for item in metrics["training_request"]["requires"]] == ["afplay"]
    job_dir = Path(metrics["step_record"])
    assert not (job_dir / "harness" / "notes.txt").exists()
    assert (job_dir / "output" / "agent-harness" / "notes.txt").read_text() == "scratch"
    assert (job_dir / "output" / "agent-session.jsonl").read_text().count('"done"') == 1
    checks = [json.loads(line) for line in (job_dir / "output" / "agent-checks.jsonl").read_text().splitlines()]
    assert [check["kind"] for check in checks] == ["check", "trial"] and checks[0]["valid"] is True
    # The trial's speech call reached the provider, and its refusal is in the step's call record for the agent.
    speech = [r for r in upstream.requests if r["path"] == "/api/v1/audio/speech"]
    assert speech and speech[0]["body"]["model"] == "not/real"
    # The gateway adds the operator's key; no file of the job holds it.
    assert speech[0]["auth"] == "Bearer sk-or-test"
    assert not any(b"sk-or-test" in path.read_bytes() for path in job_dir.rglob("*") if path.is_file())
    calls = json.loads((job_dir / "calls.json").read_text())
    assert any(entry.get("path") == "/v1/audio/speech" and entry.get("status") == 400 for entry in calls)
    # The live activity tells the run as it went: the agent's start, its check and trial, the refused speech call,
    # its end, and the review's model call.
    kinds = [line["kind"] for line in activity]
    assert kinds[0] == "agent" and "the coding agent started" in activity[0]["text"]
    assert any(line["kind"] == "check" and line["text"].startswith("validation passed") for line in activity)
    assert any(line["text"].startswith("trial 1 running the changed harness: Say hello out loud") for line in activity)
    refused = [line for line in activity if line["kind"] == "provider"]
    assert refused and refused[0]["failed"] and refused[0]["text"].startswith("/v1/audio/speech not/real → 400")
    assert any(line["kind"] == "agent" and "exited 0" in line["text"] for line in activity)
    assert kinds[-2:] == ["model", "model"] and activity[-1]["text"].startswith("served-model answered in")


@pytest.mark.integration
def test_without_a_gateway_the_trials_speech_call_answers_501(tmp_path, upstream) -> None:
    agent = AgentSettings("pi", LocalExecutor(), 60.0, str(fake_pi(tmp_path)))
    data = JobData("demo:1", (), request=ASK)
    result, _ = reefine_step(tmp_path, ReefineMethod(30.0), data, served_of(upstream), agent)
    checks = (Path(result.metrics["step_record"]) / "output" / "agent-checks.jsonl").read_text()
    assert "spoke with status 501" in checks
    assert [request["path"] for request in upstream.requests if "audio" in request["path"]] == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("mode", "failure"),
    [
        ("idle", "the agent changed no file"),
        ("stream-error", "the agent's model response failed: Stream ended without finish_reason"),
        ("budget", "the agent's model response failed: the model's reply hit its token budget"),
    ],
)
def test_an_agent_that_changes_nothing_or_fails_its_model_call_hands_back_no_change(
    tmp_path, upstream, mode, failure
) -> None:
    """A run that writes nothing, or that pi ends on a failed model response (exiting zero all the same), is no
    answer. A reasoning model that spends the reply budget on its reasoning ends the turn with nothing: the step
    names the budget, so the person raises it instead of guessing."""
    workspace, services = agent_step(tmp_path, served_of(upstream))
    answered = answer_with_agent(
        workspace, services, TREE, ASK, agent_of(fake_pi(tmp_path, mode), provider_of(upstream))
    )
    assert answered.patch.changes == {} and answered.notes["failure"].startswith(failure)
    assert answered.notes["agent"]["exit_code"] == 0


@pytest.mark.integration
def test_off_pi_the_agent_stays_idle_and_the_served_model_answers(tmp_path) -> None:
    """The agent's rules and trials are pi's: on another adapter a job whose services hold an agent answers in
    text."""
    workspace = step_workspace(tmp_path, adapter="dsh")
    served = Served(designed({"rules.md": "Run the tests first.\n"}), json.dumps(REVIEW))
    execution = agent_of(tmp_path / "no-such-pi").execution
    services = job_services(workspace, ModelBindings(served=served), agent=execution)
    ReefineMethod().run(HarnessJob(workspace, services))
    assert workspace.tree() == TREE.apply(TreePatch({"rules.md": "Run the tests first.\n"}))
    assert workspace.read_output().notes["review"] == REVIEW and "This harness is" in served.prompts[1]


@pytest.mark.integration
def test_a_run_past_its_limit_keeps_its_tree_and_progress_without_publishing(tmp_path, monkeypatch) -> None:
    def launch(*args, root, workspace, **kwargs):
        reference = (root / "scratch" / "reference" / "pi-extension-api.md").read_text()
        assert "pi.getActiveTools()" in reference and "**replaces**" in reference
        (workspace / "rules.md").write_text("Unfinished candidate")
        (root / "output" / "progress.md").write_text("API confirmed; tool isolation remains unchecked.")
        raise ProgramTimeoutError("deadline")

    monkeypatch.setattr(reefine_agent, "launch_pi", launch)
    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://unused", model="m")))
    answered = answer_with_agent(workspace, services, TREE, ASK, agent_of(tmp_path / "pi"))
    assert answered.patch.changes == {} and "past its" in answered.notes["failure"]
    assert (workspace.output / "agent-harness" / "rules.md").read_text() == "Unfinished candidate"
    assert "remains unchecked" in (workspace.output / "progress.md").read_text()


@pytest.mark.integration
def test_the_tree_reads_back_only_the_changes_a_request_may_make(tmp_path) -> None:
    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://m", model="m")))
    run = AgentRun(workspace, services, TREE, agent_of(tmp_path / "pi"))
    assert run.read() == (TREE, [])
    harness = workspace.harness
    (harness / "skills" / "answer-style" / "SKILL.md").write_text("---\nname: answer-style\ndescription: x\n---\nnew")
    (harness / "rules.md").unlink()
    for relative, text in {
        "extensions/speak.ts": "export default function (pi) {}",
        "commands/tone.md": "Say it again.",
        "config/primary.json": "{}",  # a config file, which a request on pi may not change
        "notes.txt": "scratch",
    }.items():
        (harness / relative).parent.mkdir(parents=True, exist_ok=True)
        (harness / relative).write_text(text)
    candidate, unread = run.read()
    assert TREE.diff(candidate).changes == {
        "commands/tone.md": "Say it again.",
        "extensions/speak.ts": "export default function (pi) {}",
        "rules.md": None,
        "skills/answer-style/SKILL.md": "---\nname: answer-style\ndescription: x\n---\nnew",
    }
    assert unread == [
        "harness/config/primary.json is a file a request may not change, so it is not read",
        "harness/notes.txt is not a path of the harness tree, so it is not read",
    ]
    # A link could point outside the tree: a file a request may write that is a link fails the check.
    (harness / "commands" / "linked.md").symlink_to(harness / "notes.txt")
    checked = run.check()
    assert checked["valid"] is False and checked["problems"] == ["harness/commands/linked.md is a symbolic link"]


@pytest.mark.integration
def test_a_binary_scratch_file_and_the_links_of_an_install_leave_the_change_readable(tmp_path) -> None:
    """One stray file does not cost the request: a binary off the layout and the node_modules/ of an npm install,
    its .bin links included, are left out and named, the directory once. A file a request may write must be text."""
    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://m", model="m")))
    run = AgentRun(workspace, services, TREE, agent_of(tmp_path / "pi"))
    harness = workspace.harness
    (harness / "rules.md").write_text("Reply in French.\n")
    (harness / "out.mp3").write_bytes(b"\xff\xfb\x90\x00")
    (harness / "node_modules" / "say").mkdir(parents=True)
    (harness / "node_modules" / "say" / "cli.js").write_text("#!/usr/bin/env node\n")
    (harness / "node_modules" / ".bin").mkdir()
    (harness / "node_modules" / ".bin" / "say").symlink_to("../say/cli.js")
    checked = run.check()
    assert checked["valid"] is True and checked["files"] == {"rules.md": "written"}
    assert checked["unread"] == [
        "harness/node_modules/ holds no file of the harness tree, so nothing in it is read",
        "harness/out.mp3 is not a path of the harness tree, so it is not read",
    ]
    (harness / "extensions").mkdir()
    (harness / "extensions" / "speak.ts").write_bytes(b"\xff\xfe")
    assert run.check()["problems"][0].startswith("harness/extensions/speak.ts is not UTF-8 text")


@pytest.mark.integration
def test_agent_run_read_prunes_excluded_directories(tmp_path, monkeypatch) -> None:
    import os

    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://m", model="m")))
    run = AgentRun(workspace, services, TREE, agent_of(tmp_path / "pi"))
    harness = workspace.harness
    (harness / "node_modules" / "pkg" / "deep").mkdir(parents=True)
    (harness / "node_modules" / "pkg" / "deep" / "index.js").write_text("module.exports = {};\n")
    (harness / ".git" / "objects" / "aa").mkdir(parents=True)
    (harness / ".git" / "objects" / "aa" / "deadbeef").write_bytes(b"\x00\x01")
    (harness / "empty_excluded" / "nested").mkdir(parents=True)
    visited: list[str] = []
    original_walk = os.walk

    def recording_walk(top, *args, **kwargs):
        for directory, subdirectories, names in original_walk(top, *args, **kwargs):
            visited.append(Path(directory).relative_to(harness).as_posix())
            yield directory, subdirectories, names

    monkeypatch.setattr(os, "walk", recording_walk)
    _candidate, unread = run.read()

    assert unread == [
        "harness/.git/ holds no file of the harness tree, so nothing in it is read",
        "harness/node_modules/ holds no file of the harness tree, so nothing in it is read",
    ]
    assert not any(path.startswith(("node_modules", ".git", "empty_excluded")) for path in visited)


@pytest.mark.integration
def test_concurrent_tool_calls_pull_the_sandbox_tree_one_at_a_time(tmp_path) -> None:
    """pi runs the tool calls of one turn at once, and each pull replaces the tree's directory: they take turns, and
    every one answers from a whole copy."""
    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://m", model="m")))
    (workspace.harness / "skills" / "answer-style" / "SKILL.md").write_text("---\nname: x\n---\nnew")
    archive = pack(workspace.harness)

    class Sandbox:
        """What a pull asks of the E2B sandbox, counting how many pulls are inside it at once."""

        def __init__(self) -> None:
            self.commands = self
            self.files = self
            self.inside = 0
            self.most_at_once = 0
            self.counter = threading.Lock()

        def run(self, command: str, **options: object) -> None:
            return None

        def read(self, path: str, format: str = "text") -> bytes:
            with self.counter:
                self.inside += 1
                self.most_at_once = max(self.most_at_once, self.inside)
            time.sleep(0.05)  # long enough for unserialized pulls to overlap
            with self.counter:
                self.inside -= 1
            return archive

    sandbox = Sandbox()
    run = AgentRun(workspace, services, TREE, agent_of(tmp_path / "pi"))
    run.session = E2BSession(sandbox)
    results: list[dict] = []
    errors: list[BaseException] = []

    def check() -> None:
        try:
            results.append(run.check())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=check) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert all(r["valid"] and r["files"] == {"skills/answer-style/SKILL.md": "written"} for r in results)
    assert len(results) == 6 and sandbox.most_at_once == 1


def gateway_run(tmp_path: Path, *, timeout_s: float = 60.0) -> tuple[AgentRun, ReefineGateway]:
    """An agent run on a fresh step whose gateway is up; the caller stops the gateway."""
    workspace, services = agent_step(tmp_path, ModelBindings(served=ModelBinding(base_url="http://unused", model="m")))
    run = AgentRun(workspace, services, TREE, agent_of(tmp_path / "pi", timeout_s=timeout_s))
    gateway = ReefineGateway(run.served, services.calls, (CheckTool(run), TrialTool(run)), None)
    run.gateway = gateway
    gateway.start()
    return run, gateway


@pytest.mark.integration
def test_a_trial_reserves_finish_time_and_records_the_exact_candidate(tmp_path, monkeypatch) -> None:
    timeouts = []

    def launch(*args, timeout, **kwargs):
        timeouts.append(timeout)
        raise ProgramTimeoutError("trial deadline")

    monkeypatch.setattr(reefine_agent, "launch_pi", launch)
    run, gateway = gateway_run(tmp_path, timeout_s=100)
    try:
        (run.workspace.harness / "rules.md").write_text("A changed rule.\n")
        run.deadline = time.monotonic() + 15
        first = run.trial("hello")
        assert first["ran"] and "timed_out" in first and 0 < timeouts[0] <= 5
        assert first["candidate"] == run.check()["candidate"]
        (run.workspace.harness / "rules.md").write_text("Another changed rule.\n")
        assert first["candidate"] != run.check()["candidate"]
        run.deadline = time.monotonic() + 9
        refused = run.trial("another trial")
        assert not refused["ran"] and len(timeouts) == 1
        run.write_checks()
        records = [json.loads(line) for line in (run.workspace.output / "agent-checks.jsonl").read_text().splitlines()]
        assert records[0]["candidate"] == first["candidate"] and records[-1]["ran"] is False
    finally:
        gateway.stop()


@pytest.mark.integration
def test_the_agent_can_try_the_head_tree_before_it_changes_a_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(reefine_agent, "launch_pi", lambda *args, **kwargs: (ProcessOutcome(0, "", ""), []))
    run, gateway = gateway_run(tmp_path)
    try:
        assert run.check()["valid"]
        assert run.trial("hello")["ran"]
    finally:
        gateway.stop()


@pytest.mark.integration
def test_a_scripted_driver_failure_is_returned_to_the_agent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        reefine_agent, "launch_pi", lambda *args, **kwargs: (ProcessOutcome(1, "", "node could not load pi"), [])
    )
    run, gateway = gateway_run(tmp_path)
    try:
        (run.workspace.harness / "rules.md").write_text("A changed rule.\n")
        result = run.trial("", trial_script({"steps": [{"prompt": "hello", "expect": {"model_called": True}}]}))
        assert not result["passed"] and result["stderr_tail"] == "node could not load pi"
    finally:
        gateway.stop()


class ThreeCalls(JobCalls):
    """The record of a job, with a budget of three model calls (``ModelCalls.spend``)."""

    def __init__(self, record: list[dict]) -> None:
        super().__init__(record)
        self.left = 3

    def spend(self) -> None:
        if self.left == 0:
            raise RuntimeError("the budget of three calls is spent")
        self.left -= 1


@pytest.mark.integration
def test_the_gateway_serves_the_served_model_and_the_provider_and_nothing_else(upstream) -> None:
    record: list[dict] = []
    calls = ThreeCalls(record)
    served = ModelBinding(base_url=upstream.url, model="served-model", api_key="served-key")
    gateway = ReefineGateway(served, calls, no_tools(), provider_of(upstream))
    gateway.start()
    try:
        base = gateway.base_url
        status, body = post(
            f"{base}/v1/chat/completions", {"model": "expensive/other", "stream": True, "messages": []}
        )
        assert status == 200 and b"data: [DONE]" in body
        chat = upstream.requests[-1]
        assert (chat["body"]["model"], chat["auth"]) == ("served-model", "Bearer served-key")
        assert record[-1]["reply"] == "hello" and record[-1]["source"] == "agent"

        status, body = post(f"{base}/v1/audio/speech", {"model": "real/tts", "input": "hi"})
        assert (status, body) == (200, b"ID3audio")
        assert upstream.requests[-1]["auth"] == "Bearer sk-or-test"
        assert (record[-1]["path"], record[-1]["status"], record[-1]["source"]) == ("/v1/audio/speech", 200, "agent")
        assert gateway.provider_calls_since(0) == [{"path": "/v1/audio/speech", "model": "real/tts", "status": 200}]

        models = urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{base}/models?modality=speech")
        assert json.loads(models.read()) == {"data": [{"id": "real/tts"}]}
        # urllib asks for one answer on its connection, and the gateway says that it closes it.
        assert models.headers["Connection"] == "close"
        assert upstream.gets[-1] == ("/api/v1/models?output_modalities=speech", "Bearer sk-or-test")

        assert post(f"{base}/trial", {"task": "say hi"}) == (200, b'{"task": "say hi"}')
        assert post(f"{base}/reef/scenarios/s/update", {})[0] == 404
        wrong = base.replace(base.rsplit("/", 1)[1], "not-the-token")
        assert post(f"{wrong}/v1/chat/completions", {"messages": []})[0] == 404
        # The budget of three is spent: the chat, the speech call, and this one is refused.
        post(f"{base}/v1/chat/completions", {"messages": []})
        status, body = post(f"{base}/v1/chat/completions", {"messages": []})
        assert status == 429 and b"budget" in body
    finally:
        gateway.stop()


@pytest.mark.integration
def test_without_a_provider_a_provider_call_is_501(upstream) -> None:
    gateway = ReefineGateway(ModelBinding(base_url=upstream.url, model="m"), JobCalls([]), no_tools(), None)
    gateway.start()
    try:
        assert post(f"{gateway.base_url}/v1/images", {"model": "x", "prompt": "reef"})[0] == 501
    finally:
        gateway.stop()


@pytest.mark.integration
def test_the_gateway_notes_each_tool_the_agent_calls_and_what_it_says(upstream) -> None:
    calls = JobCalls([])
    gateway = ReefineGateway(ModelBinding(base_url=upstream.url, model="m"), calls, no_tools(), None)
    gateway.start()
    try:
        upstream.answer = {
            "choices": [{"message": {"tool_calls": [{"function": {"name": "edit", "arguments": '{"path": "x.md"}'}}]}}]
        }
        post(f"{gateway.base_url}/v1/chat/completions", {"messages": []})
        upstream.answer = {"choices": [{"message": {"content": "Done: the extension speaks.\nMore detail."}}]}
        post(f"{gateway.base_url}/v1/chat/completions", {"messages": []})
    finally:
        gateway.stop()
    assert [(line["kind"], line["text"]) for line in calls.activity()] == [
        ("agent", "edit x.md"),
        ("agent", "Done: the extension speaks."),
    ]


@pytest.mark.integration
def test_the_agent_is_told_what_its_deployments_provider_serves() -> None:
    assert "no multimodal provider" in agent_rules(None)
    for preset, url in (("openai-compatible", "https://gateway.example"), ("openrouter", "https://openrouter.ai/api")):
        for key in ("api-key", "api_key"):
            config = {"preset": preset, "url": url + "/", key: "test-provider-key"}
            provider = MultimodalSettings.from_config(config, {}).provider(None, None)
            rules = agent_rules(provider)
            assert f"{preset} ({url})" in rules
            assert "$REEF_AGENT_URL/models?modality=speech" in rules
            assert "<!-- provider -->" not in rules and "test-provider-key" not in rules
            if preset == "openrouter":
                assert "(or `image`, `embeddings`, `decisions`)." in rules
            else:
                assert "(or `image`, `embeddings`)." in rules and "`/v1/decisions`" not in rules


@pytest.mark.acceptance
def test_gateway_validates_scripted_trials_and_preserves_online_tasks(upstream) -> None:
    gateway = ReefineGateway(ModelBinding(base_url=upstream.url, model="m"), JobCalls([]), no_tools(), None)
    gateway.start()
    try:
        script = {"steps": [{"prompt": "hello", "expect": {"model_called": True}}]}
        status, body = post(f"{gateway.base_url}/trial", {"script": script})
        assert status == 200 and json.loads(body)["script"] == {**script, "fixture_tools": []}
        assert post(f"{gateway.base_url}/trial", {"script": script, "task": "hello"})[0] == 400
        for invalid in [
            {},
            {"steps": []},
            {"steps": [{"prompt": "hello"}]},
            {"steps": [{"new_session": True, "prompt": "hello"}]},
            {"steps": [{"prompt": "hello", "expect": {"unknown": True}}]},
            {"steps": [{"prompt": "hello", "expect": {"model_called": "yes"}}]},
            {"steps": [{"prompt": "hello", "expect": {"tools": "read"}}]},
            {"steps": [{"prompt": "hello", "expect": {"executed_tools": ["read"]}}]},
            {"fixture_tools": ["read"], "steps": [{"prompt": "hello", "expect": {"model_called": True}}]},
            {"fixture_tools": ["x", "x"], "steps": [{"prompt": "hello", "expect": {"model_called": True}}]},
            {
                "steps": [
                    {"prompt": "hello", "tool_call": {"name": "x", "arguments": []}, "expect": {"model_called": True}}
                ]
            },
        ]:
            with pytest.raises(ValueError):
                trial_script(invalid)
            assert post(f"{gateway.base_url}/trial", {"script": invalid})[0] == 400, invalid
        assert post(f"{gateway.base_url}/trial", {"task": "hello"}) == (200, b'{"task": "hello"}')
    finally:
        gateway.stop()


@pytest.mark.integration
def test_first_entry_in_directory_skips_unreadable_subdirectory(tmp_path: Path) -> None:
    import os

    if os.geteuid() == 0:
        pytest.skip("root can still scan mode-000 directories")
    blocked = tmp_path / "a_blocked"
    blocked.mkdir()
    readable = tmp_path / "b_readable"
    readable.mkdir()
    kept_file = readable / "item.txt"
    kept_file.write_text("ok", encoding="utf-8")
    blocked.chmod(0o000)
    try:
        assert reefine_agent.first_entry_in_directory(tmp_path) == kept_file
    finally:
        blocked.chmod(0o755)


@pytest.mark.integration
def test_agent_run_trial_rechecks_budget_after_workspace_lock(tmp_path: Path, upstream) -> None:
    workspace, services = agent_step(tmp_path, served_of(upstream))
    agent = agent_of(fake_pi(tmp_path), timeout_s=60.0)
    gateway = ReefineGateway(
        ModelBinding(base_url=upstream.url, model="m"), services.calls, no_tools(), provider_of(upstream)
    )
    run = AgentRun(workspace, services, TREE, agent)
    run.gateway = gateway
    run.deadline = time.monotonic() + 120.0
    run.finish_seconds = 10.0
    run.workspace_lock.acquire()
    result: list[dict] = []

    def invoke_trial() -> None:
        result.append(run.trial(task="say hi"))

    thread = threading.Thread(target=invoke_trial)
    thread.start()
    time.sleep(0.05)
    # Simulate a snapshot consuming the remaining trial budget while holding workspace_lock.
    run.deadline = time.monotonic() + 5.0
    run.workspace_lock.release()
    thread.join(timeout=60.0)

    assert not thread.is_alive()
    assert len(result) == 1
    assert result[0]["ran"] is False
    assert "budget exhausted" in result[0]["refusal"]
    assert run.trials == 0


def node_supports_native_typescript(node: str) -> tuple[bool, str]:
    """Whether ``node`` loads ``.ts`` files without flags (Node.js 22.18.0+ or 23.6.0+)."""
    probe = subprocess.run(
        [node, "--version"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    version = probe.stdout.strip()
    if probe.returncode != 0:
        return False, version or f"exit {probe.returncode}"
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        return False, version
    major, minor = int(match.group(1)), int(match.group(2))
    supported = (major == 22 and minor >= 18) or (major == 23 and minor >= 6) or major >= 24
    return supported, version


def run_agent_tools_script(tmp_path: Path, base_url: str, script: str, *, timeout: float = 30.0) -> dict:
    """Load ``agent_tools.ts`` in Node against ``base_url`` and return the JSON line printed by ``script``."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    supported, version = node_supports_native_typescript(node)
    if not supported:
        pytest.skip(f"node {version} cannot natively load .ts files; Node.js 22.18.0 (or 23.6.0) or newer is required")
    root = tmp_path / "agent_tools_node"
    typebox = root / "node_modules" / "typebox"
    typebox.mkdir(parents=True)
    (typebox / "package.json").write_text('{"type": "module", "main": "index.js"}\n', encoding="utf-8")
    (typebox / "index.js").write_text(
        "export const Type = new Proxy({}, { get: () => () => ({}) });\n", encoding="utf-8"
    )
    (root / "agent_tools.ts").write_text(reefine_agent.AGENT_TOOLS.read_text(encoding="utf-8"), encoding="utf-8")
    (root / "call.mjs").write_text(script, encoding="utf-8")
    env = {**os.environ, "REEF_AGENT_URL": base_url, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    proc = subprocess.run(
        [node, "--no-warnings", "call.mjs"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"node failed ({proc.returncode}): stdout={proc.stdout!r} stderr={proc.stderr!r}"
    return json.loads(proc.stdout)


@pytest.mark.acceptance
def test_agent_tools_returns_trial_result_past_undici_idle_timeout(tmp_path: Path) -> None:
    pi = tmp_path / "pi"
    pi.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(3600)\n", encoding="utf-8")
    pi.chmod(0o755)
    workspace, services = agent_step(
        tmp_path, ModelBindings(served=ModelBinding(base_url="http://127.0.0.1:9", model="m"))
    )
    agent = ReefineAgent(AgentExecution(get_adapter("pi"), LocalExecutor(), str(pi), 60.0), 2.5, None)
    run = AgentRun(workspace, services, TREE, agent)
    gateway = ReefineGateway(run.served, services.calls, (CheckTool(run), TrialTool(run)), None)
    run.gateway = gateway
    gateway.start()
    try:
        output = run_agent_tools_script(
            tmp_path,
            gateway.base_url,
            textwrap.dedent(
                """\
                await fetch(process.env.REEF_AGENT_URL + "/none").then(answer => answer.text());
                const key = Symbol.for("undici.globalDispatcher.1");
                if (!globalThis[key]) throw new Error("undici global dispatcher missing");
                globalThis[key] = new globalThis[key].constructor({ headersTimeout: 1000, bodyTimeout: 1000 });
                const tools = {};
                (await import("./agent_tools.ts")).default({ on() {}, registerTool(tool) { tools[tool.name] = tool; } });
                const started = Date.now();
                const result = await tools.harness_trial.execute("1", { task: "say hello" });
                console.log(JSON.stringify({ elapsed_ms: Date.now() - started, result }));
                """
            ),
        )
    finally:
        gateway.stop()

    assert output["elapsed_ms"] >= 2000
    details = output["result"]["details"]
    assert details["ran"] is True
    assert "timed_out" in details
    assert json.loads(output["result"]["content"][0]["text"]) == details
    assert run.checks and details["timed_out"] == run.checks[0]["timed_out"]
    assert details["candidate"] == run.checks[0]["candidate"]


@pytest.mark.acceptance
def test_agent_tools_sends_utf8_byte_length(tmp_path: Path, upstream) -> None:
    task = "héllo 🌍 日本語"
    assert len(task.encode("utf-8")) > len(task.encode("utf-16-le")) // 2
    gateway = ReefineGateway(ModelBinding(base_url=upstream.url, model="m"), JobCalls([]), no_tools(), None)
    gateway.start()
    try:
        output = run_agent_tools_script(
            tmp_path,
            gateway.base_url,
            f"""\
const tools = {{}};
(await import("./agent_tools.ts")).default({{ on() {{}}, registerTool(tool) {{ tools[tool.name] = tool; }} }});
const result = await tools.harness_trial.execute("1", {{ task: {json.dumps(task, ensure_ascii=False)} }});
console.log(JSON.stringify(result));
""",
        )
    finally:
        gateway.stop()

    assert output["details"] == {"task": task}
    assert json.loads(output["content"][0]["text"]) == {"task": task}


@pytest.mark.acceptance
def test_agent_tools_propagates_http_400_error(tmp_path: Path, upstream) -> None:
    gateway = ReefineGateway(ModelBinding(base_url=upstream.url, model="m"), JobCalls([]), no_tools(), None)
    gateway.start()
    try:
        output = run_agent_tools_script(
            tmp_path,
            gateway.base_url,
            textwrap.dedent(
                """\
                const tools = {};
                (await import("./agent_tools.ts")).default({ on() {}, registerTool(tool) { tools[tool.name] = tool; } });
                try {
                  await tools.harness_trial.execute("1", { task: "hi", script: { steps: [] } });
                  console.log(JSON.stringify({ rejected: false }));
                } catch (error) {
                  console.log(JSON.stringify({ rejected: true, message: error.message }));
                }
                """
            ),
        )
    finally:
        gateway.stop()

    assert output["rejected"] is True
    assert output["message"].startswith("/trial answered 400:")


@pytest.mark.acceptance
def test_agent_tools_aborts_in_flight_request_with_signal(tmp_path: Path, upstream) -> None:
    started = threading.Event()
    release = threading.Event()

    class SlowRun:
        def check(self) -> dict:
            return {"admitted": True}

        def trial(self, task: str, script: dict[str, object] | None = None) -> dict:
            started.set()
            release.wait(timeout=10.0)
            return {"task": task}

    slow = SlowRun()
    gateway = ReefineGateway(
        ModelBinding(base_url=upstream.url, model="m"),
        JobCalls([]),
        (CheckTool(slow), TrialTool(slow)),
        None,
    )
    gateway.start()
    try:
        output = run_agent_tools_script(
            tmp_path,
            gateway.base_url,
            textwrap.dedent(
                """\
                const tools = {};
                (await import("./agent_tools.ts")).default({ on() {}, registerTool(tool) { tools[tool.name] = tool; } });
                const controller = new AbortController();
                setTimeout(() => controller.abort(), 150);
                const t0 = Date.now();
                try {
                  await tools.harness_trial.execute("1", { task: "slow" }, controller.signal);
                  console.log(JSON.stringify({ rejected: false, elapsed_ms: Date.now() - t0 }));
                } catch (error) {
                  console.log(JSON.stringify({
                    rejected: true,
                    elapsed_ms: Date.now() - t0,
                    name: error.name,
                    code: error.code,
                    message: error.message,
                  }));
                }
                """
            ),
            timeout=10.0,
        )
    finally:
        release.set()
        gateway.stop()

    assert started.is_set()
    assert output["rejected"] is True
    assert output["elapsed_ms"] < 3000
    assert output["name"] == "AbortError"
    assert output["code"] == "ABORT_ERR"


@pytest.mark.integration
def test_agent_tools_probe_obeys_the_native_typescript_release_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_node = tmp_path / "node"
    fake_node.write_text('#!/bin/sh\n[ "$1" = "--version" ] || exit 1\necho "$FAKE_VERSION"\n', encoding="utf-8")
    fake_node.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name: str(fake_node) if name == "node" else None)
    versions = {"unknown": False, "v20.19.0": False, "v25.1.0": True}
    for major, minimum in ((22, 18), (23, 6), (24, 0)):
        for minor in range(max(0, minimum - 1), minimum + 2):
            for prefix in ("v", ""):
                for patch in (0, 1):
                    versions[f"{prefix}{major}.{minor}.{patch}"] = minor >= minimum
    for version, expected in versions.items():
        monkeypatch.setenv("FAKE_VERSION", version)
        assert node_supports_native_typescript(str(fake_node)) == (expected, version)
        if not expected:
            with pytest.raises(pytest.skip.Exception, match=r"Node\.js 22\.18\.0"):
                run_agent_tools_script(tmp_path, "http://127.0.0.1:9", "console.log('{}')")


def test_a_long_trace_reaches_the_agent_without_using_a_long_argument(tmp_path, upstream, monkeypatch) -> None:
    assert read_long_trace(tmp_path, upstream, monkeypatch, "回" * 50000) == 0


@settings(max_examples=4, deadline=None)
@given(character=st.sampled_from(["x", "回", "🐠", "é"]), length=st.integers(65537, 75000))
def test_oversized_single_lines_are_read_in_full(character, length):
    with TemporaryDirectory() as root, closing(Upstream()) as server, pytest.MonkeyPatch.context() as patch:
        assert read_long_trace(Path(root), server, patch, character * length) == 0


@settings(max_examples=4, deadline=None)
@given(prefix=st.text(max_size=40), length=st.integers(16384, 24576))
def test_request_chunks_preserve_line_endings_and_fit_both_pi_limits(prefix, length):
    trace = prefix + "\r\n" * length + "\r" * length + "\n" * length + "\0" * length
    with TemporaryDirectory() as root, closing(Upstream()) as server, pytest.MonkeyPatch.context() as patch:
        assert read_long_trace(Path(root), server, patch, trace) == 0


def read_long_trace(tmp_path, upstream, monkeypatch, trace):
    workspace, services = agent_step(tmp_path, served_of(upstream))
    monkeypatch.setattr(reefine_agent, "failures_section", lambda traces: trace)
    binary = fake_pi(tmp_path, "idle")
    binary.write_text(
        binary.read_text().replace(
            'if mode == "sleep":',
            'assert "../scratch/reference/request.md" in sys.argv[-1]\n'
            "    import subprocess, shlex\n"
            '    command = shlex.split(sys.argv[-1].split(": ")[-1])[:-1]\n'
            '    expected = pathlib.Path("../scratch/reference/request.md").read_bytes()\n'
            "    count = (len(expected.decode()) + 8191) // 8192\n"
            "    chunks = [subprocess.check_output([*command, str(i)]) for i in range(count + 1)]\n"
            '    assert all(len(chunk) < 51200 and len(chunk.split(b"\\n")) < 2000 for chunk in chunks)\n'
            "    decoded = list(map(json.loads, chunks))\n"
            '    assert all(decoded[:-1]) and decoded[-1] == ""\n'
            '    assert "".join(decoded).encode() == expected\n'
            '    if mode == "sleep":',
        )
    )
    answer = answer_with_agent(workspace, services, TREE, ASK, agent_of(binary))
    assert trace.encode() in (workspace.scratch / "reference/request.md").read_bytes()
    return answer.notes["agent"]["exit_code"]


@settings(max_examples=12, deadline=None)
@given(st.text(alphabet='acb"\\\n\t☃', min_size=2, max_size=24))
def test_trial_observes_literal_argument_values_as_separate_texts(value: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    message = {
        "content": [{"text": "alpha"}, {"text": "beta"}],
        "tool_calls": [{"function": {"name": "lookup", "arguments": json.dumps({"items": [{"key": value}]})}}],
    }
    code = """
import { messageTexts } from "./trial_messages.mjs";
import { readFileSync } from "node:fs";
console.log(JSON.stringify(messageTexts(JSON.parse(readFileSync(0, 'utf8')))));
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", code],
        cwd=reefine_agent.TRIAL_DRIVER.parent,
        input=json.dumps(message),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == ["alpha", "beta", "lookup", value]


@settings(max_examples=2, deadline=None)
@given(st.sampled_from(["\r\n", "\rX"]))
def test_trace_chunks_preserve_carriage_returns(pair):
    with TemporaryDirectory() as root, closing(Upstream()) as server, pytest.MonkeyPatch.context() as patch:
        assert read_long_trace(Path(root), server, patch, pair * 40000) == 0

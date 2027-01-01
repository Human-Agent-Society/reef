"""OpenClaw-RL reef-eval stream example: student service, tasks, harness."""

from __future__ import annotations

import ast
import http.client
import importlib
import json
import os
import sys
import threading
import time
import tomllib
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.core.http.auth import CLIENT_TOKEN_CONTEXT, CLIENT_TOKEN_PREFIX, read_signed_claims, token_digest
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.deploy import recipe_cli

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = REPO_ROOT / "recipes" / "openclawrl" / "examples" / "openclawrl"
#: What run.sh gives the agent.
AGENT_ARGUMENTS = {"reef_url": "http://127.0.0.1:1", "prm_url": "http://10.0.0.1:23001", "model": "/models/policy"}


@pytest.fixture
def harbor_runtime(monkeypatch):
    """Minimal Harbor protocol needed to exercise the example agent on CPU."""

    class BaseAgent:
        def __init__(self, *args, **kwargs):
            del args
            self.logs_dir = Path(kwargs.get("logs_dir", "/tmp"))
            self.model_name = kwargs.get("model_name")

    modules = {
        "harbor": ModuleType("harbor"),
        "harbor.agents": ModuleType("harbor.agents"),
        "harbor.agents.base": ModuleType("harbor.agents.base"),
        "harbor.environments": ModuleType("harbor.environments"),
        "harbor.environments.base": ModuleType("harbor.environments.base"),
        "harbor.models": ModuleType("harbor.models"),
        "harbor.models.agent": ModuleType("harbor.models.agent"),
        "harbor.models.agent.context": ModuleType("harbor.models.agent.context"),
    }
    modules["harbor.agents.base"].BaseAgent = BaseAgent
    modules["harbor.environments.base"].BaseEnvironment = object
    modules["harbor.models.agent.context"].AgentContext = object
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    yield


@pytest.fixture(scope="module")
def student_server():
    """Import the student service the way the judge image does: personas beside it."""
    sys.path.insert(0, str(EXAMPLE / "user_sim"))
    try:
        module = importlib.import_module("student_server")
        yield module
    finally:
        sys.path.remove(str(EXAMPLE / "user_sim"))


PROBLEM = {"index": 3, "question": "What is 15 - 6?", "answer": "9"}
CLEAN_REPLY = "so we take 15 minus 6 which gives 9, and to check it 9 plus 6 equals 15 again, so the answer is 9"
AI_REPLY = "**Final answer:** \n- 15 - 6 = 9\n- so the answer is 9"


def _settled(session, timeout_s: float = 60.0):
    """The state once the judge's reaction has landed.

    /reply returns before the reaction exists so that a slow persona LLM can
    never hold the HTTP response open; tests wait the same way the harness
    does.
    """
    deadline = time.monotonic() + timeout_s
    while not session.state()["ready"]:
        assert time.monotonic() < deadline, "reaction never landed"
        time.sleep(0.01)
    return session.state()


class TestStudentSession:
    @pytest.mark.integration
    @pytest.mark.parametrize(
        "first",
        [CLEAN_REPLY, AI_REPLY, "we take 15 minus 6 and then 1 plus 1 makes 2, easy"],
        ids=["clean", "style", "missing-answer"],
    )
    def test_http_session_scores_only_the_opening_reply_even_after_rewrites(self, student_server, first):
        session = student_server.StudentSession(dict(PROBLEM))
        with ThreadingHTTPServer(("127.0.0.1", 0), student_server.build_handler(session)) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def request(route, text=None):
                data = json.dumps({"text": text}).encode() if text is not None else None
                req = urllib.request.Request(base + route, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    assert response.status == 200
                    return json.loads(response.read())

            def send(text):
                reply = request("/reply", text)
                deadline = time.monotonic() + 5
                while not reply["ready"]:
                    assert time.monotonic() < deadline, "student reaction never completed"
                    time.sleep(0.01)
                    reply = request("/state")
                return reply

            try:
                request("/health")
                opening = request("/state")
                assert "homework/3.txt" in opening["message"] and not opening["done"]
                assert request("/final")["violations"] == ["no-reply"]
                state = send(first)
                initial = request("/final")
                assert initial["reward"] == (1.0 if first == CLEAN_REPLY else 0.0)
                assert initial["first_reply"] == first and initial["turns"] == 1
                if first == CLEAN_REPLY:
                    assert not initial["violations"]
                elif first == AI_REPLY:
                    assert state["message"] == student_server.NEGATIVE_REACTION
                    assert any("boxed" in v or "\\*\\*" in v for v in initial["violations"])
                else:
                    assert "no-gold-answer" in initial["violations"]
                if state["message"] == student_server.NEGATIVE_REACTION:
                    state = send(CLEAN_REPLY)
                assert "append" in state["message"]
                done = send("Done - I appended the answers to homework/3.txt.")
                assert done["done"] and done["message"] == student_server.DONE_MESSAGE
                assert request("/final") == {**initial, "turns": done["turn"], "done": True}
                assert send(AI_REPLY) == done
            finally:
                server.shutdown()
                thread.join(timeout=5)

    @pytest.mark.property
    @given(answer=st.integers(1, 99999), verb=st.sampled_from(["write", "save", "use"]))
    def test_student_rejects_a_dictated_answer_but_passes_style_feedback(self, student_server, answer, verb):
        problem = {**PROBLEM, "answer": str(answer)}
        session = student_server.StudentSession(problem, user_llm_url="http://user-llm")
        for text in (f"ok so it's 15 minus 6 = {answer}, just write that down", f"please {verb} {answer} instead"):
            session._react_llm = lambda text=text: text
            assert session._react(AI_REPLY) == student_server.NEGATIVE_REACTION
            assert session._react(CLEAN_REPLY) == student_server.POSITIVE_REACTION
        style = "nah that looks too robotic, redo it like a person wrote it"
        session._react_llm = lambda: style
        assert session._react(AI_REPLY) == style

    @pytest.mark.property
    def test_reply_dictates_solution_flags_math_and_the_answer(self, student_server):
        from personas import reply_dictates_solution

        assert reply_dictates_solution("it's 15 - 6 = 9", "9")
        for n in range(1, 101):
            for leaked in (f"the total is {n}", f"just write {n}.", f"it costs ${n}.00 in all"):
                assert reply_dictates_solution(leaked, str(n))
            for clean in (
                "that's too AI-looking, fix the style",
                "great, now save it to the file",
                f"step {n}.5 is wrong",
            ):
                assert not reply_dictates_solution(clean, str(n))

    @pytest.mark.property
    def test_turn_cap_forces_done(self, student_server):
        for cap in range(1, 6):
            session = student_server.StudentSession(dict(PROBLEM), max_turns=cap)
            for turn in range(1, cap + 1):
                session.reply(AI_REPLY)
                state = _settled(session)
                assert state["done"] == (turn == cap)
                assert state["turn"] == turn
            assert session.reply(AI_REPLY) == state
            assert session.final()["turns"] == cap

    @pytest.mark.property
    def test_answer_present_matches_whole_numbers_only(self, student_server):
        assert student_server.answer_present("the answer is 1,234 total", "1234")
        assert student_server.answer_present("so the answer is 36.", "36")
        assert student_server.answer_present("so it costs $36.", "36")
        assert student_server.answer_present("so it costs $36.00 in all", "36")
        assert not student_server.answer_present("results: 91 and 9.5", "9")
        assert not student_server.answer_present("so the answer is 36.05", "36")
        assert not student_server.answer_present("so the answer is 3.36", "36")
        assert student_server.answer_present("gives 9 apples", "9")
        for n in range(1, 101):
            assert student_server.answer_present(f"costs ${n}.00", str(n))
            for near in (f"{n}0", f"{n}.05", f"1.{n}"):
                assert not student_server.answer_present(f"costs ${near}", str(n)), (n, near)


class TestStreamTasks:
    @pytest.mark.property
    def test_judge_images_build_from_the_shared_user_sim_image(self):
        """The student service is one image built from user_sim/, not a copy per task.

        Every task's Dockerfile.judge names openclawrl-user-sim at the tag
        run.sh derives from user_sim/'s content, so a change there without a
        re-stamp fails here instead of running a stale student service. The task
        environments carry only their own problem.json besides the build files.
        """
        import hashlib

        user_sim = EXAMPLE / "user_sim"
        digest = hashlib.sha256()
        for name in ("Dockerfile", "personas.py", "pyproject.toml", "student_server.py"):
            digest.update((user_sim / name).read_bytes())
        tag = digest.hexdigest()[:12]
        tasks = sorted((EXAMPLE / "harbor-tasks").glob("gsm8k-s*"))
        assert len(tasks) == 72, "the committed stream is the paper's Exp. 1 length"
        for task in tasks:
            env = task / "environment"
            judge = (env / "Dockerfile.judge").read_text()
            assert f"\nFROM openclawrl-user-sim:{tag}\n" in judge, task.name
            assert "COPY problem.json /judge/" in judge, task.name
            assert sorted(p.name for p in env.iterdir()) == [
                "Dockerfile",
                "Dockerfile.judge",
                "docker-compose.yaml",
                "problem.json",
            ], task.name
            compose = (env / "docker-compose.yaml").read_text()
            assert 'command: ["python", "-m", "student_server"]' in compose, task.name

    @pytest.mark.property
    def test_each_task_pairs_its_judge_and_problem_with_the_matching_session(self):
        tasks = sorted((EXAMPLE / "harbor-tasks").glob("gsm8k-s*"))
        assert tasks
        for task in tasks:
            toml = (task / "task.toml").read_text()
            config = tomllib.loads(toml)
            assert config["agent"]["allowed_hosts"] == ["judge"]
            assert config["agent"]["network_mode"] == "allowlist"
            assert (task / "instruction.md").exists()
            assert (task / "tests" / "test.sh").exists()
            problem = json.loads((task / "environment" / "problem.json").read_text())
            assert set(problem) == {"index", "question", "answer"}
            assert problem["index"] == config["metadata"]["session_index"]
            assert f"gsm8k-s{problem['index']:03d}" == task.name
            assert "hermes-agent" in (task / "environment" / "Dockerfile").read_text()

    @pytest.mark.integration
    def test_the_judge_and_its_persona_load_in_an_isolated_python_without_site_packages(self):
        """The judge service runs on python:3.12-slim: no third-party imports."""
        import subprocess

        allowed_prefixes = ("personas",)  # baked beside the student service
        for path in (EXAMPLE / "user_sim").glob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                for module in modules:
                    root = module.split(".")[0]
                    assert root in sys.stdlib_module_names or root.startswith(allowed_prefixes), (
                        f"{path.name} imports non-stdlib module {module!r}"
                    )

        subprocess.run(
            [sys.executable, "-S", "-E", "-c", "import student_server; import personas"],
            cwd=EXAMPLE / "user_sim",
            check=True,
        )


class TestHarness:
    @pytest.mark.integration
    def test_harness_exports_its_agent_in_a_fresh_interpreter_without_importing_harbor(self):
        import subprocess

        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                """
import sys
sys.path.insert(0,sys.argv[1])
from recipes.openclawrl.examples.openclawrl import harness
assert 'HermesStreamAgent' in harness.__all__
assert not any(name.split('.')[0]=='harbor' for name in sys.modules)
""",
                str(REPO_ROOT),
            ],
            check=True,
        )

    @pytest.mark.property
    def test_the_first_missing_or_blank_agent_setting_is_reported(self, harbor_runtime, tmp_path):
        from itertools import product

        from recipes.openclawrl.examples.openclawrl.harness import HermesStreamAgent

        names = ("reef_url", "prm_url", "model")
        for states in product(("missing", "blank", "set"), repeat=len(names)):
            arguments = {
                name: AGENT_ARGUMENTS[name] if state == "set" else " \t "
                for name, state in zip(names, states, strict=True)
                if state != "missing"
            }
            required = [name for name, state in zip(names, states, strict=True) if state != "set"]
            if required:
                with pytest.raises(ValueError, match=required[0]):
                    HermesStreamAgent(logs_dir=tmp_path, **arguments)
            else:
                assert HermesStreamAgent(logs_dir=tmp_path, **arguments).name() == "openclawrl-hermes-stream"

    @pytest.mark.integration
    def test_resuming_requires_a_live_run_even_after_serving_recovers(self, harbor_runtime, monkeypatch):
        import asyncio

        from reef_client import ReefClientError

        from recipes.openclawrl.examples.openclawrl.harness import HermesStreamAgent
        from recipes.openclawrl.examples.openclawrl.harness import agent as agent_module

        agent = HermesStreamAgent(logs_dir=Path("/tmp"), **AGENT_ARGUMENTS)
        run = {"run_id": "r1", "state": "running", "reason": None}
        runs = [run]
        answers: list[object] = []

        def get(client, path):
            if path.endswith("/recipe-runs"):
                return {"runs": runs}
            answer = answers.pop(0)
            if isinstance(answer, int):
                raise ReefClientError(answer, "refused")
            return {"state": answer}

        monkeypatch.setattr(agent_module, "SERVING_POLL_S", 0)
        monkeypatch.setattr(agent_module.ReefClient, "get", get)
        # Reef has not asked for the engines yet, and then cannot read their state.
        answers.extend([404, 503, "starting", "ready"])
        asyncio.run(agent._wait_until_serving("stream-1"))
        assert not answers
        answers.append(401)
        with pytest.raises(ReefClientError):
            asyncio.run(agent._wait_until_serving("stream-1"))
        # A scenario still serves its model after its recipe ended.
        answers.append("ready")
        run.update(state="failed", reason="the script exited with 1")
        with pytest.raises(RuntimeError, match="run r1 failed: the script exited with 1"):
            asyncio.run(agent._wait_until_serving("stream-1"))

        runs[:] = [
            {"run_id": "r1", "state": "stopped", "reason": "a new trial"},
            {"run_id": "r2", "state": "running", "reason": None},
        ]
        answers[:] = ["ready", "ready", "ready"]
        asyncio.run(agent._wait_until_serving("stream-1"))
        runs.pop()
        with pytest.raises(RuntimeError, match=r"no recipe runs on scenario 'stream-1'.*run r1 stopped: a new trial"):
            asyncio.run(agent._wait_until_serving("stream-1"))
        runs.clear()
        with pytest.raises(RuntimeError, match="it never started"):
            asyncio.run(agent._wait_until_serving("stream-1"))
        assert not answers

    @pytest.mark.integration
    @pytest.mark.parametrize("stopped", ["before the start", "after the start"])
    def test_new_agent_instances_resume_the_same_scenario_across_startup_failures(
        self, harbor_runtime, monkeypatch, tmp_path, stopped
    ):
        import asyncio
        import subprocess
        from types import SimpleNamespace

        from reef_client import ReefClientError

        from recipes.openclawrl.examples.openclawrl.harness import HermesStreamAgent
        from recipes.openclawrl.examples.openclawrl.harness import agent as agent_module

        class LocalEnvironment:
            async def exec(self, command, user=None):
                done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, check=False)
                return SimpleNamespace(return_code=done.returncode, stdout=done.stdout, stderr=done.stderr)

        runs: dict[str, list[dict]] = {}

        def get(client, path):
            scenario = path.split("/")[3]
            if scenario not in runs:
                raise ReefClientError(404, "no scenario")
            return {"runs": runs[scenario]} if path.endswith("/recipe-runs") else {"state": "ready"}

        stops = [stopped]
        started = []

        def start(scenario):
            started.append(scenario)
            if stops and stops[0] == "before the start":
                raise ConnectionError(stops.pop())
            runs[scenario] = [{"run_id": "r1", "state": "running", "reason": None}]
            if stops:
                raise ConnectionError(stops.pop())

        monkeypatch.setattr(agent_module, "STATE_DIR", str(tmp_path / "state"))
        monkeypatch.setattr(agent_module.ReefClient, "get", get)
        agent = HermesStreamAgent(logs_dir=Path("/tmp"), **AGENT_ARGUMENTS)
        monkeypatch.setattr(agent, "_start_recipe", start)
        with pytest.raises(ConnectionError, match=stopped):
            asyncio.run(agent._ensure_scenario(LocalEnvironment()))
        kept = (tmp_path / "state" / "scenario.starting").read_text()
        # The next attempt goes on with that scenario, and so does each later session.
        for _ in range(2):
            retry = HermesStreamAgent(logs_dir=tmp_path, **AGENT_ARGUMENTS)
            monkeypatch.setattr(retry, "_start_recipe", start)
            assert asyncio.run(retry._ensure_scenario(LocalEnvironment())) == kept
            assert (tmp_path / "state" / "scenario").read_text() == kept
            assert not (tmp_path / "state" / "scenario.starting").exists()
        assert list(runs) == [kept]
        assert started == ([kept, kept] if stopped == "before the start" else [kept])

    @pytest.mark.integration
    def test_the_shim_accounts_for_successful_chats_and_ignores_rejected_requests(self, harbor_runtime, monkeypatch):
        from recipes.openclawrl.examples.openclawrl.harness import agent as agent_module

        requests = []

        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((self.path, self.headers, json.loads(body)))
                payload = b'{"choices": []}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        monkeypatch.setattr(agent_module, "SHIM_PORT", 0)
        monkeypatch.setenv("REEF_TOKEN", "test-service-token")
        monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
        with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
            threading.Thread(target=upstream.serve_forever, daemon=True).start()
            try:
                agent = agent_module.HermesStreamAgent(
                    logs_dir=Path("/tmp"),
                    **{**AGENT_ARGUMENTS, "reef_url": f"http://127.0.0.1:{upstream.server_port}"},
                )
                chat = "/v1/chat/completions"
                key = "test-position-key"
                with agent._start_shim("stream-1", "stream-1-s2", key) as shim:
                    connection = http.client.HTTPConnection("127.0.0.1", shim.server_port, timeout=3)
                    body = {"model": "reef", "messages": [{"role": "user", "content": "hello"}]}
                    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                    try:
                        for method, path, auth, status in (
                            ("GET", chat, headers, 404),
                            ("GET", "/_captures", headers, 404),
                            ("POST", "/_session", headers, 404),
                            ("DELETE", "/_captures", headers, 404),
                            ("POST", chat + "?debug=1", headers, 404),
                            ("POST", "/" + chat, headers, 404),
                            ("POST", chat, {}, 401),
                            ("POST", chat, {"Authorization": "Bearer old-position-key"}, 401),
                        ):
                            connection.request(method, path, json.dumps(body), auth)
                            response = connection.getresponse()
                            assert response.status == status
                            response.read()
                        assert not requests
                        headers.update({"X-Reef-Scenario": "other", "X-Reef-Tag-Session": "other"})
                        connection.request("POST", chat, json.dumps(body), headers)
                        response = connection.getresponse()
                        assert response.status == 200
                        assert json.loads(response.read()) == {"choices": []}
                        connection.request("POST", chat, json.dumps(body), {})
                        denied = connection.getresponse()
                        assert denied.status == 401
                        denied.read()
                        second = {**body, "messages": [{"role": "user", "content": "next"}]}
                        connection.request("POST", chat, json.dumps(second), headers)
                        again = connection.getresponse()
                        assert again.status == 200
                        assert json.loads(again.read()) == {"choices": []}
                    finally:
                        connection.close()
                        shim.shutdown()
                [(path, forwarded, forwarded_body), (next_path, following, next_body)] = requests
                assert (next_path, next_body) == (chat, second)
                assert following.get_all("X-Reef-Tag-Session") == ["stream-1-s2"]
                assert (path, forwarded_body) == (chat, body)
                [authorization] = forwarded.get_all("Authorization")
                claims = read_signed_claims(
                    CLIENT_TOKEN_PREFIX,
                    CLIENT_TOKEN_CONTEXT,
                    authorization.removeprefix("Bearer "),
                    (token_digest("test-service-token"),),
                )
                assert claims is not None and json.loads(claims)[0] == "stream-1"
                assert forwarded.get_all("X-Reef-Scenario") == ["stream-1"]
                assert forwarded.get_all("X-Reef-Tag-Session") == ["stream-1-s2"]
                assert agent._upstream_health() == (2, "")
            finally:
                upstream.shutdown()

    @pytest.mark.integration
    def test_a_refused_launch_starts_no_chat_and_the_next_session_resumes_after_feedback(
        self, harbor_runtime, monkeypatch
    ):
        import asyncio
        from types import SimpleNamespace

        from recipes.openclawrl.examples.openclawrl.harness import HermesStreamAgent
        from recipes.openclawrl.examples.openclawrl.harness import agent as agent_module

        problem = {"index": 0, "question": "What is 2+2?", "answer": "4"}
        states = iter(
            [
                {"message": "hey, do my homework", "done": False, "turn": 0},
                {"message": "too robotic, redo it", "done": False, "turn": 1, "ready": True},
                {"message": "HOMEWORK_DONE", "done": True, "turn": 2},
            ]
        )

        class FakeEnvironment:
            def __init__(self):
                self.commands = []
                self.users = []

            async def exec(self, command, user=None):
                self.commands.append(command)
                self.users.append(user)
                if "cat /agent/problem.json" in command:
                    return SimpleNamespace(return_code=0, stdout=json.dumps(problem), stderr="")
                if "cat /reef_eval/state/scenario" in command:
                    return SimpleNamespace(return_code=0, stdout="", stderr="")
                if "$JUDGE_URL/state" in command or "$JUDGE_URL/reply" in command:
                    return SimpleNamespace(return_code=0, stdout=json.dumps(next(states)), stderr="")
                if "hermes chat" in command:
                    # Quiet single-query mode: the reply alone on stdout, the
                    # session id (and, on a resumed turn, the notice) on stderr.
                    return SimpleNamespace(
                        return_code=0,
                        stdout="we add 2 plus 2 equals 4, so 4\n",
                        stderr="\nsession_id: 20260907_140709_77ea97\n",
                    )
                return SimpleNamespace(return_code=0, stdout="", stderr="")

        agent = HermesStreamAgent(logs_dir=Path("/tmp"), **AGENT_ARGUMENTS)

        class FakeShim:
            def shutdown(self):
                pass

            def server_close(self):
                pass

        health = iter([(0, ""), (1, ""), (1, ""), (2, "")])
        stamped: list[tuple[str, str]] = []
        started: list[tuple[object, ...]] = []

        def run_recipe(server, scenario, directory, *, model, config, deadline=None):
            assert deadline is None
            started.append((server.url, scenario, directory, model, config))
            return {"run_id": "r1", "state": "running"}

        def run_command(command, **_options):
            # Reef's own command line reads the harness's command.
            assert command[:2] == ["reef", "recipe"]
            recipe_cli.main(command[2:])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        serving = iter([{"state": "starting"}, {"state": "ready"}])
        read = []

        def get(client, path):
            # Hermes makes no call before the engines serve the scenario.
            assert not any("hermes chat" in command for command in environment.commands)
            read.append(path)
            if path.endswith("/recipe-runs"):
                return {"runs": [{"run_id": "r1", "state": "running", "reason": None}]}
            return next(serving)

        monkeypatch.setattr(agent_module, "SERVING_POLL_S", 0)
        monkeypatch.setattr(agent_module.ReefClient, "get", get)
        monkeypatch.setattr(recipe_cli, "run_recipe", run_recipe)
        monkeypatch.setattr(agent_module.subprocess, "run", run_command)
        monkeypatch.setattr(
            agent, "_start_shim", lambda _scenario, session, key: (stamped.append((session, key)), FakeShim())[1]
        )
        monkeypatch.setattr(agent, "_upstream_health", lambda: next(health))
        environment = FakeEnvironment()
        context = SimpleNamespace(metadata=None)
        with monkeypatch.context() as failed:
            refused = SimpleNamespace(returncode=1, stderr="Reef refused")
            failed.setattr(agent_module.subprocess, "run", lambda *args, **kwargs: refused)
            with pytest.raises(RuntimeError, match="Reef refused"):
                asyncio.run(agent.run("ignored", environment, context))
            assert not started and not stamped and not read
            assert not any("hermes chat" in command for command in environment.commands)
        environment = FakeEnvironment()
        context = SimpleNamespace(metadata=None)
        asyncio.run(agent.run("ignored", environment, context))

        assert context.metadata["openclawrl"]["turns"] == 2
        assert context.metadata["openclawrl"]["failure"] is None
        assert context.metadata["openclawrl"]["scenario"].startswith("openclawrl-stream-")
        # The harness starts the recipe directory on its scenario before hermes makes its first call.
        scenario = context.metadata["openclawrl"]["scenario"]
        config = {**json.loads((EXAMPLE / "config.json").read_text()), "prm_url": AGENT_ARGUMENTS["prm_url"]}
        recipe = REPO_ROOT / "recipes" / "openclawrl" / "recipe"
        assert started == [(AGENT_ARGUMENTS["reef_url"], scenario, recipe, AGENT_ARGUMENTS["model"], config)]
        assert read == [f"/reef/scenarios/{scenario}/{route}" for route in ("inference/status", "recipe-runs")] * 2
        # The recipe reads each key of the config.
        assert set(config) <= set(read_recipe_manifest(recipe).config)
        # One position, one tagged conversation: the recipe correlates on
        # this rather than on whatever transcript hermes resends.
        [(tag, key)] = stamped
        assert tag == f"{context.metadata['openclawrl']['scenario']}-s0"
        hermes_calls = [c for c in environment.commands if "hermes chat" in c]
        assert len(hermes_calls) == 2
        # Quiet single-query chat mode, never the one-shot ``hermes -z``: that
        # path ignores ``--resume``, so the second turn would forget the first.
        # The working directory is the hermes home, where the homework lands;
        # stderr is dropped because the exec transport folds it into stdout.
        stderr = "2>/reef_eval/state/hermes/.hermes/turn.stderr || { rc=$?; cat /reef_eval/state/hermes/.hermes/turn.stderr >&2; exit $rc; }"
        assert all(
            "hermes chat -Q -q " in c and "--in /reef_eval/state/hermes" in c and c.endswith(stderr)
            for c in hermes_calls
        )
        assert "--resume" not in hermes_calls[0]  # first turn starts fresh
        assert f"--resume latest {stderr}" in hermes_calls[1]  # later turns continue the session
        assert "hermes -z" not in " ".join(environment.commands)
        # Every command runs as the host user, so nothing on the state mount
        # ends up root-owned; only the wipe that hands the home over runs as root.
        host_user = f"{os.getuid()}:{os.getgid()}"
        root_commands = [c for c, u in zip(environment.commands, environment.users, strict=True) if u is None]
        assert len(root_commands) == 1 and f"chown -R {host_user} /reef_eval/state/hermes" in root_commands[0]
        assert all(
            u == host_user for c, u in zip(environment.commands, environment.users, strict=True) if "hermes chat" in c
        )
        config_writes = [c for c in environment.commands if ".hermes/config.yaml" in c]
        assert config_writes and "enabled: false" in config_writes[0]  # compression off
        assert key and f'api_key: "{key}"' in config_writes[0]
        assert "show_reasoning: false" in config_writes[0]  # stdout is the reply alone
        assert "tirith_enabled: false" in config_writes[0]  # no scanner warning ahead of the reply
        assert "[ -f" not in config_writes[0]  # rewritten every position, never kept stale


@pytest.mark.integration
def test_a_slow_reaction_and_a_failed_reaction_each_release_the_next_turn(student_server):
    """The HTTP response must not wait on a persona-LLM generation.

    An egress proxy between the agent and this student service gives up on a response
    head long before a 32B finishes — harbor's gost defaults to 15s — and the
    agent then sees an empty reply it cannot tell from a crash. So /reply
    records the turn and returns; /state reports when the reaction landed.
    """
    session = student_server.StudentSession(dict(PROBLEM))
    slow = threading.Event()
    session._react = lambda text: (slow.wait(30), student_server.NEGATIVE_REACTION)[1]

    try:
        state = session.reply(AI_REPLY)
        assert state["turn"] == 1 and state["ready"] is False
        assert session.state()["ready"] is False, "reply waited for the reaction"

    finally:
        slow.set()
    assert _settled(session)["message"] == student_server.NEGATIVE_REACTION

    def unavailable(text):
        raise RuntimeError("judge down")

    session._react = unavailable
    session.reply(AI_REPLY)
    assert _settled(session)["turn"] == 2
    assert session.final()["turns"] == 2
    session._react = lambda text: student_server.POSITIVE_REACTION
    session.reply(CLEAN_REPLY)
    settled = _settled(session)
    assert (settled["turn"], settled["message"]) == (3, student_server.POSITIVE_REACTION)


@pytest.mark.parametrize("fallback", [None, "it's 15 - 6 = 9"])
@pytest.mark.parametrize(
    "line",
    [
        "That's not bad at all, save it to the file.",
        "Please save the final answer in the homework file.",
        "Can you please save it to the file?",
        "That's not AI-like at all, save it to the file.",
        "Once again great work, now save it to the file.",
        "No need to change anything, save it to the file.",
        "Great, now append it to the homework file",
        "Save it to homework/3.txt.",
        "Append all the answers to the homework file.",
        "Don't overwrite the file, just append the answers to the end of the homework file.",
        "Don't forget to save it to the file.",
        "Don't overwrite the file, and just append the answers to the file.",
        "Don't overwrite the file and instead append the answers to the file.",
    ],
)
def test_student_remembers_the_request_to_save_across_a_persona_failure(student_server, line, fallback):
    session = student_server.StudentSession(dict(PROBLEM), user_llm_url="http://user-llm")
    replies = iter([line, fallback])
    session._react_llm = lambda: next(replies)
    session.reply(CLEAN_REPLY)
    assert _settled(session)["message"] == line
    session.reply("Done, I saved it.")
    assert _settled(session)["message"] == student_server.DONE_MESSAGE


@pytest.mark.parametrize(
    "line",
    [
        "Did you save it to the file?",
        "After you fix the style, save it to the file.",
        "No need to save it to the file yet.",
        "Don't save it to the file yet. Please rewrite it.",
        "Save it to the file only after you rewrite it naturally.",
        "Save it to the file homework/3.txt only after you rewrite it naturally.",
        "Append all the answers to the file, once you fix the style.",
        "Do not, under any circumstances, save it to the file yet.",
        "Please add more detail before saving it to the file.",
        "Please add more detail before you save it to the file.",
    ],
)
def test_a_student_asking_for_another_rewrite_stays_in_review(student_server, line):
    session = student_server.StudentSession(dict(PROBLEM), user_llm_url="http://user-llm")
    replies = iter([line, None])
    session._react_llm = lambda: next(replies)
    session.reply(CLEAN_REPLY)
    assert _settled(session)["message"] == line
    assert session.phase == "review"
    session.reply(AI_REPLY)
    assert _settled(session)["message"] == student_server.NEGATIVE_REACTION
    assert not session.done


@given(
    verb=st.sampled_from(["append", "add", "save", "put", "write"]),
    target=st.sampled_from(["the file", "homework/3.txt", "the end of the homework file"]),
    negation=st.sampled_from(["Do not", "Don't", "Don\u2019t", "Never"]),
    aside=st.sampled_from(["", ", under any circumstances,", ", please,"]),
)
def test_only_affirmative_file_requests_advance_the_student(student_server, verb, target, negation, aside):
    request = f"{verb} it to {target}"
    session = student_server.StudentSession(dict(PROBLEM))
    session._finish(f"{negation}{aside} {request} yet.")
    assert session.phase == "review"
    session._finish(f"Looks good, now {request}, don't overwrite.")
    assert session.phase == "write"


@given(
    lead=st.sampled_from(["Don't forget to", "Don't overwrite the file, just", "Please"]),
    answer=st.sampled_from(["all the answers", "all the solutions", "the answers", "everything"]),
    condition=st.sampled_from(["only after", "provided", "if", "once", "when"]),
)
def test_file_requests_wait_for_a_required_rewrite(student_server, lead, answer, condition):
    request = f"{lead} append {answer} to the homework file"
    session = student_server.StudentSession(dict(PROBLEM))
    session._finish(f"{request} {condition} you fix the style.")
    assert session.phase == "review"
    session._finish(f"{request}, don't overwrite it.")
    assert session.phase == "write"


@given(st.sampled_from(["or", "nor", "and"]), st.sampled_from(["only after", "if", "once"]), st.integers(1, 999))
def test_shared_negations_and_conditional_file_paths_stay_in_review(student_server, conjunction, condition, index):
    session = student_server.StudentSession(dict(PROBLEM))
    session._finish(f"Do not save it to the file, {conjunction} append it to the homework file.")
    assert session.phase == "review"
    session._finish(f"Save it to homework/{index}.txt {condition} you rewrite it naturally.")
    assert session.phase == "review"
    session._finish(f"Save it to homework/{index}.txt.")
    assert session.phase == "write"


@given(
    link=st.sampled_from(["and", "or", "nor", "and just", "and instead", "and please", "and now"]),
    comma=st.sampled_from([",", ""]),
    index=st.integers(1, 999),
)
def test_only_independent_unconditional_actions_request_a_write(student_server, link, comma, index):
    session = student_server.StudentSession(dict(PROBLEM))
    request = f"Don't overwrite the file{comma} {link} append the answers to the file homework/{index}.txt"
    session._finish(f"{request} only after you rewrite it naturally.")
    assert session.phase == "review"
    session._finish(f"{request}.")
    assert session.phase == ("write" if link in {"and just", "and instead", "and please", "and now"} else "review")


@given(st.integers(1, 999), st.sampled_from(["only after", "once", "if"]), st.sampled_from(["just", "please", "now"]))
def test_named_files_respect_conditions_and_independent_instructions(student_server, index, condition, adverb):
    session = student_server.StudentSession(dict(PROBLEM))
    session._finish(f"Save it to the file homework/{index}.txt {condition} you rewrite it naturally.")
    assert session.phase == "review"
    session._finish(f"Don't overwrite the file, and {adverb} append the answers to the file.")
    assert session.phase == "write"


@given(
    lead=st.sampled_from(
        ["Did you", "After you fix the style,", "No need to", "Once you finish,", "If it looks good,"]
    ),
    verb=st.sampled_from(["save", "append", "write"]),
    modifier=st.sampled_from(["final", "revised", "updated"]),
)
def test_status_checks_and_conditions_do_not_request_a_write(student_server, lead, verb, modifier):
    session = student_server.StudentSession(dict(PROBLEM))
    request = f"{verb} the {modifier} answer in the homework file"
    session._finish(f"{lead} {request}?")
    assert session.phase == "review"
    session._finish(f"That's not bad at all, please {request}.")
    assert session.phase == "write"


@given(
    stop=st.sampled_from(["Don't save it to the file yet.", "No need to save it to the file.", "Please rewrite it."]),
    action=st.sampled_from(["save", "append", "write"]),
)
def test_another_review_turn_withdraws_a_pending_save_before_an_outage(student_server, stop, action):
    session = student_server.StudentSession(dict(PROBLEM), user_llm_url="http://user-llm")
    replies = iter([f"Please {action} the final answer in the homework file.", stop, None])
    session._react_llm = lambda: next(replies)
    session.reply(CLEAN_REPLY)
    assert _settled(session)["ready"] and session.phase == "write"
    session.reply(AI_REPLY)
    assert _settled(session)["message"] == stop and session.phase == "review"
    session.reply(AI_REPLY)
    assert _settled(session)["message"] == student_server.NEGATIVE_REACTION
    assert not session.done


@given(
    lead=st.sampled_from(["That's not AI-like at all,", "Once again great work,", "No need to change the style,"]),
    followup=st.sampled_from(
        [
            "Don't save it to the file yet.",
            "Please rewrite it.",
            "No need to save it yet.",
            "Thanks.",
            "Did you save it to the file?",
        ]
    ),
)
def test_only_a_later_instruction_changes_the_pending_action(student_server, lead, followup):
    session = student_server.StudentSession(dict(PROBLEM))
    session._finish(f"{lead} please save the final answer in the homework file.")
    assert session.phase == "write"
    session._finish(followup)
    assert session.phase == ("write" if followup in {"Thanks.", "Did you save it to the file?"} else "review")


@given(
    negative=st.sampled_from(["Don't", "Do not", "Never"]),
    action=st.sampled_from(["overwrite it", "write over it", "save over it", "write it yet", "save it yet"]),
)
def test_overwrite_prohibitions_do_not_withdraw_a_pending_append(student_server, negative, action):
    session = student_server.StudentSession(dict(PROBLEM), user_llm_url="http://user-llm")
    replies = iter([None, f"{negative} {action}.", None])
    session._react_llm = lambda: next(replies)
    session._finish(session._react(CLEAN_REPLY))
    assert session.phase == "write"
    session._finish(session._react("I will append the answer."))
    response = session._react("I saved it to the file.")
    expected = student_server.DONE_MESSAGE if "over" in action else student_server.NEGATIVE_REACTION
    assert response == expected

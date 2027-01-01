"""Host-side contracts of the CEO-Bench example (recipes/sao/examples/ceobench)."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import runpy
import subprocess
import sys
import threading
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise, product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import openai
import pytest
import yaml
from aiohttp import web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.example_entrypoints import EXAMPLE_DIRS, load_harness
from tests.support.served_app import Served

EXAMPLE_DIR = EXAMPLE_DIRS["ceobench"]
SCORE_PATH = EXAMPLE_DIR / "harbor" / "tests" / "score.py"
ENGINE_PATH = EXAMPLE_DIR / "harbor" / "environment" / "engine.py"
PACKAGE = "_reef_ceobench_example_harness"


def load_modules(monkeypatch):
    agent, report = load_harness(monkeypatch, "ceobench")
    return SimpleNamespace(
        agent=agent,
        report=report,
        tools=importlib.import_module(f"{PACKAGE}.tools"),
        harbor_agent=importlib.import_module(f"{PACKAGE}.harbor_agent"),
    )


def provide_harness(monkeypatch):
    """Make ``harness.report`` importable, as run.sh installs it for run.py."""
    monkeypatch.setitem(sys.modules, "harness", ModuleType("harness"))
    monkeypatch.setitem(sys.modules, "harness.report", load_modules(monkeypatch).report)


def load_score_module():
    return SimpleNamespace(**runpy.run_path(str(SCORE_PATH), run_name="score"))


def dashboard(week: int, day: int, cash: int, *, subscribers: int = 0, seats: int = 0, prices=(0, 0, 0)) -> str:
    a, b, c = prices
    return (
        f"=== Week {week} Dashboard (Day {day}) ===\n\nCash: ${cash:,}\n"
        f"Individual Subscribers: {subscribers}\nEnterprise Subscribed Seats: {seats}\nOpen Issues: 0\n\n"
        f"--- Current Config ---\nPrices: A=${a}, B=${b}, C=${c}\nModel Tiers: A=1, B=1, C=1\n"
    )


def start(report, week: int, day: int, cash: float, *, subscribers=0, seats=0, prices=(0.0, 0.0, 0.0), mrr=None):
    return report.WeekStart(week, day, cash, subscribers, seats, prices, mrr)


def turn(receipt: str, prompt_tokens: int, completion_tokens: int, *, command=None, tool=None) -> dict:
    """A captured turn; by default its response calls ``next-week``, a decision."""
    if tool is not None:
        name, arguments = tool
    else:
        name, arguments = "bash", {"command": command or "./novamind-operation next-week 'rationale'"}
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ],
    }
    return {
        "status": 200,
        "receipt": receipt,
        "request": {"messages": []},
        "response": {
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        },
    }


def tool_call(call_id: str, name: str, arguments) -> SimpleNamespace:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=text), model_extra={})


def response(
    *calls, content: str = "", prompt_tokens: int = 10, completion_tokens: int = 3
) -> openai.types.chat.ChatCompletion:
    """A real SDK response, including its optional token detail fields."""
    return openai.types.chat.ChatCompletion.model_validate(
        {
            "id": "completion-test",
            "created": 0,
            "model": "reef",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if calls else "stop",
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {"name": call.function.name, "arguments": call.function.arguments},
                                **call.model_extra,
                            }
                            for call in calls
                        ]
                        or None,
                    },
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
    )


class Model:
    """A scripted model behind the OpenAI client interface, recording each request."""

    def __init__(self, responses, capture=None) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.capture = capture
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if self.capture is not None:
            message = response.choices[0].message
            self.capture.turns.append(
                {
                    "status": 200,
                    "receipt": f"r-{len(self.requests)}",
                    "request": kwargs,
                    "response": {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": message.content,
                                    "tool_calls": [
                                        {
                                            "id": c.id,
                                            "type": "function",
                                            "function": {"name": c.function.name, "arguments": c.function.arguments},
                                        }
                                        for c in (message.tool_calls or [])
                                    ],
                                }
                            }
                        ],
                        "usage": {
                            "prompt_tokens": response.usage.prompt_tokens,
                            "completion_tokens": response.usage.completion_tokens,
                        },
                    },
                }
            )
        return response


class Capture:
    def __init__(self) -> None:
        self.turns: list[dict] = []

    def snapshot(self):
        return list(self.turns)

    def __len__(self) -> int:
        return len(self.turns)


class Notes:
    def __init__(self, text: str | None = None) -> None:
        self.text = text

    def memory(self):
        return self.text


class Client:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def report(self, scenario, payload, *, recipe=None):
        self.calls.append((scenario, payload))
        return {"accepted": True}


class Steps:
    def __init__(self, counts) -> None:
        self.counts = list(counts)

    def training_steps(self):
        return self.counts.pop(0) if len(self.counts) > 1 else self.counts[0]


class Simulation:
    """A two-week company: ``next-week`` moves the day by seven and grows the base a little."""

    def __init__(self, total_days: int = 14) -> None:
        self.day = 0
        self.cash = 1_000_000
        self.subscribers = 0
        self.total_days = total_days

    def dashboard(self) -> str:
        return dashboard(self.day // 7, self.day, self.cash, subscribers=self.subscribers, prices=(10, 39, 99))

    def status(self) -> dict:
        return {"day": self.day, "cash": self.cash, "subscribers": self.subscribers, "timed_out": False}

    def advance(self) -> None:
        self.day += 7
        self.cash -= 10_000
        self.subscribers += 5


class Task:
    """The task container as the harness drives it, over the simulation above."""

    def __init__(self, simulation: Simulation) -> None:
        self.simulation = simulation
        self.session = None
        self.queries: list[str] = []
        self.commits: list[int] = []
        self.stopped = False
        self.start_kwargs = None

    def start_engine(self, **kwargs):
        self.start_kwargs = kwargs
        self.session = SimpleNamespace(
            run_dir="/workspace/ceobench-runs/run_test",
            workspace="/workspace/ceobench-runs/run_test/agent_workspace",
            session_id="s1",
            port=4242,
            total_days=self.simulation.total_days,
            initial_cash=kwargs["cash"],
        )
        return self.session

    def contract(self, days, model):
        return SimpleNamespace(
            system_prompt=f"PROMPT for {days} days",
            tools=[{"name": "bash", "description": "run bash", "parameters": {"type": "object"}}],
        )

    def status(self):
        return self.simulation.status()

    def dashboard(self):
        return self.simulation.dashboard()

    def query(self, sql):
        self.queries.append(sql)
        return [{"mrr": self.simulation.subscribers * 10.0}]

    def commit_weeks(self, sim_day):
        self.commits.append(sim_day)

    def stop_engine(self):
        self.stopped = True
        return {"final": self.simulation.status(), "copied": True}


class Tools:
    """The agent's tools over the simulation: ``next-week`` advances it, anything else says ok."""

    def __init__(self, simulation: Simulation, memory: str | None = None) -> None:
        self.simulation = simulation
        self.notes = memory
        self.calls: list[tuple[str, dict]] = []
        self.installed = False

    def install(self):
        self.installed = True

    def execute(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "bash" and "next-week" in arguments.get("command", ""):
            self.simulation.advance()
            return SimpleNamespace(result=self.simulation.dashboard(), timeout=None)
        return SimpleNamespace(result="ok", timeout=None)

    def memory(self):
        return self.notes


def create_harness(monkeypatch, modules, tmp_path, *, env=None):
    """A Harbor agent with its service settings set, week reporting initialized from ``env``."""
    for key, value in {"CEOBENCH_CREDIT_WEEKS": "1", **(env or {})}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("REEF_SERVICE_URL", "http://10.0.0.7:28900")
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("REEF_SCENARIO", "ceobench-host-test")
    monkeypatch.setenv("CEOBENCH_LLM_TIMEOUT_S", "30")
    monkeypatch.setenv("CEOBENCH_BASH_TIMEOUT_S", "60")

    def initialize_base(self):
        self.model_name = "reef"
        self.logs_dir = tmp_path / "agent"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("ceobench-test")

    monkeypatch.setattr(modules.harbor_agent.BaseAgent, "__init__", initialize_base)
    monkeypatch.setattr(modules.harbor_agent, "ReefClient", lambda *args, **kwargs: Client())
    return modules.harbor_agent.HarborAgent(seed=7, days=14)


def play(monkeypatch, modules, harness, task, tools, responses):
    """Run one rollout of the harness against ``task`` and ``tools`` with a scripted model; return the context."""
    capture = Capture()
    model = Model(responses, capture)
    server = SimpleNamespace(server_address=("127.0.0.1", 29123), stopped=False)
    server.shutdown = lambda: setattr(server, "stopped", True)

    @contextmanager
    def start_proxy(proxy_key):
        harness.capture = capture
        server.key = proxy_key
        yield server

    downloads = []

    class Environment:
        async def download_dir(self, source, target):
            downloads.append((source, Path(target)))

    def openai_client(**kwargs):
        assert kwargs["api_key"] == server.key
        assert server.key != harness.token
        kwargs["http_client"].close()
        return model

    monkeypatch.setattr(harness, "start_proxy", start_proxy)
    monkeypatch.setattr(modules.harbor_agent, "TaskContainer", lambda environment, loop: task)
    monkeypatch.setattr(modules.harbor_agent, "ContainerTools", lambda environment, loop, **kwargs: tools)
    monkeypatch.setattr(modules.harbor_agent.openai, "OpenAI", openai_client)
    context = SimpleNamespace(metadata={}, n_input_tokens=0, n_output_tokens=0)
    asyncio.run(harness.run("play", Environment(), context))
    assert server.stopped and task.stopped and tools.installed
    return context, model, downloads


# ---------------------------------------------------------------------------
# The benchmark's agent loop (harness/agent.py)


@pytest.mark.integration
def test_weekly_resets_rebuild_memory_without_changing_the_benchmark_request(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    tools = [{"name": "bash", "description": "Run bash", "parameters": {"type": "object", "properties": {}}}]
    model = Model(
        [
            response(tool_call("c1", "bash", {"command": "ls"}), prompt_tokens=40, completion_tokens=5),
            response(tool_call("c2", "bash", {"command": "./novamind-operation next-week"})),
            response(tool_call("c3", "bash", {"command": "cat MEMORY.md"})),
        ]
    )
    notes = Notes()
    agent = modules.agent.BashAgent(model, "reef", "PROMPT", tools, notes)

    first = agent.act(dashboard(0, 0, 1_000_000), {"day": 0, "cash": 1_000_000})
    assert first.tool == "bash" and first.arguments == {"command": "ls"}
    # Week 0 is played without a system prompt: the benchmark's conversation starts empty.
    assert [m["role"] for m in model.requests[0]["messages"]] == ["user"]

    request = model.requests[0]
    assert set(request) == {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "max_completion_tokens",
        "temperature",
        "reasoning_effort",
    }
    assert request["model"] == "reef" and request["tool_choice"] == "auto" and request["temperature"] == 1.0
    assert request["max_completion_tokens"] == 16384 and request["reasoning_effort"] == "none"
    assert request["tools"] == [{"type": "function", "function": tools[0]}]
    assert (agent.total_input_tokens, agent.total_output_tokens) == (40, 5)

    second = agent.act("docs  novamind-operation", {"day": 0, "cash": 1_000_000})
    assert second.arguments == {"command": "./novamind-operation next-week"}
    tool_message = model.requests[1]["messages"][-1]
    assert tool_message == {
        "role": "tool",
        "content": "docs  novamind-operation",
        "tool_call_id": "c1",
        "name": "bash",
    }

    notes.text = "# Notes\nkeep prices"
    agent.act(dashboard(1, 7, 990_000), {"day": 7, "cash": 990_000})
    messages = model.requests[2]["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"].startswith("PROMPT\n\n## Your MEMORY.md (auto-loaded)\n\n")
    assert messages[0]["content"].endswith("at the start of every day.\n\n# Notes\nkeep prices")
    assert messages[1]["content"].startswith("=== Week 1 Dashboard (Day 7) ===")
    assert agent.total_turns == 3 and agent.current_day == 7 and agent.turns_today == 1

    assert (agent.total_input_tokens, agent.total_output_tokens) == (60, 11)
    for sent in model.requests[1:]:
        assert {k: v for k, v in sent.items() if k != "messages"} == {
            k: v for k, v in request.items() if k != "messages"
        }


@pytest.mark.integration
def test_skipped_calls_retain_provider_fields_and_missing_usage_does_not_shift_totals(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    call = tool_call("c1", "read_file", {"path": "README.md"})
    call.model_extra = {"extra_content": {"provider": {"signature": "opaque"}}}
    first = response(call, tool_call("c2", "glob_files", {"pattern": "*"}))
    first.usage = None
    model = Model(
        [
            first,
            response(tool_call("c3", "bash", {"command": "ls"})),
        ]
    )
    agent = modules.agent.BashAgent(model, "reef", "PROMPT", [], Notes())

    action = agent.act("dashboard", {"day": 0})
    assert (action.tool, action.arguments) == ("read_file", {"path": "README.md"})

    assert (agent.total_input_tokens, agent.total_output_tokens) == (0, 0)
    agent.act("# README", {"day": 0})
    messages = model.requests[1]["messages"]
    assert messages[1]["role"] == "assistant" and [c["id"] for c in messages[1]["tool_calls"]] == ["c1", "c2"]
    assert messages[2] == {
        "role": "tool",
        "content": "[Skipped - only one tool per turn. Call glob_files again if needed.]",
        "tool_call_id": "c2",
        "name": "glob_files",
    }
    assert messages[3] == {"role": "tool", "content": "# README", "tool_call_id": "c1", "name": "read_file"}

    assert messages[1]["tool_calls"][0]["extra_content"] == call.model_extra["extra_content"]
    assert (agent.total_input_tokens, agent.total_output_tokens) == (10, 3)


@pytest.mark.integration
def test_missing_calls_and_invalid_json_never_dispatch_an_action_or_pollute_later_feedback(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    model = Model(
        [
            response(content="Let me think."),
            response(tool_call("c1", "bash", '{"command": "echo \\$HOME"}')),
            response(tool_call("c2", "bash", {"command": "ls"})),
            response(tool_call("c3", "bash", {"command": "pwd"})),
        ]
    )
    agent = modules.agent.BashAgent(model, "reef", "PROMPT", [], Notes())

    action = agent.act("dashboard", {"day": 0})

    assert action.arguments == {"command": "ls"} and agent.total_turns == 3
    messages = model.requests[2]["messages"]
    assert messages[1] == {"role": "assistant", "content": "Let me think."}
    assert messages[2] == {"role": "user", "content": modules.agent.NO_TOOL_FEEDBACK}
    assert messages[3]["role"] == "user" and messages[3]["content"].startswith(
        "Your previous response contained invalid JSON in the `bash` tool_call arguments.\nJSON decode error: "
    )
    assert "Shell-style escapes like \\$ or \\! are NOT valid JSON." in messages[3]["content"]
    # The response with the invalid call was never added to the conversation.
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "user"]

    assert agent.act("files", {"day": 0}).arguments == {"command": "pwd"}
    messages = model.requests[-1]["messages"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["c2"]
    assert messages[-1]["content"] == "files"


@pytest.mark.integration
def test_transient_failures_back_off_but_a_programming_error_stops_the_next_turn(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    waits = []
    monkeypatch.setattr(modules.agent.time, "sleep", waits.append)
    request = httpx.Request("POST", "http://127.0.0.1:1/v1/chat/completions")
    server_error = openai.APIStatusError("upstream", response=httpx.Response(503, request=request), body=None)
    model = Model(
        [
            server_error,
            openai.APITimeoutError(request=request),
            ValueError("context length exceeded"),
            response(tool_call("c1", "bash", {"command": "ls"})),
            AttributeError("broken client"),
        ]
    )
    agent = modules.agent.BashAgent(model, "reef", "PROMPT", [], Notes())

    action = agent.act("dashboard", {"day": 0})

    assert action.arguments == {"command": "ls"}
    assert waits == [10, 20, 15]  # two retryable backoffs, then the linear wait after feedback
    fed_back = model.requests[3]["messages"][-1]
    assert fed_back["role"] == "user" and fed_back["content"].startswith(
        "The previous API request failed with a non-retryable error:\nValueError: context length exceeded\n\n"
    )
    assert agent.total_turns == 1

    with pytest.raises(AttributeError, match="broken client"):
        agent.act("files", {"day": 0})
    assert len(model.requests) == 5
    assert waits == [10, 20, 15]


@pytest.mark.property
def test_memory_budget_counts_visible_characters_at_the_truncation_boundary(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    notes = Notes()
    agent = modules.agent.BashAgent(Model([]), "reef", "PROMPT", [], notes)
    for character in ("x", "界"):
        for length in (0, 1, 39_999, 40_000, 40_001, 40_010):
            text = character * length
            notes.text = "  \n" + text + "\n"
            prompt = agent.system_prompt_with_memory()
            if not text:
                assert prompt == "PROMPT"
            elif length <= 40_000:
                assert prompt.endswith(text) and "TRUNCATED" not in prompt
            else:
                assert prompt.endswith(
                    text[:40_000] + "\n\n--- MEMORY.md TRUNCATED ---\n"
                    f"Showing first 40,000 of {length:,} characters. "
                    "Use the read_file tool to see the full contents if needed."
                )
                assert character * 40_001 not in prompt


# ---------------------------------------------------------------------------
# The tools (harness/tools.py): the executor script, run here the way the container runs it


def run_tool(modules, workspace: Path, name: str, args: dict, *, bash_timeout: int = 20, port: int = 4242) -> dict:
    call = {"name": name, "args": args, "workspace": str(workspace), "port": port, "bash_timeout": bash_timeout}
    done = subprocess.run(
        [sys.executable, "-c", modules.tools.TOOL_SCRIPT],
        input=json.dumps(call),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.integration
def test_the_workspace_survives_invalid_calls_timeouts_and_truncated_commands(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "hello.txt").write_text("hello\n")

    assert run_tool(modules, workspace, "bash", {"command": "cat hello.txt"}) == {"result": "hello\n"}
    assert run_tool(modules, workspace, "bash", {"command": "true"}) == {"result": "(no output)"}
    assert run_tool(modules, workspace, "bash", {"command": "echo out; echo err 1>&2; exit 3"}) == {
        "result": "out\n\n[stderr]\nerr\n\n[exit code: 3]"
    }
    env = run_tool(modules, workspace, "bash", {"command": 'echo "$HOME|$TMPDIR|$NOVAMIND_API_PORT|$PWD"'})["result"]
    assert env == f"{workspace}|{workspace}|4242|{workspace}\n"
    assert run_tool(modules, workspace, "bash", {"command": ""}) == {"result": "Error: No command provided"}
    long = run_tool(modules, workspace, "bash", {"command": "yes | head -c 40000"})["result"]
    assert len(long) < 31000 and "... (output truncated — exceeded 30,000 character limit) ..." in long
    slow = run_tool(modules, workspace, "bash", {"command": "echo partial; sleep 5"}, bash_timeout=1)
    assert slow == {"result": "partial\n\nError: Command timed out after 1 seconds"}
    advancing = run_tool(
        modules, workspace, "bash", {"command": "./novamind-operation next-week; sleep 5"}, bash_timeout=1
    )
    assert advancing["timeout"] == "next_week timed out after 1s" and "partial_stdout" in advancing
    # The engine's own week-step timeout comes back as an exit code and a marker in the output.
    stalled = run_tool(
        modules, workspace, "bash", {"command": "./novamind-operation next-week; echo step_week_timeout; exit 1"}
    )
    assert stalled["timeout"] == "next_week engine-side timeout (step_week_timeout)"
    for malformed in (["ls"], "ls", 23, True):
        assert run_tool(modules, workspace, "bash", malformed) == {
            "result": "Error: Tool arguments must be a JSON object"
        }
    assert run_tool(modules, workspace, "bash", {"command": "cat hello.txt"}) == {"result": "hello\n"}


@pytest.mark.integration
def test_a_rejected_edit_keeps_the_last_version_readable_across_tool_processes(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    workspace = tmp_path / "ws"
    (workspace / "docs").mkdir(parents=True)
    (workspace / "docs" / "cli.md").write_text("# CLI\nnext-week\nstatus\n")

    assert run_tool(modules, workspace, "write_file", {"path": "daily_scripts/w0.py", "content": "print(1)\n"}) == {
        "result": "File written: daily_scripts/w0.py (9 bytes)"
    }
    assert (
        run_tool(modules, workspace, "read_file", {"path": "docs/cli.md"})["result"]
        == "     1\t# CLI\n     2\tnext-week\n     3\tstatus\n     4\t"
    )
    assert (
        run_tool(modules, workspace, "read_file", {"path": "docs/cli.md", "offset": 2, "limit": 1})["result"]
        == "     2\tnext-week"
    )
    assert run_tool(modules, workspace, "read_file", {"path": "missing.md"}) == {
        "result": "Error: File not found: missing.md"
    }
    assert run_tool(modules, workspace, "read_file", {"path": "docs"}) == {"result": "Error: Not a file: docs"}
    assert run_tool(
        modules, workspace, "edit_file", {"path": "daily_scripts/w0.py", "old_string": "1", "new_string": "2"}
    ) == {"result": "File edited: daily_scripts/w0.py"}
    assert (workspace / "daily_scripts" / "w0.py").read_text() == "print(2)\n"
    assert run_tool(
        modules, workspace, "edit_file", {"path": "daily_scripts/w0.py", "old_string": "x", "new_string": "y"}
    ) == {"result": "Error: old_string not found in daily_scripts/w0.py"}
    assert run_tool(
        modules, workspace, "edit_file", {"path": "docs/cli.md", "old_string": "\n", "new_string": " "}
    ) == {"result": "Error: old_string found 3 times in docs/cli.md (must be unique)"}
    assert run_tool(modules, workspace, "search_files", {"pattern": "week|status", "path": "docs"})["result"] == (
        "docs/cli.md:2: next-week\ndocs/cli.md:3: status"
    )
    assert run_tool(modules, workspace, "search_files", {"pattern": "nothing"}) == {"result": "No matches found."}
    assert run_tool(modules, workspace, "search_files", {"pattern": "("}) == {
        "result": "Error: Invalid regex: missing ), unterminated subpattern at position 0"
    }
    assert run_tool(modules, workspace, "glob_files", {"pattern": "**/*.md"}) == {"result": "docs/cli.md"}
    assert run_tool(modules, workspace, "glob_files", {"pattern": "*.nope"}) == {"result": "No matching files."}
    assert run_tool(modules, workspace, "read_file", {"path": "../outside"}) == {
        "result": "Error: Path escapes workspace: ../outside"
    }
    assert run_tool(modules, workspace, "novamind", {}) == {"result": "Error: Unknown tool 'novamind'"}
    call = {"op": "memory", "workspace": str(workspace)}
    done = subprocess.run(
        [sys.executable, "-c", modules.tools.TOOL_SCRIPT], input=json.dumps(call), capture_output=True, text=True
    )
    assert json.loads(done.stdout) == {"memory": None}

    assert run_tool(modules, workspace, "bash", {"command": "cat daily_scripts/w0.py"}) == {"result": "print(2)\n"}
    assert (workspace / "docs" / "cli.md").read_text() == "# CLI\nnext-week\nstatus\n"
    (workspace / "MEMORY.md").write_text("# Notes")
    reread = subprocess.run(
        [sys.executable, "-c", modules.tools.TOOL_SCRIPT],
        input=json.dumps(call),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(reread.stdout) == {"memory": "# Notes"}


@pytest.mark.integration
def test_container_tools_read_memory_and_resume_as_the_same_user_after_a_timeout(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    calls = []

    class Environment:
        async def upload_file(self, source, target):
            calls.append(("upload", Path(source).read_text()[:60], target))

        async def exec(self, command, env=None, timeout_sec=None, user=None):
            calls.append(("exec", command, user, timeout_sec))
            if "chmod" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0)
            encoded = command.split("printf %s ", 1)[1].split(" |", 1)[0]
            call = json.loads(base64.b64decode(encoded))
            if call.get("op") == "memory":
                return SimpleNamespace(stdout='{"memory": "# notes"}\n', stderr="", return_code=0)
            if "next-week" in call["args"].get("command", ""):
                return SimpleNamespace(
                    stdout='{"timeout": "next_week timed out after 60s", "partial_stdout": "x"}\n',
                    stderr="",
                    return_code=0,
                )
            return SimpleNamespace(
                stdout=json.dumps({"result": f"ran {call['name']} in {call['workspace']} on {call['port']}"}) + "\n",
                stderr="",
                return_code=0,
            )

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        tools = modules.tools.ContainerTools(
            Environment(), loop, workspace="/runs/run_1/agent_workspace", port=4242, user="agent", bash_timeout_s=60
        )
        tools.install()
        assert tools.execute("bash", {"command": "ls"}) == ("ran bash in /runs/run_1/agent_workspace on 4242", None)
        assert tools.execute("bash", {"command": "./novamind-operation next-week"}) == (
            "x",
            "next_week timed out after 60s",
        )
        assert tools.memory() == "# notes"
        assert tools.execute("bash", {"command": "pwd"}) == ("ran bash in /runs/run_1/agent_workspace on 4242", None)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        assert not thread.is_alive()
        loop.close()

    assert calls[0][0] == "upload" and calls[0][2] == "/tmp/reef-ceobench-tools.py" and "tool executor" in calls[0][1]
    assert calls[1] == ("exec", "chmod 644 /tmp/reef-ceobench-tools.py", None, None)
    _kind, command, user, timeout = calls[2]
    assert command.startswith("printf %s ") and command.endswith(
        " | base64 -d | /opt/ceobench/.venv/bin/python /tmp/reef-ceobench-tools.py"
    )
    assert user == "agent" and timeout == 180

    assert [call[2] for call in calls[2:]] == ["agent"] * 4


# ---------------------------------------------------------------------------
# The task container (harness/harbor_agent.py)


@pytest.mark.integration
def test_the_engine_session_survives_a_status_outage_through_commit(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    calls = []

    class Environment:
        async def exec(self, command, cwd=None, env=None, timeout_sec=None):
            calls.append((command, cwd, dict(env or {}), timeout_sec))
            if "ceobench-engine.py start" in command:
                return SimpleNamespace(
                    stdout='{"run_dir": "/runs/run_1", "workspace": "/runs/run_1/agent_workspace", "session_id": "s1", "port": 4242, "total_days": 14, "initial_cash": 1000000.0}\n',
                    stderr="",
                    return_code=0,
                )
            if "ceobench-engine.py commit" in command:
                return SimpleNamespace(stdout='{"committed_through_week": 1}\n', stderr="", return_code=0)
            encoded = command.split("printf %s ", 1)[1].split(" |", 1)[0]
            request = json.loads(base64.b64decode(encoded))
            if "days" in request:
                return SimpleNamespace(
                    stdout=json.dumps({"system_prompt": f"P{request['days']}", "tools": []}) + "\n",
                    stderr="",
                    return_code=0,
                )
            if request["op"] == "query":
                return SimpleNamespace(
                    stdout='{"success": true, "data": {"rows": [{"mrr": 42.0}]}}\n', stderr="", return_code=0
                )
            if request["op"] == "dashboard":
                return SimpleNamespace(
                    stdout='{"dashboard": "=== Week 0 Dashboard (Day 0) ==="}\n', stderr="", return_code=0
                )
            return SimpleNamespace(stdout='{"error": "URLError: refused"}\n', stderr="", return_code=0)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        environ = {"SAAS_BENCH_SOCIAL_POST_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "local", "HOME": "/home/x"}
        task = modules.harbor_agent.TaskContainer(Environment(), loop, environ=environ)
        session = task.start_engine(
            seed=7, days=14, cash=1e6, model="reef", reasoning_effort="none", tool_user="custom-agent"
        )
        assert session.port == 4242 and session.total_days == 14
        assert task.contract(14, "reef").system_prompt == "P14"
        assert task.query("SELECT 1") == [{"mrr": 42.0}]
        assert task.dashboard() == "=== Week 0 Dashboard (Day 0) ==="
        assert task.status() == {"day": 0, "cash": 0, "subscribers": 0, "timed_out": False}  # the benchmark's fallback
        task.commit_weeks(7)
        assert task.query("SELECT 1") == [{"mrr": 42.0}]
        task.commit_weeks(14)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        assert not thread.is_alive()
        loop.close()

    command, cwd, env, timeout = calls[0]
    assert command == (
        "/opt/ceobench/.venv/bin/python /opt/ceobench-engine.py start --runs-dir /workspace/ceobench-runs"
        " --seed 7 --days 14 --cash 1000000.0 --model reef --reasoning-effort none --tool-user custom-agent"
    )
    assert cwd == "/opt/ceobench" and timeout == 600
    assert env == {"SAAS_BENCH_SOCIAL_POST_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "local"}
    # The prompt is built in the checkout, with the request piped straight into the interpreter.
    assert calls[1][1] == "/opt/ceobench" and calls[1][0].startswith("printf %s ")
    assert " | base64 -d | /opt/ceobench/.venv/bin/python -c " in calls[1][0]
    assert calls[2][0].endswith(
        "| python3 -c " + modules.harbor_agent.shlex.quote(modules.harbor_agent.ENGINE_READ_SCRIPT)
    )
    assert calls[-3][0] == (
        "/opt/ceobench/.venv/bin/python /opt/ceobench-engine.py commit --run-dir /runs/run_1"
        " --day 7 --tool-user custom-agent"
    )

    assert calls[-1][0] == calls[-3][0].replace("--day 7", "--day 14")


@pytest.mark.integration
def test_stopping_a_missing_engine_twice_preserves_the_run_configuration(tmp_path, monkeypatch, capsys) -> None:
    run_dir = tmp_path / "run_1"
    (run_dir / "agent_workspace").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"api_server_port": 1, "session_id": "s1"}))
    monkeypatch.setattr(sys, "argv", ["engine.py", "stop", "--run-dir", str(run_dir)])

    runpy.run_path(str(ENGINE_PATH), run_name="__main__")

    answer = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert answer["final"] == {"day": 0, "cash": 0, "subscribers": 0, "timed_out": False} and answer["copied"] is False

    before = (run_dir / "config.json").read_bytes()
    runpy.run_path(str(ENGINE_PATH), run_name="__main__")
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == answer
    assert (run_dir / "config.json").read_bytes() == before


# ---------------------------------------------------------------------------
# Weeks, decisions, and the reward (harness/report.py)


@pytest.mark.property
def test_dashboards_parse_the_week_cash_subscribers_seats_and_prices(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    for week in range(1, 12):
        (opened,) = report.dashboards(
            dashboard(week, 7 * week, 804_817, subscribers=110, seats=2, prices=(18, 39, 99))
        )
        assert opened == report.WeekStart(week, 7 * week, 804_817.0, 110, 2, (18.0, 39.0, 99.0))
        assert opened.run_rate == 110 * 18 + 2 * 99
    negative = "=== Week 37 Dashboard (Day 259) ===\n\nCash: -$66\nIndividual Subscribers: 1\nEnterprise Subscribed Seats: 0\n"
    assert report.dashboards(negative)[0].cash == -66.0 and report.dashboards(negative)[0].prices == (0.0, 0.0, 0.0)
    assert report.dashboards("no dashboard here") == []


@pytest.mark.property
def test_week_start_run_rate_uses_the_engine_mrr_else_the_listed_price_estimate(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    for subscribers in (0, 1, 30):
        for seats in (0, 4, 50):
            for price in (0.0, 10.0):
                values = {"subscribers": subscribers, "seats": seats, "prices": (price, 39.0, 99.0)}
                estimated = subscribers * (price or 39) + seats * 99
                assert start(report, 1, 7, 1.0, **values).run_rate == estimated
                assert start(report, 1, 7, 1.0, **values, mrr=207.0).run_rate == 207.0
    assert start(report, 1, 7, 1.0, subscribers=30).run_rate == 0.0


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(rate=st.integers(0, 9000), horizon=st.integers(0, 6), discount=st.integers(0, 100).map(lambda x: x / 100))
@example(rate=3000, horizon=2, discount=0.8)
def test_weekly_credit_tracks_the_value_horizon_and_the_end_of_the_rollout(rate, horizon, discount) -> None:
    with pytest.MonkeyPatch.context() as changes:
        report = load_modules(changes).report
    # Limit future revenue to the number of weeks left before settlement.
    cash = [1_000_000, 980_000, 985_000, 990_000, 995_000]
    values = [amount + rate * 7 * min(4 - i, horizon) / 30 for i, amount in enumerate(cash)]
    for width in range(1, 6):
        records = report.WeekRecords(total_weeks=4, horizon_weeks=horizon, credit_weeks=width, discount=discount)
        for week, opening in enumerate(cash):
            records.open_week(start(report, week, 7 * week, opening, mrr=rate))
            assert [row[0] for row in records.finished_weeks()] == list(range(week - width + 1))

        closed = records.finished_weeks(final_cash=1_000_000)
        assert len(closed) == len(values)
        for week, cash_end, value_end, credit in closed:
            assert cash_end == [*cash, 1_000_000][week + 1]
            window = [*values, 1_000_000][week : week + width + 1]
            assert value_end == pytest.approx(window[1])
            discounted = 0.0
            for before, after in reversed(list(pairwise(window))):
                discounted = after - before + discount * discounted
            assert credit == pytest.approx(discounted / 1_000_000)
    assert report.valuation(100_000, 3_000, -1, 26) == 100_000


@pytest.mark.property
def test_score_scale_clips_outliers_and_divides_by_the_running_median(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    from statistics import median

    for sign in (-1, 1):
        for sequence in ((-0.17, 0.005, -0.001), (0.0006, 0.0, 0.003, 0.049, 1.0)):
            scale = report.ScoreScale(clip=0.05, floor=0.003)
            history = []
            for raw in sequence:
                clipped = max(-0.05, min(0.05, sign * raw))
                history.append(abs(clipped))
                expected = clipped / max(0.003, median(history))
                assert scale.scale(sign * raw) == pytest.approx(max(-3, min(3, expected)))
    with pytest.raises(ValueError):
        report.ScoreScale(clip=0)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(discount=st.integers(0, 100).map(lambda n: n / 100), final=st.integers(800000, 1200000))
@example(discount=0.5, final=970000)
def test_weekly_credit_follows_the_discounted_cash_path_through_final_settlement(discount, final) -> None:
    with pytest.MonkeyPatch.context() as changes:
        report = load_modules(changes).report
    records = report.WeekRecords(total_weeks=4, credit_weeks=2, discount=discount)
    records.open_week(start(report, 0, 0, 1_000_000.0))
    records.add_turns(0, [turn("r-1", 10, 3, command="cat docs/cli.md"), turn("r-2", 20, 5)])
    records.open_week(start(report, 1, 7, 980_000.0, subscribers=30, prices=(10.0, 39.0, 99.0)))
    records.add_turns(1, [turn("r-3", 30, 7)])
    assert records.finished_weeks() == []  # week 0 needs week 2's opening state too
    records.open_week(start(report, 2, 14, 975_000.0, subscribers=40, prices=(10.0, 39.0, 99.0)))

    value_1 = 980_000 + 300 * 7 * 3 / 30
    value_2 = 975_000 + 400 * 7 * 2 / 30
    (finished,) = records.finished_weeks()
    assert finished == (
        0,
        980_000.0,
        pytest.approx(value_1),
        pytest.approx(((value_1 - 1e6) + discount * (value_2 - value_1)) / 1e6),
    )
    assert records.turns == [
        {"receipt": "r-1", "tokens": 13, "week": 0, "decision": None, "finish_reason": None},
        {"receipt": "r-2", "tokens": 25, "week": 0, "decision": "next_week", "finish_reason": None},
        {"receipt": "r-3", "tokens": 37, "week": 1, "decision": "next_week", "finish_reason": None},
    ]
    # The last weeks close with the rollout's final cash, valued as cash alone.
    closed = {week: (cash_end, value_end) for week, cash_end, value_end, _credit in records.finished_weeks(final)}
    assert closed[2] == (final, final)
    rows = records.summary(final)
    assert [(row["week"], row["turns"], row["decisions"]) for row in rows] == [(0, 2, 1), (1, 1, 1), (2, 0, 0)]

    assert [week for week, *_ in records.finished_weeks(final)] == [0, 1, 2]
    assert records.summary(final) == rows
    assert records.finished_weeks() == [finished]


@pytest.mark.integration
def test_only_executed_tools_change_the_scripts_and_the_decisions_that_earn_credit(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    report = modules.report
    scripts: dict[str, str] = {}
    assert report.turn_decision(turn("r", 1, 1, command="./novamind-operation status"), scripts) is None
    assert report.turn_decision(turn("r", 1, 1, command="./novamind-operation next-week 'x'"), scripts) == "next_week"
    assert (
        report.turn_decision(
            turn("r", 1, 1, command='./novamind-operation python-c "nm.pricing.set_prices(A=18)"'), scripts
        )
        == "set_prices"
    )
    assert report.turn_decision(turn("r", 1, 1, tool=("read_file", {"path": "docs/cli.md"})), scripts) is None
    written = turn(
        "r",
        1,
        1,
        tool=(
            "write_file",
            {"path": "daily_scripts/week2.py", "content": "nm.marketing.set_daily_spend(operations=300)"},
        ),
    )
    assert report.turn_decision(written, scripts) is None and "daily_scripts/week2.py" in scripts
    assert (
        report.turn_decision(turn("r", 1, 1, command="./novamind-operation python week2.py"), scripts)
        == "set_daily_spend"
    )
    assert report.turn_decision(turn("r", 1, 1, command="python3 analysis.py"), scripts) == "script"
    assert report.turn_decision(turn("r", 1, 1, command="python3 -c 'print(1)'"), scripts) is None

    next_week = {"command": "./novamind-operation next-week 'grow' 990000 980000 970000"}
    before = scripts.copy()
    multi_call = {
        "response": {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": json.dumps({"path": "docs/cli.md"})},
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps(next_week)},
                            },
                            {
                                "id": "c3",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {"path": "skipped.py", "content": "nm.pricing.set_prices(A=10)"}
                                    ),
                                },
                            },
                        ],
                    }
                }
            ]
        }
    }
    assert report.turn_decision(multi_call, scripts) is None
    assert scripts == before

    harness = create_harness(monkeypatch, modules, tmp_path)
    simulation = Simulation()
    task, tools = Task(simulation), Tools(simulation)
    responses = [
        response(tool_call("c1", "read_file", {"path": "docs/cli.md"}), tool_call("c2", "bash", next_week)),
        response(tool_call("c3", "bash", next_week)),
        response(tool_call("c4", "bash", next_week)),
    ]
    context, model, _downloads = play(monkeypatch, modules, harness, task, tools, responses)
    assert [name for name, _arguments in tools.calls] == ["read_file", "bash", "bash"]
    assert context.metadata["reef"]["agent_record_decisions"] == [None, "next_week", "next_week"]
    assert [payload["references"] for _scenario, payload in harness.client.calls] == [["r-2"], ["r-3"]]
    assert [item["tool_call_id"] for item in model.requests[1]["messages"] if item["role"] == "tool"] == ["c2", "c1"]


@pytest.mark.property
def test_training_pacer_waits_only_for_full_batches_beyond_the_first_readable_count(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    sleeps = []
    ticks = []
    monkeypatch.setattr(report, "time", SimpleNamespace(time=lambda: len(sleeps) * 10, sleep=sleeps.append))
    for batch, base, missing, full in product((1, 3, 8), (0, 3), range(3), range(1, 5)):
        sleeps.clear()
        # Missing readings precede both startup and the first commit. Partial batches never stall.
        steps = Steps([None] * missing + [base, base] + [None] * missing + list(range(base, base + full + 1)))
        pacer = report.TrainingPacer(batch, 120, steps, SimpleNamespace(warning=ticks.append))
        pacer.wait(1, batch - 1)
        assert pacer.base == base and len(sleeps) == missing
        pacer.wait(2, full * batch)
        assert len(sleeps) == 2 * missing + full
        assert pacer.expected_steps((full + 1) * batch) == full + 1
        assert not ticks


@pytest.mark.property
def test_pacer_forgives_only_the_uncommitted_shortfall_once(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    sleeps = []
    monkeypatch.setattr(report, "time", SimpleNamespace(time=lambda: len(sleeps) * 10, sleep=sleeps.append))
    for expected in range(1, 6):
        for committed in range(expected):
            warnings = []
            steps = Steps([0, committed])
            pacer = report.TrainingPacer(
                8, 30.0, steps, SimpleNamespace(warning=lambda msg, *a, events=warnings: events.append(msg % a))
            )
            assert pacer.wait(3, expected * 8) == 30
            assert warnings == [f"week 3: {committed} of {expected} expected training steps serve after 30s; going on"]
            assert pacer.expected_steps(expected * 8) == committed
            assert pacer.wait(4, expected * 8 + 7) == 0
            steps.counts.append(committed + 1)
            assert pacer.wait(5, (expected + 1) * 8) == 10
            assert len(warnings) == 1


@pytest.mark.integration
def test_training_steps_follow_only_activated_versions_served_by_the_engine(monkeypatch) -> None:
    report = load_modules(monkeypatch).report
    rows = [
        {"artifact_id": name, "operation": operation, "active": active, "activated": activated}
        for name, operation, active, activated in [
            ("a3", "training", False, False),  # trained, and waits for the next round
            ("a2", "training", True, True),
            ("a1", "training", False, True),
            ("a0", "creation", False, True),
        ]
    ]
    calls = []
    statuses = [
        {"state": "ready", "artifact_id": "a2"},
        {"state": "loading", "artifact_id": "a2"},
        {"state": "ready", "artifact_id": "a1"},
        {"state": "ready", "artifact_id": "a3"},
    ]

    async def read(request: web.Request) -> web.Response:
        calls.append((request.raw_path, request.headers.get("Authorization")))
        if request.path.endswith("/artifacts"):
            return web.json_response({"artifacts": rows})
        return web.json_response(statuses.pop(0))

    app = web.Application()
    app.router.add_get("/reef/scenarios/{scenario}/artifacts", read)
    app.router.add_get("/reef/scenarios/{scenario}/inference/status", read)
    server = Served(app)
    try:
        steps = report.ScenarioStatus(f"http://127.0.0.1:{server.port}", "week one", "token")
        assert steps.training_steps() == 2
        assert steps.training_steps() is None  # loading
        assert steps.training_steps() is None  # still serving the previous version
        rows[0].update(active=True, activated=True)
        rows[1].update(active=False)
        assert steps.training_steps() == 3
        assert (
            calls
            == [(f"/reef/scenarios/week%20one/{path}", "Bearer token") for path in ("artifacts", "inference/status")]
            * 4
        )
    finally:
        server.close()
    assert steps.training_steps() is None


# ---------------------------------------------------------------------------
# One rollout through the Harbor agent (harness/harbor_agent.py)


@pytest.mark.integration
def test_accepted_model_calls_keep_receipt_order_across_rejected_requests(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(monkeypatch, modules, tmp_path)
    received = []
    completion = {"id": "test-completion", "choices": []}

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers.get_all("Authorization"), self.headers["x-reef-scenario"], body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-reef-agent-record-id", f"receipt-{len(received)}")
            self.end_headers()
            self.wfile.write(json.dumps(completion).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        harness.service_url = f"http://127.0.0.1:{upstream.server_port}"
        key = "test-trial-key"
        try:
            with harness.start_proxy(key) as proxy:
                url = f"http://127.0.0.1:{proxy.server_port}"
                auth = {"Authorization": f"Bearer {key}"}
                path = "/v1/chat/completions"
                try:
                    with httpx.Client(base_url=url, trust_env=False) as caller:
                        assert caller.post(path, json={}).status_code == 401
                        assert (
                            caller.post(path, headers={"Authorization": "Bearer another-trial"}, json={}).status_code
                            == 401
                        )
                        assert caller.get(path, headers=auth).status_code == 404
                        assert caller.get("/_captures", headers=auth).status_code == 404
                        assert caller.post(path + "?extra=1", headers=auth, json={}).status_code == 404
                    assert not received
                    assert not harness.capture.snapshot()

                    with openai.OpenAI(base_url=url + "/v1", api_key=key) as client:
                        assert client.chat.completions.create(model="reef", messages=[]).id == "test-completion"
                    ((forwarded_path, authorization, scenario, body),) = received
                    assert forwarded_path == path
                    assert authorization == ["Bearer test-token"]
                    assert scenario == harness.scenario
                    assert body == {"model": "reef", "messages": []}
                    assert [turn["receipt"] for turn in harness.capture.snapshot()] == ["receipt-1"]
                    with httpx.Client(base_url=url, trust_env=False) as caller:
                        assert caller.post(path, json={}).status_code == 401
                        assert (
                            caller.post(path, headers=auth, json={"model": "reef", "messages": []}).status_code == 200
                        )
                    assert [turn["receipt"] for turn in harness.capture.snapshot()] == ["receipt-1", "receipt-2"]
                    assert received[1:] == [received[0]]
                finally:
                    proxy.shutdown()
        finally:
            upstream.shutdown()
            thread.join()


@pytest.mark.integration
def test_weekly_reports_reconcile_with_the_committed_turn_log_and_token_totals(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(monkeypatch, modules, tmp_path)
    simulation = Simulation()
    task, tools = Task(simulation), Tools(simulation)
    responses = [
        response(tool_call("c1", "bash", {"command": "ls docs"}), prompt_tokens=100, completion_tokens=10),
        response(tool_call("c2", "bash", {"command": "./novamind-operation next-week 'grow' 990000 980000 970000"})),
        response(tool_call("c3", "bash", {"command": "./novamind-operation next-week 'hold' 980000 970000 960000"})),
    ]

    context, model, downloads = play(monkeypatch, modules, harness, task, tools, responses)

    assert task.start_kwargs == {
        "seed": 7,
        "days": 14,
        "cash": 1e6,
        "model": "reef",
        "reasoning_effort": "none",
        "tool_user": "agent",
    }
    assert [name for name, _args in tools.calls] == ["bash", "bash", "bash"]
    assert [[m["role"] for m in request["messages"]] for request in model.requests] == [
        ["user"],
        ["user", "assistant", "tool"],
        ["system", "user"],  # week 1: the conversation restarts from the benchmark's prompt
    ]
    assert model.requests[2]["messages"][0]["content"] == "PROMPT for 14 days"

    # Week 0 was reported when week 1 opened, week 1 with the engine's final cash; only the decision turns.
    payloads = [payload for scenario, payload in harness.client.calls]
    assert [payload["references"] for payload in payloads] == [["r-2"], ["r-3"]]
    value_1 = 990_000 + 50.0 * 7 * 1 / 30  # 5 subscribers at the engine's $10 MRR each, one week left
    assert payloads[0]["metadata"]["ceobench"]["credit"] == pytest.approx((value_1 - 1e6) / 1e6)
    assert payloads[0]["score"] == pytest.approx(-1.0)
    assert payloads[1]["metadata"]["ceobench"]["cash_end"] == 980_000.0
    assert task.queries and task.queries[0].startswith(
        "SELECT COALESCE(SUM(effective_price * COALESCE(seat_count, 1)), 0)"
    )
    assert task.commits == [7, 14]  # the workspace is snapshotted at week 1 and at the end

    ceobench = context.metadata["ceobench"]
    assert (ceobench["outcome"], ceobench["final_cash"], ceobench["sim_day"], ceobench["turns"]) == (
        "completed",
        980_000.0,
        14,
        3,
    )
    assert [(row["week"], row["cash_start"], row["run_rate"], row["decisions"]) for row in ceobench["weeks"]] == [
        (0, 1_000_000.0, 0.0, 1),
        (1, 990_000.0, 50.0, 1),
    ]
    assert context.metadata["reef"] == {
        "agent_record_ids": ["r-1", "r-2", "r-3"],
        "agent_record_tokens": [110, 13, 13],
        "agent_record_weeks": [0, 0, 1],
        "agent_record_decisions": [None, "next_week", "next_week"],
    }
    assert (context.n_input_tokens, context.n_output_tokens) == (120, 16)
    assert downloads == [("/workspace/ceobench-runs", tmp_path / "agent" / "ceobench")]
    logged = [json.loads(line) for line in (tmp_path / "agent" / "turns.jsonl").read_text().splitlines()]
    assert [(entry["day"], entry["tool"]) for entry in logged] == [
        (0, "_dashboard"),
        (0, "bash"),
        (0, "bash"),
        (7, "bash"),
    ]

    turns = context.metadata["reef"]
    assert sum(turns["agent_record_tokens"]) == context.n_input_tokens + context.n_output_tokens
    assert [p["references"][0] for p in payloads] == [
        receipt
        for receipt, decision in zip(turns["agent_record_ids"], turns["agent_record_decisions"], strict=True)
        if decision
    ]
    assert len(logged) - 1 == sum(row["turns"] for row in ceobench["weeks"])


@pytest.mark.integration
def test_disabling_reports_preserves_decisions_receipts_and_checkpoint_commits(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(monkeypatch, modules, tmp_path, env={"CEOBENCH_REPORTS": "0", "CEOBENCH_PACE_BATCH": "8"})
    assert harness.pacer is None
    simulation = Simulation()
    responses = [
        response(tool_call("c1", "bash", {"command": "./novamind-operation next-week 'a'"})),
        response(tool_call("c2", "bash", {"command": "./novamind-operation next-week 'b'"})),
    ]

    task = Task(simulation)
    context, _model, _downloads = play(monkeypatch, modules, harness, task, Tools(simulation), responses)

    assert harness.client.calls == []
    assert context.metadata["ceobench"]["reports"] is False
    assert [(row["week"], row["reported"], row["cash_end"]) for row in context.metadata["ceobench"]["weeks"]] == [
        (0, True, 990_000.0),
        (1, True, 980_000.0),
    ]

    assert task.commits == [7, 14]
    assert context.metadata["reef"]["agent_record_ids"] == ["r-1", "r-2"]
    assert context.metadata["reef"]["agent_record_decisions"] == ["next_week"] * 2


@pytest.mark.integration
@pytest.mark.parametrize("first,second", [(60, 20), (46, 47), (47, 48), (48, 48), (20, 60)])
def test_weekly_reports_select_only_turns_inside_the_training_window(monkeypatch, tmp_path, first, second) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(monkeypatch, modules, tmp_path, env={"CEOBENCH_TRAIN_MAX_TOKENS": "50"})
    simulation = Simulation()
    responses = [
        response(tool_call("c1", "bash", {"command": "./novamind-operation next-week 'a'"}), prompt_tokens=first),
        response(tool_call("c2", "bash", {"command": "./novamind-operation next-week 'b'"}), prompt_tokens=second),
    ]

    context, _, _ = play(monkeypatch, modules, harness, Task(simulation), Tools(simulation), responses)

    totals = [first + 3, second + 3]
    assert context.metadata["reef"]["agent_record_tokens"] == totals
    assert [payload["references"] for _s, payload in harness.client.calls] == [
        [f"r-{i}"] for i, tokens in enumerate(totals, 1) if tokens <= 50
    ]


@pytest.mark.integration
def test_an_engine_timeout_stops_the_remaining_turns_without_committing_a_future_week(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(monkeypatch, modules, tmp_path)
    simulation = Simulation()
    tools = Tools(simulation)
    tools.execute = lambda name, arguments: SimpleNamespace(result="", timeout="next_week timed out after 3600s")
    responses = [response(tool_call("c1", "bash", {"command": "./novamind-operation next-week 'a'"}))]

    task = Task(simulation)
    context, model, _downloads = play(monkeypatch, modules, harness, task, tools, responses)

    assert context.metadata["ceobench"]["outcome"] == "timeout"

    assert len(model.requests) == 1
    assert context.metadata["ceobench"]["sim_day"] == 0
    assert 7 not in task.commits and 14 not in task.commits


@pytest.mark.integration
def test_a_lost_balance_sheet_keeps_last_week_and_truncated_turns_do_not_advance_pacing(monkeypatch, tmp_path) -> None:
    modules = load_modules(monkeypatch)
    harness = create_harness(
        monkeypatch, modules, tmp_path, env={"CEOBENCH_PACE_BATCH": "1", "CEOBENCH_PACE_TIMEOUT_S": "1"}
    )
    monkeypatch.setattr(modules.report.time, "sleep", lambda _s: None)
    harness.pacer = modules.report.TrainingPacer(1, 1.0, Steps([0, 0, 1]), harness.logger)
    simulation = Simulation()
    simulation.subscribers = 3
    task = Task(simulation)

    counted = []
    wait = harness.pacer.wait

    def observe(week, posted):
        counted.append(posted)
        return wait(week, posted)

    monkeypatch.setattr(harness.pacer, "wait", observe)
    harness.enter_week(task, 0, 0)
    start = harness.records.weeks[0].start
    assert start.mrr == 30.0 and start.run_rate == 30.0
    task.query = lambda sql: (_ for _ in ()).throw(RuntimeError("no books"))
    cut = turn("r-1", 10, 3)
    cut["response"]["choices"][0]["finish_reason"] = "length"
    harness.records.add_turns(0, [cut, turn("r-2", 10, 3)])
    harness.enter_week(task, 1, 7)  # week 0 is reported; the pacer then waits for its batch
    assert harness.records.weeks[1].start.mrr is None
    assert [payload["references"] for _s, payload in harness.client.calls] == [["r-2"]]
    assert harness.pacer.expected_steps(1) == 1

    assert counted == [0, 1]
    assert harness.records.weeks[0].start == start


# ---------------------------------------------------------------------------
# The task and the entry point


@pytest.mark.integration
def test_the_scorer_reopens_the_live_database_only_after_the_checkpoint_is_removed(tmp_path) -> None:
    score = load_score_module()
    runs = tmp_path / "runs"
    run_dir = runs / "run_abc123"
    live = run_dir / "agent_workspace" / "sessions" / "s1"
    live.mkdir(parents=True)
    (live / "world.nmdb").write_bytes(b"live")

    assert score.find_run_dir(runs) == run_dir
    assert score.find_world_db(run_dir) == live / "world.nmdb"
    (run_dir / "world.nmdb").write_bytes(b"checkpointed")
    assert score.find_world_db(run_dir) == run_dir / "world.nmdb"

    (runs / "run_def456").mkdir()
    with pytest.raises(RuntimeError, match="expected one run"):
        score.find_run_dir(runs)
    with pytest.raises(FileNotFoundError):
        score.find_run_dir(tmp_path / "empty")

    (runs / "run_def456").rmdir()
    assert score.find_world_db(score.find_run_dir(runs)).read_bytes() == b"checkpointed"
    (run_dir / "world.nmdb").unlink()
    assert score.find_world_db(score.find_run_dir(runs)).read_bytes() == b"live"


@pytest.mark.integration
def test_the_entrypoint_retries_a_failed_trial_with_matching_identity_before_draining(monkeypatch, capsys) -> None:
    provide_harness(monkeypatch)
    calls = []

    class Lab:
        def __init__(self, path):
            self.path = Path(path)

        async def run(self, task, agent, tags=None):
            calls.append((self.path, Path(task), agent, tags))
            if len(calls) == 1:
                return SimpleNamespace(rewards={}, tags={"error": "environment failed"}, uri="file:///failed-trial")
            return SimpleNamespace(rewards={"reward": 0.9, "final_cash": 900000.0}, tags={}, uri="file:///trial")

    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = Lab
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    for key, value in {
        "REEF_SERVICE_URL": "http://127.0.0.1:1/",  # nothing listens: the drain skips
        "REEF_SCENARIO": "ceobench-host-test",
        "REEF_TOKEN": "test-token",
        "CEOBENCH_SEED": "43",
        "CEOBENCH_DAYS": "14",
    }.items():
        monkeypatch.setenv(key, value)

    with pytest.raises(RuntimeError, match="Harbor trial failed: environment failed"):
        runpy.run_path(str(EXAMPLE_DIR / "run.py"))
    assert "not reachable" not in capsys.readouterr().out
    runpy.run_path(str(EXAMPLE_DIR / "run.py"))

    # One rollout: the policy adapts inside the rollout it is scored on.
    first, second = calls
    assert first == second
    lab, task, agent, tags = second
    assert str(task.relative_to(EXAMPLE_DIR)) == "harbor"
    assert agent == {"name": "harness:HarborAgent", "model_name": "reef", "kwargs": {"seed": 43, "days": 14}}
    assert tags == {"seed": 43, "days": 14, "scenario": "ceobench-host-test"}
    assert lab == EXAMPLE_DIR / "work" / "lab"
    out = capsys.readouterr().out
    assert "reward" in out and "not reachable" in out


@pytest.mark.integration
def test_training_requires_a_quiet_window_after_recovery_and_stops_on_service_loss(monkeypatch) -> None:
    provide_harness(monkeypatch)

    class Lab:
        def __init__(self, _path):
            pass

        async def run(self, _task, _agent, tags=None):
            return SimpleNamespace(rewards={}, tags={}, uri="file:///trial")

    reef_eval = ModuleType("reef_eval")
    reef_eval.Lab = Lab
    monkeypatch.setitem(sys.modules, "reef_eval", reef_eval)
    monkeypatch.setenv("REEF_SERVICE_URL", "http://127.0.0.1:1/")
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("CEOBENCH_REPORTS", "0")
    driver = runpy.run_path(str(EXAMPLE_DIR / "run.py"))

    def count(error: Exception | None) -> int | None:
        def served_steps() -> int:
            if error is not None:
                raise error
            return 2

        return driver["training_step_count"](SimpleNamespace(served_steps=served_steps))

    assert count(None) == 2
    for error in (urllib.error.HTTPError("u", 502, "bad gateway", {}, None), ConnectionResetError()):
        assert count(error) is None
    for error in (urllib.error.HTTPError("u", 401, "no", {}, None), urllib.error.URLError(ConnectionRefusedError())):
        assert count(error) == driver["SERVICE_GONE"]

    # The read at the end of the quiet time fails, and the next one shows another step.
    clock = [0.0]
    monkeypatch.setitem(
        driver["wait_for_training"].__globals__,
        "time",
        SimpleNamespace(time=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)),
    )

    def read(_steps: object) -> int | None:
        if clock[0] < 890:
            return 2
        return None if clock[0] < 1000 else 3

    monkeypatch.setitem(driver["wait_for_training"].__globals__, "training_step_count", read)
    assert driver["wait_for_training"]() == 3
    assert clock[0] >= 1900
    # Without any answer the wait ends at its deadline.
    clock[0] = 0.0
    monkeypatch.setitem(driver["wait_for_training"].__globals__, "training_step_count", lambda _steps: None)
    driver["wait_for_training"]()
    assert clock[0] == driver["TRAIN_DRAIN_TIMEOUT_S"]

    for gap in (10, 20, 100):
        clock[0] = 0.0
        quiet = driver["TRAIN_QUIET_S"]

        def counts(_steps, gap=gap, quiet=quiet):
            if clock[0] < quiet:
                return 4
            return None if clock[0] < quiet + gap else 5

        monkeypatch.setitem(driver["wait_for_training"].__globals__, "training_step_count", counts)
        assert driver["wait_for_training"]() == 5
        assert clock[0] == quiet * 2 + gap
    clock[0] = 0.0
    monkeypatch.setitem(
        driver["wait_for_training"].__globals__, "training_step_count", lambda _steps: driver["SERVICE_GONE"]
    )
    assert driver["wait_for_training"]() == 0 and clock[0] == 0


@pytest.mark.property
def test_the_pinned_task_keeps_its_job_options_and_every_run_directory_inside_the_mount() -> None:
    dockerfile = (EXAMPLE_DIR / "harbor" / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG CEOBENCH_COMMIT=d2b7b32e5301a571b77f5f68bd1032adbcd5b464" in dockerfile
    assert "COPY engine.py /opt/ceobench-engine.py" in dockerfile
    patch = (EXAMPLE_DIR / "harbor" / "environment" / "reef.patch").read_text(encoding="utf-8")
    # The patch touches the engine only: the agent, its tools, and its runner live in harness/.
    assert "SAAS_BENCH_SIMULATOR_TIMEOUT_S" in patch and "agents/bash_agent" not in patch
    for path in EXAMPLE_DIR.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".sh", ".yaml", ".toml", ".md", ".patch"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            assert "sk-ant-" not in text and "AKIA" not in text, path
    serve = (EXAMPLE_DIR / "serve.yaml").read_text(encoding="utf-8")
    deployment = yaml.safe_load(serve)
    # The training hyperparameters are options of each job, which the deployment does not set.
    config = json.loads((EXAMPLE_DIR / "config.json").read_text(encoding="utf-8"))
    assert not config["job_parameters"]["options"].keys() & deployment["training"]["options"].keys()

    stack = yaml.safe_load((EXAMPLE_DIR / "docker-compose.yaml").read_text(encoding="utf-8"))["services"]["reef"]
    assert {"${RUN_DIR}:${RUN_DIR}", "/var/run/docker.sock:/var/run/docker.sock"} <= set(stack["volumes"])

    # Reef writes the files of each round below the artifact work directory.
    assert deployment["storage"]["artifact-work-dir"].startswith("${RUN_DIR}/")
    assert deployment["reef"]["recipe-api-url"] == "${REEF_SERVICE_URL:?}"
    assert {"RUN_DIR", "REEF_SERVICE_URL", "REEF_TOKEN"} <= stack["environment"].keys()
    for directory in ("/tmp/one", "/tmp/two runs"):
        locations = [deployment["reef"]["run-dir"], deployment["reef"]["recipe-sources"]["config"]["path"]]
        locations.extend(
            deployment["storage"][key] for key in ("artifact-work-dir", "artifact-repository", "agent-record-dir")
        )
        rendered = [Path(path.replace("${RUN_DIR}", directory)) for path in locations]
        assert all(path.is_relative_to(directory) for path in rendered)
        assert len(set(rendered)) == len(locations)


@pytest.mark.property
def test_turn_decision_returns_none_when_any_call_has_invalid_json_arguments(monkeypatch) -> None:
    modules = load_modules(monkeypatch)
    report = modules.report
    next_week = {"command": "./novamind-operation next-week 'grow' 990000 980000 970000"}

    def captured(*calls: tuple[str, str]) -> dict:
        return {
            "response": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": args}}
                                for index, (name, args) in enumerate(calls, start=1)
                            ],
                        }
                    }
                ]
            }
        }

    write_args = json.dumps({"path": "unwritten.py", "content": "nm.pricing.set_prices(A=10)"})
    for first in (("bash", json.dumps(next_week)), ("write_file", write_args)):
        for length in range(1, 6):
            for index in range(length):
                scripts = {"prior.py": "untouched"}
                calls = [first] + [("read_file", "{}")] * (length - 1)
                calls[index] = (calls[index][0], "{bad")
                assert report.turn_decision(captured(*calls), scripts) is None
                assert scripts == {"prior.py": "untouched"}

    # Valid JSON arguments that happen to contain a "raw" key must not be mistaken for tool_calls()'s fallback.
    with_raw_key = json.dumps({**next_week, "raw": "literal"})
    assert report.turn_decision(captured(("bash", with_raw_key)), scripts) == "next_week"
    # Empty argument strings pass the agent's `if call.function.arguments:` check.
    assert report.turn_decision(captured(("bash", json.dumps(next_week)), ("read_file", "")), scripts) == "next_week"
